# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/etl_chembl.py

เทสต์ทั้งหมดรันโดยไม่ต่อเน็ต โดยฉีดฟังก์ชันเรียก API ปลอมเข้าไป
จำเป็นมากเพราะ ChEMBL ล่มบ่อย (ตรวจพบ 2026-11-11 ว่าตอบ 500 ราว 2 ใน 3 ครั้ง)
ถ้าเทสต์ต้องพึ่งเน็ต เทสต์จะแดงเพราะเน็ตล่ม ไม่ใช่เพราะโค้ดผิด
ซึ่งทำให้เทสต์หมดความหมายในฐานะเครื่องมือจับบั๊ก
"""

from __future__ import annotations

import json

import pytest

from src.etl_chembl import (
    ChemblClient,
    ChemblError,
    clean_activities,
    collapse_duplicates,
    describe_overlap,
    is_censored,
    is_wild_type,
    overlap_sets,
    scaffold_split,
    stratified_reference_set,
    structure_keys,
    text_mutant_flag,
)


# ===========================================================================
# ตัวช่วยสร้างข้อมูลปลอม
# ===========================================================================

def make_client(tmp_path, responses, **kw):
    """สร้าง client ที่ดึงข้อมูลจาก dict แทนการต่อเน็ต"""
    calls = []

    def fake_fetch(url: str) -> dict:
        calls.append(url)
        for pattern, value in responses.items():
            if pattern in url:
                if isinstance(value, Exception):
                    raise value
                if callable(value):
                    return value(url)
                return value
        raise RuntimeError("ไม่มีข้อมูลปลอมสำหรับ url นี้: {}".format(url))

    client = ChemblClient(
        base_url="https://example.invalid/data",
        cache_dir=tmp_path / "cache",
        page_size=2,
        max_retries=kw.pop("max_retries", 4),
        retry_base_seconds=0.0,
        retry_max_seconds=0.0,
        fetch_json=fake_fetch,
        sleep=lambda s: None,
        verbose=False,
        **kw,
    )
    client._calls = calls          # type: ignore[attr-defined]
    return client


def activity(mol_id, smiles, value, assay_id, relation="=", units="nM",
             desc="Inhibition of RAF1", validity=None):
    return {
        "molecule_chembl_id": mol_id,
        "canonical_smiles": smiles,
        "standard_value": value,
        "standard_relation": relation,
        "standard_units": units,
        "assay_chembl_id": assay_id,
        "assay_description": desc,
        "document_chembl_id": "CHEMBL_DOC1",
        "data_validity_comment": validity,
    }


def assay(assay_id, confidence=9, variant=None, desc="Inhibition of RAF1"):
    return {
        "assay_chembl_id": assay_id,
        "confidence_score": confidence,
        "variant_sequence": variant,
        "description": desc,
    }


# ===========================================================================
# ความทนทานต่อ API ที่ล่ม
# ===========================================================================

def test_retries_until_success(tmp_path):
    """
    API ล่มสลับดี -> ต้องลองซ้ำจนสำเร็จ

    จำลองสถานการณ์จริงที่พบ: ChEMBL ตอบ 500 สองครั้งแรก แล้วสำเร็จครั้งที่สาม
    """
    state = {"n": 0}

    def flaky(url):
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("HTTP Error 500")
        return {"targets": [], "page_meta": {"total_count": 0}}

    client = make_client(tmp_path, {"target.json": flaky})
    assert client.get("target.json", x=1) == {"targets": [],
                                              "page_meta": {"total_count": 0}}
    assert state["n"] == 3


def test_gives_up_with_actionable_message(tmp_path):
    """
    ถ้าล่มตลอด ต้องบอกชัดว่าเกิดอะไรและข้อมูลที่ดึงไปแล้วไม่เสียเปล่า

    ข้อความ error ที่ดีสำคัญมากกับผู้ใช้ที่เพิ่งเริ่ม จะได้รู้ว่าควรรอแล้วรันใหม่
    ไม่ใช่คิดว่าโค้ดพังแล้วไปรื้อโค้ด
    """
    client = make_client(tmp_path, {"target.json": RuntimeError("HTTP Error 500")})
    with pytest.raises(ChemblError) as exc:
        client.get("target.json")
    msg = str(exc.value)
    assert "ลอง" in msg and "cache" in msg


def test_each_page_is_cached_immediately(tmp_path):
    """
    🔴 ต้องเก็บ cache ทีละหน้า ไม่ใช่รอจบแล้วเก็บทีเดียว

    ถ้าดึงไป 50 หน้าแล้วหน้าที่ 51 ล่ม การเก็บตอนจบจะเสียงานทั้งหมด
    ซึ่งเจ็บมากเพราะ ChEMBL ล่มบ่อยและข้อมูลมีหลายพันรายการ
    """
    pages = {
        0: {"activities": [activity("M1", "CCO", 100, "A1"),
                           activity("M2", "CCC", 200, "A1")],
            "page_meta": {"total_count": 3}},
        2: {"activities": [activity("M3", "CCN", 300, "A2")],
            "page_meta": {"total_count": 3}},
    }

    def by_offset(url):
        off = int(url.split("offset=")[1].split("&")[0])
        return pages[off]

    client = make_client(tmp_path, {"activity.json": by_offset})
    rows = client.get_paged("activity.json", "activities", "raf1",
                            target_chembl_id="CHEMBL1906")

    assert len(rows) == 3
    cached = sorted(p.name for p in (tmp_path / "cache").glob("raf1_*.json"))
    assert len(cached) == 2, "ต้องมีไฟล์ cache หนึ่งไฟล์ต่อหนึ่งหน้า"


def test_resumes_from_cache_without_calling_api(tmp_path):
    """รันซ้ำต้องอ่านจาก cache ไม่เรียก API ใหม่ — ประหยัดเวลาและไม่ซ้ำเติมเซิร์ฟเวอร์"""
    page = {"activities": [activity("M1", "CCO", 100, "A1")],
            "page_meta": {"total_count": 1}}
    client = make_client(tmp_path, {"activity.json": page})
    client.get_paged("activity.json", "activities", "raf1", target_chembl_id="X")
    n_first = len(client._calls)

    client2 = make_client(tmp_path, {"activity.json": RuntimeError("ไม่ควรถูกเรียก")})
    rows = client2.get_paged("activity.json", "activities", "raf1",
                             target_chembl_id="X")
    assert len(rows) == 1
    assert client2._calls == [], "รอบสองต้องไม่เรียก API เลย"
    assert n_first > 0


# ===========================================================================
# 🔴 บั๊กที่แก้: การคัดเฉพาะ wild-type
# ===========================================================================

def test_text_matching_overflags_wild_type_assays():
    """
    🔴 พิสูจน์บั๊กของวิธีเดิม: assay ของ wild-type ที่กล่าวถึง V600E จะติดธงผิด

    คำอธิบาย assay ของ wild-type มักอ้างถึงตัวกลายพันธุ์เพื่อเปรียบเทียบ
    วิธีค้นคำจึงตัดข้อมูล wild-type ที่ถูกต้องทิ้งไปด้วย
    CLAUDE.md บันทึกว่าวิธีนี้ตัดข้อมูลทิ้ง 70-80%
    """
    wild_type_but_mentions_mutant = (
        "Inhibition of wild type BRAF assessed as reduction in kinase activity "
        "compared to BRAF V600E mutant"
    )
    # วิธีเดิมติดธงว่าเป็น mutant -> ผิด
    assert text_mutant_flag(wild_type_but_mentions_mutant) is True
    # วิธีใหม่ดูจากข้อมูลโครงสร้าง -> ถูก
    assert is_wild_type(assay("A1", variant=None)) is True


def test_variant_sequence_identifies_real_mutants():
    """assay ที่ใช้โปรตีนกลายพันธุ์จริงต้องถูกจับได้ แม้ข้อความไม่ได้บอก"""
    real_mutant = assay("A2", variant={"mutation": "V600E", "accession": "P15056"},
                        desc="Kinase inhibition assay")
    assert is_wild_type(real_mutant) is False
    # ข้อความไม่มีคำบอกใบ้เลย -> วิธีเดิมจับไม่ได้
    assert text_mutant_flag(real_mutant["description"]) is False


def test_wild_type_filter_keeps_data_text_method_would_discard():
    """
    เทสต์รวม: ชุดข้อมูลที่มี assay wild-type ซึ่งข้อความกล่าวถึง V600E
    ต้องถูกเก็บไว้ ไม่ใช่ถูกตัด
    """
    desc_wt = "Inhibition of wild type RAF1 relative to V600E mutant control"
    acts = [activity("M{}".format(i), "CC" + "C" * i, 100 * (i + 1), "A1", desc=desc_wt)
            for i in range(4)]
    assays = {"A1": assay("A1", confidence=9, variant=None, desc=desc_wt)}
    config = {"chembl": {"min_confidence_score": 9}}

    compounds, funnel, stats = clean_activities(acts, assays, config, "RAF1")

    assert len(compounds) == 4, "ไม่ควรมีตัวไหนถูกตัดเพราะข้อความ"
    assert stats["text_flagged"] == 4, "วิธีเดิมจะติดธงทั้ง 4 ตัว (ผิด)"
    assert stats["variant_count"] == 0
    funnel.validate()


def test_real_mutants_are_removed():
    acts = [activity("M1", "CCO", 100, "A_wt"),
            activity("M2", "CCC", 200, "A_mut")]
    assays = {
        "A_wt": assay("A_wt", variant=None),
        "A_mut": assay("A_mut", variant={"mutation": "V600E"}),
    }
    config = {"chembl": {"min_confidence_score": 9}}
    compounds, funnel, stats = clean_activities(acts, assays, config, "BRAF")

    assert len(compounds) == 1
    assert compounds[0]["molecule_chembl_id"] == "M1"
    assert stats["variant_count"] == 1


# ===========================================================================
# การคัดกรองชั้นอื่น
# ===========================================================================

@pytest.mark.parametrize("relation,expected", [
    ("=", False), ("~", False), (">", True), ("<", True),
    (">=", True), ("<=", True), (None, True), ("", True),
])
def test_censored_values_detected(relation, expected):
    """
    ค่า '>' หรือ '<' คือค่าที่วัดไม่ถึง เอามาคำนวณไม่ได้

    "IC50 > 10000 nM" แปลว่าค่าจริงอาจเป็น 11 µM หรือ 1 M ก็ได้
    ถ้าเอามาใส่สูตรจะทำให้ผลเอนเอียงแบบคาดเดาไม่ได้
    """
    assert is_censored(relation) is expected


def test_censored_and_bad_units_are_dropped():
    acts = [
        activity("M1", "CCO", 100, "A1"),                      # ดี
        activity("M2", "CCC", 100, "A1", relation=">"),        # censored
        activity("M3", "CCN", 100, "A1", units="uM"),          # หน่วยผิด
        activity("M4", "CCF", 0, "A1"),                        # ค่าเป็นศูนย์
        activity("M5", "CCBr", 100, "A1", validity="Outside typical range"),
        activity("M6", "ไม่ใช่ SMILES", 100, "A1"),            # อ่านโครงสร้างไม่ได้
    ]
    assays = {"A1": assay("A1")}
    config = {"chembl": {"min_confidence_score": 9}}
    compounds, funnel, _ = clean_activities(acts, assays, config, "RAF1")

    assert len(compounds) == 1
    assert compounds[0]["molecule_chembl_id"] == "M1"
    funnel.validate()
    assert funnel.n_start == 6 and funnel.n_final == 1


def test_low_confidence_assays_are_dropped():
    acts = [activity("M1", "CCO", 100, "A_good"),
            activity("M2", "CCC", 100, "A_weak")]
    assays = {"A_good": assay("A_good", confidence=9),
              "A_weak": assay("A_weak", confidence=5)}
    config = {"chembl": {"min_confidence_score": 9}}
    compounds, _, _ = clean_activities(acts, assays, config, "RAF1")
    assert [c["molecule_chembl_id"] for c in compounds] == ["M1"]


def test_funnel_counts_balance():
    acts = [activity("M{}".format(i), "C" * (i + 1) + "O", 100, "A1") for i in range(5)]
    acts.append(activity("MX", "CCO", 100, "A1", relation=">"))
    assays = {"A1": assay("A1")}
    config = {"chembl": {"min_confidence_score": 9}}
    _, funnel, _ = clean_activities(acts, assays, config, "RAF1")
    funnel.validate()
    assert funnel.n_start == 6


# ===========================================================================
# การยุบค่าซ้ำ
# ===========================================================================

def test_median_is_taken_within_assay_first():
    """
    assay ที่รายงานค่าไว้หลายครั้ง ต้องไม่ได้น้ำหนักมากกว่า assay ที่รายงานครั้งเดียว

    A1 รายงาน 3 ครั้ง (pIC50 = 6, 6, 6) -> มัธยฐาน 6
    A2 รายงานครั้งเดียว (pIC50 = 8)     -> 8
    มัธยฐานข้าม assay = 7  ไม่ใช่ 6.5 ที่จะได้จากการเฉลี่ยรวดเดียว
    """
    recs = []
    for _ in range(3):
        recs.append({"inchikey": "K1", "assay_chembl_id": "A1", "pIC50": 6.0,
                     "molecule_chembl_id": "M1", "canonical_smiles": "CCO",
                     "murcko_scaffold": "", "text_flag": False})
    recs.append({"inchikey": "K1", "assay_chembl_id": "A2", "pIC50": 8.0,
                 "molecule_chembl_id": "M1", "canonical_smiles": "CCO",
                 "murcko_scaffold": "", "text_flag": False})

    out = collapse_duplicates(recs, {})
    assert len(out) == 1
    assert out[0]["pIC50"] == pytest.approx(7.0)
    assert out[0]["n_assays"] == 2
    assert out[0]["n_records"] == 4
    assert out[0]["pIC50_spread"] == pytest.approx(2.0)


def test_spread_flags_conflicting_data():
    """ค่าจากคนละ assay ที่ต่างกันมาก = ข้อมูลขัดกันเอง ต้องวัดไว้ให้เห็น"""
    recs = [
        {"inchikey": "K1", "assay_chembl_id": "A1", "pIC50": 5.0,
         "molecule_chembl_id": "M1", "canonical_smiles": "CCO",
         "murcko_scaffold": "", "text_flag": False},
        {"inchikey": "K1", "assay_chembl_id": "A2", "pIC50": 9.0,
         "molecule_chembl_id": "M1", "canonical_smiles": "CCO",
         "murcko_scaffold": "", "text_flag": False},
    ]
    out = collapse_duplicates(recs, {})
    assert out[0]["pIC50_spread"] == pytest.approx(4.0)


# ===========================================================================
# การแบ่งชุดด้วย scaffold
# ===========================================================================

def test_scaffold_split_never_shares_a_scaffold():
    """
    🔴 scaffold เดียวกันต้องอยู่ชุดเดียวเท่านั้น

    ถ้าโมเลกุลพี่น้อง scaffold เดียวกันกระจายอยู่ทั้งสองชุด
    ชุดทดสอบจะ "เหมือนเคยเห็นมาก่อน" ทำให้ค่าที่วัดได้ดีเกินจริง
    """
    compounds = []
    for s in range(10):
        for m in range(5):
            compounds.append({
                "inchikey": "K{}_{}".format(s, m),
                "murcko_scaffold": "scaffold_{}".format(s),
                "pIC50": 5.0 + s * 0.1,
            })

    train, test = scaffold_split(compounds, 0.8, seed=42)
    train_scaffolds = {compounds[i]["murcko_scaffold"] for i in train}
    test_scaffolds = {compounds[i]["murcko_scaffold"] for i in test}

    assert train_scaffolds & test_scaffolds == set()
    assert set(train) & set(test) == set()
    assert len(train) + len(test) == len(compounds)
    assert 0.6 <= len(train) / len(compounds) <= 0.95


# ===========================================================================
# ชุดอ้างอิงแบบแบ่งชั้น
# ===========================================================================

def test_stratified_set_covers_the_whole_activity_range():
    """
    ชุดอ้างอิงต้องมีตัวแทนครบทุกช่วงฤทธิ์

    ถ้าชุดอ้างอิงมีแต่สารฤทธิ์กลาง ๆ การกระจายจะแคบกว่าความจริง
    ทำให้ percentile ที่คำนวณจากมันบิดเบี้ยวทั้งหมด
    """
    compounds = [{"inchikey": "K{}".format(i), "pIC50": 4.0 + i * 0.01,
                  "murcko_scaffold": "s"} for i in range(500)]

    picked = stratified_reference_set(compounds, target_size=100, n_strata=5, seed=42)
    values = [compounds[i]["pIC50"] for i in picked]

    assert len(picked) == 100
    assert len(set(picked)) == 100
    # ต้องครอบคลุมทั้งช่วง ไม่ใช่กระจุกตรงกลาง
    assert min(values) < 4.5
    assert max(values) > 8.0


def test_stratified_set_is_reproducible():
    compounds = [{"inchikey": "K{}".format(i), "pIC50": 4.0 + i * 0.01,
                  "murcko_scaffold": "s"} for i in range(300)]
    a = stratified_reference_set(compounds, 60, 5, seed=42)
    b = stratified_reference_set(compounds, 60, 5, seed=42)
    assert a == b


def test_stratified_set_returns_all_when_target_too_large():
    compounds = [{"inchikey": "K{}".format(i), "pIC50": 5.0, "murcko_scaffold": "s"}
                 for i in range(10)]
    assert stratified_reference_set(compounds, 50, 5, seed=42) == list(range(10))


# ===========================================================================
# ชุดตรวจสมมติฐาน 3.1
# ===========================================================================

def test_overlap_computes_delta_and_flags_wide_spread():
    a = [{"inchikey": "K1", "pIC50": 8.0, "pIC50_spread": 0.2,
          "molecule_chembl_id": "M1", "canonical_smiles": "CCO", "murcko_scaffold": "s"},
         {"inchikey": "K2", "pIC50": 6.0, "pIC50_spread": 2.5,
          "molecule_chembl_id": "M2", "canonical_smiles": "CCC", "murcko_scaffold": "s"}]
    b = [{"inchikey": "K1", "pIC50": 5.0, "pIC50_spread": 0.3,
          "molecule_chembl_id": "M1", "canonical_smiles": "CCO", "murcko_scaffold": "s"},
         {"inchikey": "K2", "pIC50": 6.5, "pIC50_spread": 0.1,
          "molecule_chembl_id": "M2", "canonical_smiles": "CCC", "murcko_scaffold": "s"}]

    rows = overlap_sets(a, b, max_spread=1.0)
    assert len(rows) == 2
    k1 = next(r for r in rows if r["inchikey"] == "K1")
    assert k1["delta_pIC50"] == pytest.approx(3.0)
    assert k1["strict"] is True
    k2 = next(r for r in rows if r["inchikey"] == "K2")
    assert k2["strict"] is False, "spread กว้างต้องไม่เข้าชุดเข้ม"

    summary = describe_overlap(rows)
    assert summary["n_total"] == 2
    assert summary["n_strict"] == 1


def test_structure_keys_handles_bad_smiles():
    assert structure_keys(None) == (None, None, None)
    assert structure_keys("ไม่ใช่ SMILES") == (None, None, None)
    canon, key, scaffold = structure_keys("c1ccccc1O")
    assert canon and key and scaffold is not None


# ===========================================================================
# 🔴 cache ต้องทนต่อการถูกขัดจังหวะ
#
# ข้อความที่โมดูลนี้พิมพ์ออกมาเองคือ "รันใหม่เมื่อไหร่ก็ไปต่อจากจุดที่ค้าง"
# ซึ่งจะจริงก็ต่อเมื่อไฟล์ cache ที่เขียนค้างไว้ไม่ทำให้การรันครั้งถัดไปพัง
#
# เหตุที่เกิดจริง: เน็ตหลุดแล้ว process ตาย, กด Ctrl-C, ไฟดับ, ดิสก์เต็ม
# ทั้งหมดนี้ทิ้งไฟล์ JSON ที่ขาดกลางหรือไฟล์ขนาด 0 ไบต์ไว้
# ===========================================================================

class _CountingFetch:
    """นับว่าถูกเรียกกี่ครั้ง เพื่อดูว่า cache ถูกใช้จริงหรือถูกดึงใหม่"""

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def __call__(self, url, timeout=120.0):
        self.calls += 1
        return self.payload


def _client(tmp_path, fetch):
    from src.etl_chembl import ChemblClient
    return ChemblClient(
        base_url="https://example.invalid/api",
        page_size=100,
        max_retries=1,
        retry_base_seconds=0.0,
        retry_max_seconds=0.0,
        cache_dir=tmp_path / "cache",
        fetch_json=fetch,
        verbose=False,
    )


PAGE = {"activities": [{"molecule_chembl_id": "CHEMBL1"}],
        "page_meta": {"total_count": 1}}


def test_cache_is_used_on_second_run(tmp_path):
    """ข้อเรียกร้องพื้นฐาน: รันซ้ำต้องไม่ยิงเน็ตใหม่"""
    fetch = _CountingFetch(PAGE)
    c1 = _client(tmp_path, fetch)
    c1.get_paged("activity.json", "activities", "T")
    assert fetch.calls == 1

    c2 = _client(tmp_path, fetch)
    c2.get_paged("activity.json", "activities", "T")
    assert fetch.calls == 1, "รันครั้งที่สองต้องอ่านจาก cache ไม่ยิงเน็ต"


def test_truncated_cache_file_is_refetched_not_fatal(tmp_path):
    """
    🔴 ไฟล์ JSON ที่ขาดกลาง = สิ่งที่เหลือไว้เมื่อถูกปิดระหว่างเขียน

    ก่อนแก้: json.loads โยน JSONDecodeError -> ทุกการรันหลังจากนั้นพัง
    ที่หน้าเดิมตลอดไป และข้อความไม่บอกว่าต้องลบไฟล์ไหน
    """
    fetch = _CountingFetch(PAGE)
    c = _client(tmp_path, fetch)
    c.get_paged("activity.json", "activities", "T")
    assert fetch.calls == 1

    cache_file = next((tmp_path / "cache").glob("T_*.json"))
    full = cache_file.read_text(encoding="utf-8")
    cache_file.write_text(full[:len(full) // 2], encoding="utf-8")   # ตัดครึ่ง

    rows = _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert fetch.calls == 2, "ไฟล์เสียต้องถูกดึงใหม่"
    assert rows == PAGE["activities"]
    # และต้องซ่อมตัวเอง: รันอีกครั้งต้องใช้ cache ได้แล้ว
    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert fetch.calls == 2


def test_empty_cache_file_is_refetched(tmp_path):
    """ไฟล์ 0 ไบต์ — สิ่งที่เหลือเมื่อดิสก์เต็มหรือถูกฆ่าทันทีหลังสร้างไฟล์"""
    fetch = _CountingFetch(PAGE)
    c = _client(tmp_path, fetch)
    c.get_paged("activity.json", "activities", "T")
    cache_file = next((tmp_path / "cache").glob("T_*.json"))
    cache_file.write_text("", encoding="utf-8")

    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert fetch.calls == 2


def test_garbage_cache_file_is_refetched(tmp_path):
    fetch = _CountingFetch(PAGE)
    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    cache_file = next((tmp_path / "cache").glob("T_*.json"))
    cache_file.write_text("ไม่ใช่ JSON เลย", encoding="utf-8")

    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert fetch.calls == 2


def test_cache_write_leaves_no_temp_file(tmp_path):
    """
    เขียนแบบ atomic ใช้ไฟล์ชั่วคราวแล้ว replace
    ถ้าทำถูก ต้องไม่มี .tmp ค้างอยู่หลังเขียนเสร็จ
    """
    fetch = _CountingFetch(PAGE)
    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert list((tmp_path / "cache").glob("*.tmp")) == []


def test_leftover_temp_file_does_not_break_resume(tmp_path):
    """
    ถ้าถูกฆ่าระหว่างเขียน จะเหลือ .tmp ค้าง — ต้องไม่ถูกเข้าใจผิดว่าเป็น cache
    """
    fetch = _CountingFetch(PAGE)
    _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    (tmp_path / "cache" / "T_0000000.tmp").write_text("{ ขาด", encoding="utf-8")

    rows = _client(tmp_path, fetch).get_paged("activity.json", "activities", "T")
    assert fetch.calls == 1, "ไฟล์ .tmp ค้างต้องไม่กระทบ cache ที่สมบูรณ์"
    assert rows == PAGE["activities"]


def test_assay_cache_is_also_crash_safe(tmp_path):
    """เส้นทาง assay metadata ใช้ cache คนละชุด ต้องทนเหมือนกัน"""
    payload = {"assays": [{"assay_chembl_id": "CHEMBL_A",
                           "confidence_score": 9, "variant_sequence": None}]}
    fetch = _CountingFetch(payload)
    c = _client(tmp_path, fetch)
    c.fetch_assays(["CHEMBL_A"], "T")
    assert fetch.calls == 1

    cache_file = next((tmp_path / "cache").glob("T_assay_*.json"))
    cache_file.write_text("{ ขาดกลาง", encoding="utf-8")

    out = _client(tmp_path, fetch).fetch_assays(["CHEMBL_A"], "T")
    assert fetch.calls == 2
    assert "CHEMBL_A" in out
