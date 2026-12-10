# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/rank_results.py — จัดอันดับอนุพันธ์จากคะแนน docking จริง (ข้อ 8)

นี่คือผลลัพธ์สุดท้ายของโครงงาน
---------------------------------------------------------------------------
ตอบคำถามที่เป็นชื่อโครงงานโดยตรง: อนุพันธ์ตัวไหนจับ C-RAF ได้ไม่แย่กว่า
ซอราเฟนิบ **และ** จับ VEGFR2 ได้อ่อนลงจริง

ลำดับการคำนวณ
    คะแนนดิบ -> เปอร์เซ็นไทล์เทียบสารอ้างอิง -> RSPI -> Pareto front -> อันดับ

🔴 จุดที่ผิดแล้วไม่มีอะไรฟ้อง
---------------------------------------------------------------------------
  - เอาสารอ้างอิงไปปนกับผู้สมัคร -> สารที่ใช้นิยามสเกลโผล่ในอันดับผลลัพธ์
  - คิดเปอร์เซ็นไทล์เทียบกับไลบรารีเอง -> สเกลเปลี่ยนไปตามไลบรารี
    ไม่ได้เทียบกับ "ฤทธิ์ที่เกิดขึ้นจริง" อีกต่อไป
  - ทิศทางกลับด้าน -> คะแนน Vina ยิ่งติดลบยิ่งดี แต่เปอร์เซ็นไทล์ยิ่งสูงยิ่งดี
"""

from __future__ import annotations

import copy

import pytest

from src.db import Database
from src.errors import SetupError
from src.rank_results import build_ranking

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"

# อนุพันธ์จำลอง — ต่างกันพอให้ InChIKey ไม่ชนกัน
CANDIDATES = [
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(F)c(C(F)(F)F)c3)cc2)ccn1",
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Br)c(C(F)(F)F)c3)cc2)ccn1",
    "CCNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
]
REFERENCES = ["CCOc1ccccc1", "c1ccc2ccccc2c1", "CC(=O)Nc1ccccc1", "COc1ccc(CCN)cc1"]


def _setup_db(tmp_path, base_config, *, craf_scores, vegfr2_scores,
              ref_craf=None, ref_vegfr2=None):
    """
    สร้างฐานข้อมูลที่มีทั้งสารอ้างอิงและผู้สมัคร พร้อมคะแนนตามที่กำหนด

    craf_scores / vegfr2_scores : smiles -> affinity ของผู้สมัคร
    ref_craf / ref_vegfr2       : smiles -> affinity ของสารอ้างอิง
    """
    from src.standardize import standardize_smiles

    cfg = copy.deepcopy(base_config)
    db = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    db.init_schema()

    receptors = {}
    for name, target in (("craf_model", "CRAF"), ("vegfr2_4asd", "VEGFR2")):
        r = cfg["receptors"][name]
        receptors[name] = db.add_receptor(
            name=name, target=target, file_hash=name + "0" * 60,
            box_center=r["center"], box_size=r["size"], file_path=r["pdbqt"])

    run_id = db.start_run(command="test")

    def add(smiles, source, scores_by_receptor):
        std = standardize_smiles(smiles, cfg)
        mol_id = db.add_molecule(smiles=std.smiles, inchikey=std.inchikey, source=source)
        st_id = db.add_structure(molecule_id=mol_id, protonation_state="s0",
                                 smiles=std.smiles, inchikey=std.inchikey)
        for rec_name, affinity in scores_by_receptor.items():
            if affinity is None:
                continue
            job_id, _ = db.enqueue_job(
                structure_id=st_id, receptor_id=receptors[rec_name],
                exhaustiveness=8, seed=42, vina_version="1.2.7")
            db.complete_job(job_id=job_id, run_id=run_id, affinity=affinity,
                            wall_seconds=10.0, cpu_seconds=10.0, vina_version="1.2.7")
        return mol_id

    for smi in set(list(craf_scores) + list(vegfr2_scores)):
        add(smi, "crem", {"craf_model": craf_scores.get(smi),
                          "vegfr2_4asd": vegfr2_scores.get(smi)})

    ref_craf = ref_craf if ref_craf is not None else {s: -8.0 for s in REFERENCES}
    ref_vegfr2 = ref_vegfr2 if ref_vegfr2 is not None else {s: -8.0 for s in REFERENCES}
    for smi in set(list(ref_craf) + list(ref_vegfr2)):
        add(smi, "reference", {"craf_model": ref_craf.get(smi),
                               "vegfr2_4asd": ref_vegfr2.get(smi)})
    return db, cfg


# ===========================================================================
# 1. สารอ้างอิงต้องไม่ปนกับผู้สมัคร
# ===========================================================================

def test_reference_compounds_never_appear_in_the_ranking(tmp_path, base_config):
    """
    สารอ้างอิงมีหน้าที่นิยามสเกล ไม่ใช่ผู้สมัครที่เราจะพัฒนา

    ถ้ามันโผล่ในอันดับผลลัพธ์ เราจะเสนอสารที่มีอยู่แล้วในฐานข้อมูลยาว่าเป็น
    "อนุพันธ์ใหม่ที่ค้นพบ" ซึ่งผิดความหมายทั้งหมด และไม่มีอะไรในตัวเลขฟ้อง
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, **{s: -10.0 for s in CANDIDATES}},
        vegfr2_scores={SORAFENIB: -9.0, **{s: -7.0 for s in CANDIDATES}})

    rows, report = build_ranking(db, cfg)

    sources = {r["source"] for r in rows}
    assert sources == {"crem"}, "ต้องมีแต่ผู้สมัคร ไม่มีสารอ้างอิง"
    assert report.n_candidates == 4
    db.close()


def test_percentiles_are_measured_against_the_reference_set(tmp_path, base_config):
    """
    เปอร์เซ็นไทล์ต้องเทียบกับสารอ้างอิง ไม่ใช่เทียบกับไลบรารีกันเอง

    ถ้าเทียบกันเองในไลบรารี สเกลจะเลื่อนไปตามว่าไลบรารีรอบนี้มีอะไรบ้าง
    ตัวเลขจึงไม่ได้แปลว่า "แรงกว่าสารที่มีฤทธิ์จริงกี่เปอร์เซ็นต์" อีกต่อไป

    ที่นี่สารอ้างอิงได้ -8.0 ทุกตัว ผู้สมัครที่ได้ -10.0 จึงต้องอยู่ที่ 100
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, CANDIDATES[0]: -10.0},
        vegfr2_scores={SORAFENIB: -9.0, CANDIDATES[0]: -7.0})

    rows, _report = build_ranking(db, cfg)
    best = {r["inchikey"]: r for r in rows}

    top = [r for r in rows if r["percentile_craf"] == 100.0]
    assert top, "ผู้สมัครที่ดีกว่าสารอ้างอิงทุกตัวต้องได้เปอร์เซ็นไทล์ 100"
    assert all(0.0 <= r["percentile_craf"] <= 100.0 for r in rows)
    assert all(0.0 <= r["percentile_vegfr2"] <= 100.0 for r in rows)
    assert best
    db.close()


# ===========================================================================
# 2. ทิศทางของคะแนน
# ===========================================================================

def test_more_negative_affinity_gives_a_higher_percentile(tmp_path, base_config):
    """
    คะแนน Vina ยิ่งติดลบยิ่งจับแน่น เปอร์เซ็นไทล์จึงต้องยิ่งสูง

    ถ้าทิศทางกลับด้าน อันดับทั้งหมดจะกลับหัว และโมเลกุลที่แย่ที่สุด
    จะถูกเสนอว่าดีที่สุด โดยที่ตัวเลขทุกตัวยังดูสมเหตุสมผล
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, CANDIDATES[0]: -11.0, CANDIDATES[1]: -6.0},
        vegfr2_scores={SORAFENIB: -9.0, CANDIDATES[0]: -7.0, CANDIDATES[1]: -7.0})

    rows, _ = build_ranking(db, cfg)
    by_key = {r["smiles"]: r for r in rows}
    strong = [r for r in rows if r["affinity_craf"] == -11.0][0]
    weak = [r for r in rows if r["affinity_craf"] == -6.0][0]

    assert strong["percentile_craf"] > weak["percentile_craf"]
    assert by_key
    db.close()


# ===========================================================================
# 3. เงื่อนไขคัดกรองและซอราเฟนิบ
# ===========================================================================

def test_sorafenib_is_the_reference_point_for_the_constraints(tmp_path, base_config):
    """
    เกณฑ์คัดกรองวัดเทียบกับซอราเฟนิบ ไม่ใช่ค่าคงที่ที่ตั้งขึ้นเอง

    percentile_CRAF >= ของซอราเฟนิบ  และ  percentile_VEGFR2 < ของซอราเฟนิบ
    ถ้าหาซอราเฟนิบไม่เจอก็ไม่มีจุดอ้างอิง จึงตัดสินไม่ได้ว่าใครผ่าน
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0,
                     CANDIDATES[0]: -11.0,   # จับ C-RAF แน่นกว่า
                     CANDIDATES[1]: -6.0},   # จับ C-RAF อ่อนกว่า
        vegfr2_scores={SORAFENIB: -9.0,
                       CANDIDATES[0]: -6.0,   # จับ VEGFR2 อ่อนลง -> ผ่าน
                       CANDIDATES[1]: -6.0})

    rows, report = build_ranking(db, cfg)

    assert report.sorafenib_found is True
    passing = [r for r in rows if r["passes"]]
    assert any(r["affinity_craf"] == -11.0 for r in passing), \
        "ตัวที่จับ C-RAF แน่นกว่าและจับ VEGFR2 อ่อนกว่า ต้องผ่านเกณฑ์"
    assert not any(r["affinity_craf"] == -6.0 for r in passing), \
        "ตัวที่จับ C-RAF อ่อนกว่าซอราเฟนิบต้องไม่ผ่าน"
    db.close()


def test_missing_sorafenib_is_refused(tmp_path, base_config):
    """
    ไม่มีซอราเฟนิบในฐานข้อมูล = ไม่มีจุดอ้างอิง ต้องหยุดและบอกให้ชัด

    ถ้าเดาจุดอ้างอิงเอง เกณฑ์ "ดีกว่าซอราเฟนิบ" จะไม่มีความหมาย
    แต่ผลลัพธ์จะยังออกมาเป็นตารางอันดับที่ดูน่าเชื่อถือ
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={CANDIDATES[0]: -11.0},
        vegfr2_scores={CANDIDATES[0]: -6.0})

    with pytest.raises(SetupError, match="ซอราเฟนิบ"):
        build_ranking(db, cfg)
    db.close()


def test_no_reference_scores_is_refused(tmp_path, base_config):
    """ไม่มีคะแนนของสารอ้างอิง = แปลงเปอร์เซ็นไทล์ไม่ได้ ต้องบอกว่าต้องทำอะไรก่อน"""
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, CANDIDATES[0]: -10.0},
        vegfr2_scores={SORAFENIB: -9.0, CANDIDATES[0]: -7.0},
        ref_craf={}, ref_vegfr2={})

    with pytest.raises(SetupError, match="สารอ้างอิง"):
        build_ranking(db, cfg)
    db.close()


# ===========================================================================
# 4. โมเลกุลที่มีคะแนนไม่ครบ
# ===========================================================================

def test_molecules_missing_one_target_are_excluded_and_counted(tmp_path, base_config):
    """
    ต้องมีคะแนนครบทั้งสองเป้าหมายจึงจัดอันดับได้ และต้องรายงานว่าตัดออกกี่ตัว

    RSPI คือผลต่างของสองเปอร์เซ็นไทล์ ขาดข้างใดข้างหนึ่งก็คำนวณไม่ได้
    ถ้าตัดทิ้งเงียบ ๆ จำนวนผู้สมัครในรายงานจะไม่ตรงกับไลบรารีโดยไม่มีคำอธิบาย
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, CANDIDATES[0]: -10.0, CANDIDATES[1]: -10.0},
        vegfr2_scores={SORAFENIB: -9.0, CANDIDATES[0]: -7.0})   # CANDIDATES[1] ขาด

    rows, report = build_ranking(db, cfg)

    assert report.n_missing_a_target == 1
    assert len(rows) == report.n_candidates
    db.close()


# ===========================================================================
# 5. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_rank_step():
    from src.cli import STEPS
    assert "rank" in {name for name, _module, _desc in STEPS}


# ===========================================================================
# 🔴 ข้อความผิดพลาดต้องบอกคำสั่งที่แก้ได้ และต้องแยกสาเหตุให้ถูก
#
# เหตุที่เกิดจริง 25 พ.ย. 2026: ผู้ใช้รัน baselines แล้วเจอ
# "หาซอราเฟนิบในผู้สมัครไม่เจอ ... ตรวจว่าซอราเฟนิบอยู่ในไลบรารีหรือไม่"
# ซึ่งบอกว่าผิดอะไร แต่ไม่บอกว่าต้องทำอะไร ทั้งที่โครงงานมีคำสั่ง add-parent
# ที่มีไว้แก้เรื่องนี้โดยเฉพาะ
#
# และสองสาเหตุนี้ต้องแยกกันให้ออก:
#   ยังไม่ได้เติมเข้าไลบรารี  -> ต้องรัน add-parent
#   เติมแล้วแต่ยังไม่ได้ dock -> รัน add-parent ซ้ำไม่ช่วยอะไร ต้องรัน dock
# ถ้าบอกผิด ผู้ใช้จะรัน add-parent วนไปโดยไม่มีอะไรเปลี่ยน
# ===========================================================================

def test_error_names_the_commands_that_fix_it(tmp_path, base_config):
    """ข้อความต้องมีคำสั่งที่พิมพ์ตามได้เลย ไม่ใช่แค่บอกว่าผิดอะไร"""
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={CANDIDATES[0]: -11.0},
        vegfr2_scores={CANDIDATES[0]: -6.0})
    try:
        with pytest.raises(SetupError) as exc:
            build_ranking(db, cfg)
    finally:
        db.close()
    msg = str(exc.value)
    assert "add-parent" in msg
    assert "dock" in msg


def test_error_says_not_in_library_when_molecule_is_absent(tmp_path, base_config):
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={CANDIDATES[0]: -11.0},
        vegfr2_scores={CANDIDATES[0]: -6.0})
    try:
        with pytest.raises(SetupError) as exc:
            build_ranking(db, cfg)
    finally:
        db.close()
    assert "ยังไม่มีซอราเฟนิบอยู่ในไลบรารีเลย" in str(exc.value)


def test_error_says_not_docked_when_molecule_exists_without_scores(
        tmp_path, base_config):
    """
    🔴 เติมแล้วแต่ยังไม่ได้ dock ต้องไม่บอกว่า "ยังไม่มีในไลบรารี"

    เพราะ load_affinities คืนเฉพาะโมเลกุลที่มีคะแนนแล้ว ถ้าตรวจจากตัวนั้น
    โมเลกุลที่เพิ่งเติมจะดูเหมือนไม่มีอยู่ แล้วผู้ใช้จะรัน add-parent ซ้ำ
    ไปเรื่อย ๆ โดยไม่มีอะไรเปลี่ยน
    """
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={CANDIDATES[0]: -11.0},
        vegfr2_scores={CANDIDATES[0]: -6.0})
    try:
        from src.standardize import standardize_smiles
        std = standardize_smiles(
            cfg["chemistry"]["reference_ligand"]["smiles"], cfg)
        db.add_molecule(smiles=std.smiles, inchikey=std.inchikey,
                        source="parent")

        with pytest.raises(SetupError) as exc:
            build_ranking(db, cfg)
    finally:
        db.close()
    msg = str(exc.value)
    assert "มีซอราเฟนิบในฐานข้อมูลแล้ว" in msg
    assert "ยังไม่มีคะแนน docking" in msg


# ===========================================================================
# 🔴 สารชุดตรวจสมมติฐานต้องไม่ปนเข้าผลการจัดอันดับ
#
# สารกลุ่ม source='validation' คือยาที่มีอยู่แล้วและมีฤทธิ์วัดจริง
# ใช้เป็นเกณฑ์กลางในตอนที่ 10 เท่านั้น
#
# ถ้าหลุดเข้าไปเป็น "ผู้สมัคร" ตารางอันดับจะกลายเป็นว่าเรา "ค้นพบ"
# ยาที่คนอื่นค้นพบไปแล้ว ซึ่งไม่ใช่ผลงานของโครงงานนี้ และถ้ามันติด
# อันดับต้น ๆ (ซึ่งมีโอกาสสูง เพราะเป็นยาที่ถูกปรับให้ดีมาแล้ว)
# ตัวเลขทั้งตารางจะเข้าใจผิดได้ทันที
# ===========================================================================

def test_validation_compounds_are_not_ranked_as_candidates(
        tmp_path, base_config):
    """🔴 สาร validation ต้องไม่โผล่ในตารางอันดับ"""
    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={CANDIDATES[0]: -11.0, SORAFENIB: -10.0},
        vegfr2_scores={CANDIDATES[0]: -6.0, SORAFENIB: -9.0})
    try:
        from src.standardize import standardize_smiles
        std = standardize_smiles(CANDIDATES[1], cfg)
        mol_id = db.add_molecule(smiles=std.smiles, inchikey=std.inchikey,
                                 source="validation")
        st_id = db.add_structure(molecule_id=mol_id, protonation_state="pH7.4_s0",
                                 smiles=std.smiles, inchikey=std.inchikey)
        run_id = db.start_run(command="test")
        for receptor, affinity in (("craf_model", -13.0),
                                   ("vegfr2_4asd", -4.0)):
            rec_id = db.conn.execute(
                "SELECT id FROM receptors WHERE name = ?", (receptor,)
            ).fetchone()["id"]
            job_id, _ = db.enqueue_job(
                structure_id=st_id, receptor_id=rec_id,
                exhaustiveness=8, seed=42, vina_version="1.2.7")
            db.complete_job(job_id=job_id, run_id=run_id, affinity=affinity,
                            wall_seconds=1.0, cpu_seconds=1.0,
                            vina_version="1.2.7")

        rows, _report = build_ranking(db, cfg)
    finally:
        db.close()

    assert std.inchikey not in {r["inchikey"] for r in rows}, (
        "สาร validation หลุดเข้าตารางอันดับ — จะกลายเป็นว่าเราค้นพบยาที่มีอยู่แล้ว")


def test_validation_compounds_do_not_change_the_percentile_scale(
        tmp_path, base_config):
    """
    🔴 สเกลเปอร์เซ็นไทล์ต้องมาจากสารอ้างอิงเท่านั้น

    ถ้าสาร validation ถูกนับเข้าสเกลด้วย เราจะสร้างสเกลจากสารชุดเดียวกับ
    ที่จะใช้ทดสอบ แล้วผลการตรวจสอบในตอนที่ 10 จะดูดีเกินจริง
    """
    from src.standardize import standardize_smiles

    def percentile_of_sorafenib(with_validation):
        db, cfg = _setup_db(
            tmp_path / ("b" if with_validation else "a"), base_config,
            craf_scores={CANDIDATES[0]: -11.0, SORAFENIB: -10.0},
            vegfr2_scores={CANDIDATES[0]: -6.0, SORAFENIB: -9.0})
        try:
            if with_validation:
                std = standardize_smiles(CANDIDATES[1], cfg)
                mol_id = db.add_molecule(smiles=std.smiles,
                                         inchikey=std.inchikey,
                                         source="validation")
                st_id = db.add_structure(
                    molecule_id=mol_id, protonation_state="pH7.4_s0",
                    smiles=std.smiles, inchikey=std.inchikey)
                run_id = db.start_run(command="test")
                for receptor, affinity in (("craf_model", -14.0),
                                           ("vegfr2_4asd", -14.0)):
                    rec_id = db.conn.execute(
                        "SELECT id FROM receptors WHERE name = ?", (receptor,)
                    ).fetchone()["id"]
                    job_id, _ = db.enqueue_job(
                        structure_id=st_id, receptor_id=rec_id,
                        exhaustiveness=8, seed=42, vina_version="1.2.7")
                    db.complete_job(job_id=job_id, run_id=run_id,
                                    affinity=affinity, wall_seconds=1.0,
                                    cpu_seconds=1.0, vina_version="1.2.7")
            _rows, report = build_ranking(db, cfg)
            return (report.sorafenib_percentile_craf,
                    report.sorafenib_percentile_vegfr2)
        finally:
            db.close()

    assert percentile_of_sorafenib(False) == percentile_of_sorafenib(True)


# ===========================================================================
# คะแนนจาก seed-variance ต้องไม่รั่วเข้าการจัดอันดับ  (ธ.ค. 2569)
# ===========================================================================

def test_extra_seeds_do_not_give_a_molecule_a_free_boost(tmp_path, base_config):
    """
    🔴 บั๊กจริงที่เจอ 10 ธ.ค. 2569 — ไม่มีอะไรฟ้องเลยจนกว่าจะรันเทียบ

    ตอน seed-variance เรา dock โมเลกุล 98 ตัวซ้ำด้วย seed 42-46 คะแนน
    ทั้งห้าเข้าตาราง scores แล้ว MIN() ในการจัดอันดับก็เลือกค่าที่ดีที่สุด
    ใน 5 ครั้งให้เฉพาะ 98 ตัวนั้น ส่วนตัวอื่นได้ครั้งเดียว

    ในฐานข้อมูลจริง ส่วนต่างระหว่างค่าดีที่สุดกับแย่ที่สุดของ 98 ตัวนั้น
    มัธยฐาน 0.40 kcal/mol ขณะที่อันดับที่ติดกันห่างกัน 0.023 kcal/mol
    ของแถมจึงใหญ่กว่าความละเอียดของอันดับราว 17 เท่า และ 98 ตัวนั้นคือ
    ตัวที่เคยติดอันดับต้น ๆ อยู่แล้ว จึงเป็นการให้รางวัลตัวเองเป็นวงกลม

    เทสต์นี้: โมเลกุลที่ได้คะแนน seed อื่นดีกว่า ต้องไม่ขยับอันดับเลย
    """
    from src.rank_results import load_affinities

    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, **{s: -10.0 for s in CANDIDATES}},
        vegfr2_scores={SORAFENIB: -9.0, **{s: -7.0 for s in CANDIDATES}})

    before = [r["molecule_id"] for r in build_ranking(db, cfg)[0]]
    target = before[-1]            # ตัวที่อยู่ท้ายสุด
    craf_before = load_affinities(db, "craf_model", 42)[target]["affinity"]

    # เพิ่มคะแนน seed 43 ที่ "ดีกว่ามาก" ให้ตัวนั้นตัวเดียว
    row = db.conn.execute(
        "SELECT id FROM structures WHERE molecule_id = ?", (target,)).fetchone()
    rec = db.conn.execute(
        "SELECT id FROM receptors WHERE name = 'craf_model'").fetchone()
    run_id = db.start_run(command="seed-variance")
    job_id, _ = db.enqueue_job(structure_id=int(row["id"]),
                               receptor_id=int(rec["id"]),
                               exhaustiveness=8, seed=43, vina_version="1.2.7")
    db.complete_job(job_id=job_id, run_id=run_id, affinity=craf_before - 3.0,
                    wall_seconds=1.0, cpu_seconds=1.0, vina_version="1.2.7")

    # ถ้าไม่กรอง seed ค่านี้จะกลายเป็นคะแนนของโมเลกุลนั้นทันที
    assert load_affinities(db, "craf_model")[target]["affinity"] < craf_before
    assert load_affinities(db, "craf_model", 42)[target]["affinity"] == craf_before

    after = [r["molecule_id"] for r in build_ranking(db, cfg)[0]]
    assert after == before, "คะแนนจาก seed อื่นเข้ามาเปลี่ยนอันดับ"


def test_ranking_csv_carries_both_rspi_formulas(tmp_path, base_config):
    """สูตรเดิมถูกลงทะเบียนไว้ล่วงหน้า จึงต้องอยู่ในไฟล์ผลคู่กับสูตรใหม่เสมอ"""
    from src.rank_results import RANKED_FIELDS

    db, cfg = _setup_db(
        tmp_path, base_config,
        craf_scores={SORAFENIB: -9.0, **{s: -10.0 for s in CANDIDATES}},
        vegfr2_scores={SORAFENIB: -9.0, **{s: -7.0 for s in CANDIDATES}})

    rows, report = build_ranking(db, cfg)
    assert "rspi" in RANKED_FIELDS and "rspi_pw" in RANKED_FIELDS
    for r in rows:
        assert "rspi" in r and "rspi_pw" in r
    assert report.rspi_variant == "potency_weighted"
