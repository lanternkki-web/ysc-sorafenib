# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/reference_set.py

จุดที่เทสต์เหล่านี้ตั้งใจจับ คือความผิดพลาดที่ **ไม่มีอะไรในผลลัพธ์ฟ้องให้เห็น**
เช่น สารอ้างอิงถูกปรับมาตรฐานคนละแบบกับไลบรารี หรือ ligand_id ชนกันแล้ว
ไฟล์ pdbqt ถูกเขียนทับ — ทั้งสองกรณีให้ตัวเลขที่ดูสมเหตุสมผลแต่ผิด
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.db import load_config
from src.reference_set import (
    ReferenceSetError,
    assign_ligand_ids,
    build_target_reference,
    collapse_by_inchikey,
    read_chembl_table,
    safe_ligand_id,
    select_reference,
    shared_compounds,
    standardize_rows,
    write_ligand_csv,
    write_worklist,
)
from src.standardize import standardize_smiles

CONFIG = load_config("config/config.yaml")

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
# ยาที่รู้จักและปรับมาตรฐานได้แน่นอน ใช้เป็นข้อมูลทดสอบที่สมจริง
REGORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2F)ccn1"
IMATINIB = ("Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1")


def write_table(path: Path, rows: list[dict]) -> Path:
    fields = ["inchikey", "pAct", "smiles", "mol_id", "scaffold",
              "n_assays", "pAct_spread"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return path


# ===========================================================================
# การอ่านไฟล์
# ===========================================================================

def test_reads_chembl_table(tmp_path):
    p = write_table(tmp_path / "t.csv", [
        {"smiles": SORAFENIB, "pAct": "7.5", "mol_id": "CHEMBL1336"},
        {"smiles": IMATINIB, "pAct": "6.1", "mol_id": "CHEMBL941"},
    ])
    rows = read_chembl_table(p)
    assert len(rows) == 2
    assert rows[0]["pAct"] == 7.5
    assert rows[0]["mol_id"] == "CHEMBL1336"


def test_missing_file_names_the_command_that_creates_it(tmp_path):
    """
    ข้อความผิดพลาดต้องบอกวิธีแก้ ไม่ใช่แค่บอกว่าไม่พบไฟล์

    ผู้ใช้โครงงานนี้เป็นนักเรียน ไม่ใช่คนเขียนโค้ดนี้ ข้อความที่บอกแค่
    'FileNotFoundError' ทำให้ต้องกลับมาถาม ซึ่งเสียเวลาทั้งสองฝ่าย
    """
    with pytest.raises(ReferenceSetError, match="chembl_fetch"):
        read_chembl_table(tmp_path / "ไม่มีไฟล์นี้.csv")


def test_missing_column_lists_what_was_found(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("molecule,activity\nX,1\n", encoding="utf-8")
    with pytest.raises(ReferenceSetError) as exc:
        read_chembl_table(p)
    assert "smiles" in str(exc.value)
    assert "molecule" in str(exc.value)      # บอกคอลัมน์ที่มีอยู่จริงด้วย


def test_rows_without_activity_are_skipped(tmp_path):
    p = write_table(tmp_path / "t.csv", [
        {"smiles": SORAFENIB, "pAct": "7.5", "mol_id": "A"},
        {"smiles": IMATINIB, "pAct": "", "mol_id": "B"},       # ไม่มีค่าฤทธิ์
        {"smiles": "", "pAct": "6.0", "mol_id": "C"},          # ไม่มีโครงสร้าง
        {"smiles": IMATINIB, "pAct": "ไม่ใช่เลข", "mol_id": "D"},
    ])
    assert len(read_chembl_table(p)) == 1


def test_handles_excel_bom(tmp_path):
    """
    ถ้าผู้ใช้เปิดไฟล์ด้วย Excel แล้วบันทึกกลับ Excel จะเติม BOM เข้ามา
    ทำให้ชื่อคอลัมน์แรกกลายเป็น '\\ufeffinchikey' แล้วหาคอลัมน์ไม่เจอ
    """
    p = tmp_path / "bom.csv"
    p.write_text("﻿smiles,pAct,mol_id\n{},7.0,X\n".format(SORAFENIB),
                 encoding="utf-8")
    rows = read_chembl_table(p)
    assert len(rows) == 1 and rows[0]["pAct"] == 7.0


# ===========================================================================
# 🔴 การปรับมาตรฐาน — ต้องเหมือนไลบรารีเป๊ะ
# ===========================================================================

def test_standardization_matches_library_exactly():
    """
    🔴 เทสต์ที่สำคัญที่สุดในไฟล์นี้

    สารอ้างอิงต้องผ่าน standardize_smiles ตัวเดียวกับที่ไลบรารีใช้
    ด้วย config ตัวเดียวกัน ถ้าสองฝั่งใช้คนละชุด เปอร์เซ็นไทล์จะมีอคติ
    ที่มองไม่เห็น และตัวเลขทุกตัวในตอนที่ 3 จะผิดโดยไม่มีอะไรฟ้อง
    """
    kept, dropped = standardize_rows(
        [{"smiles": SORAFENIB, "pAct": 7.5, "mol_id": "CHEMBL1336"}], CONFIG)
    assert not dropped
    # ต้องได้ผลเดียวกับการเรียก standardize_smiles ตรง ๆ ทุกฟิลด์
    direct = standardize_smiles(SORAFENIB, CONFIG)
    assert kept[0]["smiles"] == direct.smiles
    assert kept[0]["inchikey"] == direct.inchikey
    assert kept[0]["net_charge"] == direct.net_charge


def test_standardization_keeps_original_smiles_for_audit():
    kept, _ = standardize_rows([{"smiles": SORAFENIB, "pAct": 7.5}], CONFIG)
    assert kept[0]["input_smiles"] == SORAFENIB


def test_unparseable_smiles_are_dropped_with_reason():
    """
    SMILES เสียต้องถูกบันทึกเหตุผลไว้ ไม่ใช่หายไปเงียบ ๆ
    เพราะจำนวนที่ตกเป็นตัวเลขที่ต้องรายงานในตารางการสูญเสีย
    """
    kept, dropped = standardize_rows([
        {"smiles": SORAFENIB, "pAct": 7.5},
        {"smiles": "C1CC", "pAct": 6.0},          # วงไม่ปิด
        {"smiles": "ไม่ใช่ SMILES", "pAct": 5.0},
    ], CONFIG)
    assert len(kept) == 1
    assert len(dropped) == 2
    assert all(d["reason"] for d in dropped)


def test_activity_is_preserved_through_standardization():
    """ค่าฤทธิ์ต้องไม่เปลี่ยน — เป็นข้อมูลการทดลอง ไม่ใช่สิ่งที่คำนวณได้"""
    kept, _ = standardize_rows(
        [{"smiles": SORAFENIB, "pAct": 7.123}], CONFIG)
    assert kept[0]["pAct"] == 7.123


# ===========================================================================
# 🔴 การรวมสารซ้ำ
# ===========================================================================

def test_salt_and_free_base_collapse_to_one_compound():
    """
    🔴 เกลือโซเดียมกับกรดอิสระของสารเดียวกันมีสองรหัส ChEMBL
    แต่หลังตัดเกลือเหลือโมเลกุลเดียว ถ้าไม่รวม สารตัวนั้นจะถูกนับสองครั้ง
    ในชุดอ้างอิง ทำให้ถ่วงสเกลเปอร์เซ็นไทล์มากกว่าสารอื่นโดยไม่มีเหตุผล
    """
    acid = "CC(=O)Oc1ccccc1C(=O)O"
    salt = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
    kept, dropped = standardize_rows([
        {"smiles": acid, "pAct": 6.0, "mol_id": "CHEMBL25"},
        {"smiles": salt, "pAct": 6.4, "mol_id": "CHEMBL999"},
    ], CONFIG)
    assert not dropped
    assert kept[0]["inchikey"] == kept[1]["inchikey"], (
        "ตัดเกลือแล้วต้องได้ InChIKey เดียวกัน")

    merged = collapse_by_inchikey(kept)
    assert len(merged) == 1
    # median ของ 6.0 กับ 6.4
    assert merged[0]["pAct"] == pytest.approx(6.2)
    assert merged[0]["n_chembl_entries"] == 2
    assert "CHEMBL25" in merged[0]["merged_mol_ids"]
    assert "CHEMBL999" in merged[0]["merged_mol_ids"]


def test_collapse_uses_median_not_mean():
    """
    median ทนต่อค่าผิดปกติมากกว่า mean — ข้อมูล IC50 จาก assay คนละที่
    ต่างกันได้หลาย log unit ถ้าใช้ mean ค่าผิดปกติหนึ่งค่าจะลากค่ากลางไป
    """
    rows = [{"inchikey": "K", "pAct": v, "mol_id": "M{}".format(i)}
            for i, v in enumerate([6.0, 6.1, 9.9])]
    merged = collapse_by_inchikey(rows)
    assert merged[0]["pAct"] == 6.1          # mean = 7.33


def test_collapse_order_is_deterministic():
    """
    ลำดับต้องคงที่ทุกครั้งที่รัน ไม่ขึ้นกับลำดับใน dict
    ไม่งั้น stratified sampling ด้วย seed เดียวกันจะได้คนละชุด
    """
    rows = [{"inchikey": k, "pAct": 6.0, "mol_id": k} for k in "DBCA"]
    assert [r["inchikey"] for r in collapse_by_inchikey(rows)] == list("ABCD")


# ===========================================================================
# 🔴 ligand_id ต้องไม่ชนกับไลบรารี
# ===========================================================================

def test_ligand_ids_come_from_chembl_ids():
    rows = [{"mol_id": "CHEMBL1336", "inchikey": "A"},
            {"mol_id": "CHEMBL941", "inchikey": "B"}]
    out = assign_ligand_ids(rows)
    assert [r["ligand_id"] for r in out] == ["CHEMBL1336", "CHEMBL941"]


def test_ligand_ids_never_collide_with_library_prefix():
    """
    🔴 ไลบรารีใช้ SOR00001 ... ถ้าสารอ้างอิงได้ชื่อซ้ำ ไฟล์ pdbqt จะถูกเขียนทับ
    และคะแนนของสารอ้างอิงจะกลายเป็นคะแนนของอนุพันธ์ -> ผลทั้งหมดผิด
    ให้พังตรง ๆ ตอนเตรียมข้อมูล ดีกว่าค้นหาทีหลังว่าตัวเลขเพี้ยนเพราะอะไร
    """
    with pytest.raises(ReferenceSetError, match="SOR"):
        assign_ligand_ids([{"mol_id": "SOR00042", "inchikey": "A"}])


def test_duplicate_ids_get_stable_suffix():
    rows = [{"mol_id": "CHEMBL1", "inchikey": "A"},
            {"mol_id": "CHEMBL1", "inchikey": "B"}]
    ids = [r["ligand_id"] for r in assign_ligand_ids(rows)]
    assert ids == ["CHEMBL1", "CHEMBL1_2"]


def test_missing_chembl_id_gets_fallback():
    out = assign_ligand_ids([{"mol_id": "", "inchikey": "A"}])
    assert out[0]["ligand_id"] == "REF00001"


def test_ligand_id_is_a_safe_windows_filename():
    """
    ligand_id กลายเป็นชื่อไฟล์ <ligand_id>.pdbqt
    อักขระอย่าง / \\ : * ? ใช้เป็นชื่อไฟล์บน Windows ไม่ได้
    """
    assert safe_ligand_id("CHEMBL/123:x*?") == "CHEMBL_123_x__"
    out = assign_ligand_ids([{"mol_id": "A/B", "inchikey": "K"}])
    assert "/" not in out[0]["ligand_id"]


# ===========================================================================
# การเลือกแบบแบ่งชั้น
# ===========================================================================

def _fake_pool(n: int) -> list[dict]:
    return [{"inchikey": "K{:04d}".format(i),
             "mol_id": "CHEMBL{}".format(i),
             "ligand_id": "CHEMBL{}".format(i),
             "pAct": 4.0 + i * 5.0 / n,
             "smiles": SORAFENIB} for i in range(n)]


def test_selection_respects_requested_size():
    picked = select_reference(_fake_pool(2000), 650, 5, 42)
    assert len(picked) == 650


def test_selection_is_reproducible_with_same_seed():
    pool = _fake_pool(2000)
    a = select_reference(pool, 650, 5, 42)
    b = select_reference(pool, 650, 5, 42)
    assert [r["inchikey"] for r in a] == [r["inchikey"] for r in b]


def test_different_seed_gives_different_set():
    pool = _fake_pool(2000)
    a = {r["inchikey"] for r in select_reference(pool, 650, 5, 42)}
    b = {r["inchikey"] for r in select_reference(pool, 650, 5, 7)}
    assert a != b


def test_selection_covers_whole_activity_range():
    """
    🔴 เหตุผลทั้งหมดของการแบ่งชั้นคือข้อนี้

    ถ้าสุ่มตรง ๆ แล้วบังเอิญได้แต่สารฤทธิ์กลาง ๆ สเกลเปอร์เซ็นไทล์จะแคบกว่าจริง
    ทำให้อนุพันธ์เกือบทุกตัวได้เปอร์เซ็นไทล์สูงเกินจริง
    ชุดที่เลือกต้องครอบคลุมช่วงฤทธิ์เกือบทั้งหมดของกลุ่มตั้งต้น
    """
    pool = _fake_pool(2000)
    picked = select_reference(pool, 100, 5, 42)
    pool_lo = min(r["pAct"] for r in pool)
    pool_hi = max(r["pAct"] for r in pool)
    got_lo = min(r["pAct"] for r in picked)
    got_hi = max(r["pAct"] for r in picked)
    span = pool_hi - pool_lo
    assert got_lo - pool_lo < span * 0.1
    assert pool_hi - got_hi < span * 0.1


def test_selection_returns_everything_when_pool_is_small():
    pool = _fake_pool(50)
    assert len(select_reference(pool, 650, 5, 42)) == 50


# ===========================================================================
# ไฟล์ที่เขียนต้องตรงกับที่สคริปต์เดิมรับได้
# ===========================================================================

def test_ligand_csv_matches_prepare_ligands_contract(tmp_path):
    """
    🔴 legacy/prepare_ligands.py ตรวจเองว่าต้องมีคอลัมน์ ligand_id และ smiles
    ถ้าไม่มี มันจะ sys.exit ทันที — เทสต์นี้ล็อกสัญญานั้นไว้
    """
    rows = [{"ligand_id": "CHEMBL1", "smiles": SORAFENIB, "pAct": 7.5,
             "target": "CRAF", "receptor": "craf_model"}]
    p = write_ligand_csv(rows, tmp_path / "ref.csv")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        got = list(csv.DictReader(fh))
    assert "ligand_id" in got[0] and "smiles" in got[0]
    assert got[0]["ligand_id"] == "CHEMBL1"
    assert got[0]["smiles"] == SORAFENIB
    # ค่าฤทธิ์ต้องติดไปด้วย เพื่อให้คำนวณเปอร์เซ็นไทล์ได้จากไฟล์เดียว
    assert got[0]["pAct"] == "7.5"


def test_worklist_matches_dock_runner_contract(tmp_path):
    """
    🔴 legacy/dock_runner.py อ่านคอลัมน์ ligand_id, ligand_pdbqt, receptor
    (+ seed ถ้ามี) — ถ้าชื่อคอลัมน์ไม่ตรง มันจะพังตอนรันไปแล้วหลายชั่วโมง
    """
    rows = [{"ligand_id": "CHEMBL1", "receptor": "craf_model"},
            {"ligand_id": "CHEMBL2", "receptor": "craf_model"}]
    p = write_worklist(rows, tmp_path / "wl.csv", "ligands/pdbqt_ref", 42)
    with open(p, newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert set(got[0]) == {"ligand_id", "ligand_pdbqt", "receptor", "seed"}
    assert got[0]["ligand_pdbqt"] == "ligands/pdbqt_ref/CHEMBL1.pdbqt"
    assert got[0]["seed"] == "42"


def test_worklist_uses_forward_slashes_on_every_platform(tmp_path):
    """
    path ใน worklist ต้องเหมือนกันทุกเครื่อง ไม่งั้นไฟล์ worklist ของสองเครื่อง
    จะต่างกันทั้งที่เป็นงานเดียวกัน ทำให้ diff ไม่ได้และตามรอยยาก
    pathlib บน Windows รับ / ได้ปกติ
    """
    p = write_worklist([{"ligand_id": "X", "receptor": "r"}],
                       tmp_path / "wl.csv", "ligands\\pdbqt_ref", 42)
    text = p.read_text(encoding="utf-8")
    assert "ligands/pdbqt_ref/X.pdbqt" in text
    assert "\\" not in text


def test_pdbqt_path_matches_what_prepare_ligands_writes(tmp_path):
    """
    prepare_ligands.py เขียนไฟล์ที่ <outdir>/<ligand_id>.pdbqt
    worklist ต้องชี้ไปที่เดิมเป๊ะ ไม่งั้น dock_runner จะรายงาน 'ไม่พบไฟล์ ligand'
    ทุกงาน แล้วเราจะรู้ตัวก็ตอนที่มันล้มเหลวหมดแล้ว
    """
    outdir = "ligands/pdbqt_ref"
    lig_id = "CHEMBL1336"
    p = write_worklist([{"ligand_id": lig_id, "receptor": "craf_model"}],
                       tmp_path / "wl.csv", outdir, 42)
    with open(p, newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    expected = "{}/{}.pdbqt".format(outdir, lig_id)
    assert row["ligand_pdbqt"] == expected


# ===========================================================================
# สารที่มีข้อมูลทั้งสองเป้าหมาย
# ===========================================================================

def test_shared_compounds_found_by_inchikey():
    a = [{"inchikey": "A"}, {"inchikey": "B"}, {"inchikey": "C"}]
    b = [{"inchikey": "B"}, {"inchikey": "C"}, {"inchikey": "D"}]
    assert shared_compounds(a, b) == ["B", "C"]


def test_shared_compounds_empty_when_disjoint():
    assert shared_compounds([{"inchikey": "A"}], [{"inchikey": "B"}]) == []


# ===========================================================================
# ไล่ทั้งกระบวนการ
# ===========================================================================

def test_build_target_reference_end_to_end(tmp_path):
    rows = [{"smiles": s, "pAct": 5.0 + i * 0.5, "mol_id": "CHEMBL{}".format(i)}
            for i, s in enumerate([SORAFENIB, REGORAFENIB, IMATINIB])]
    p = write_table(tmp_path / "craf.csv", rows)

    ref = build_target_reference(p, "CRAF", "craf_model", CONFIG,
                                 target_size=2, n_strata=2, seed=42)
    assert ref.n == 2
    assert ref.target == "CRAF"
    assert all(r["receptor"] == "craf_model" for r in ref.compounds)
    assert all(r["ligand_id"].startswith("CHEMBL") for r in ref.compounds)


def test_funnel_counts_balance(tmp_path):
    """
    🔴 ทุกชั้นต้อง n_in = n_out + n_removed และยอดต้องต่อกันเป็นลูกโซ่
    Funnel.validate() โยน FunnelError ถ้าไม่ลงตัว — ถ้าเทสต์นี้ผ่าน
    แปลว่าตัวเลขในตารางการสูญเสียเชื่อถือได้
    """
    rows = [{"smiles": s, "pAct": 6.0 + i, "mol_id": "CHEMBL{}".format(i)}
            for i, s in enumerate([SORAFENIB, REGORAFENIB, IMATINIB])]
    rows.append({"smiles": "C1CC", "pAct": 5.0, "mol_id": "CHEMBLBAD"})
    p = write_table(tmp_path / "t.csv", rows)

    ref = build_target_reference(p, "CRAF", "craf_model", CONFIG,
                                 target_size=2, n_strata=2, seed=42)
    ref.funnel.validate()                      # ไม่โยน = ตัวเลขลงตัว
    stages = {s.name: s for s in ref.funnel.stages}
    assert stages["standardize"].n_removed == 1       # SMILES เสีย 1 ตัว
    assert ref.funnel.n_final == 2


def test_pact_range_reported():
    from src.reference_set import TargetReference
    ref = TargetReference("CRAF", "craf_model",
                          [{"pAct": 5.0}, {"pAct": 9.0}])
    assert ref.pact_range() == (5.0, 9.0)


def test_empty_reference_does_not_crash_range():
    from src.reference_set import TargetReference
    lo, hi = TargetReference("CRAF", "craf_model", []).pact_range()
    assert lo != lo and hi != hi            # nan != nan


# ===========================================================================
# 🔴 รองรับตาราง IC50 ทั้งสองรูปแบบ
#
# มีสองโมดูลที่ผลิต {gene}_ic50.csv และใช้ชื่อคอลัมน์คนละชุด:
#   legacy/chembl_fetch.py  -> smiles,           pAct,  mol_id
#   src/etl_chembl.py       -> canonical_smiles, pIC50, molecule_chembl_id
# ชื่อไฟล์เหมือนกันเป๊ะ ผู้ใช้จึงแยกไม่ออกว่าไฟล์ของตัวเองเป็นแบบไหน
# ถ้ารับแค่แบบเดียวจะพังตอนรันจริงโดยไม่มีเบาะแสว่าทำไม
# ===========================================================================

from src.reference_set import (          # noqa: E402
    COLUMN_ALIASES,
    DEFAULT_SEARCH_DIRS,
    find_target_table,
    heldout_keys,
    resolve_columns,
)


def test_accepts_legacy_chembl_fetch_columns():
    cols = resolve_columns(["inchikey", "pAct", "smiles", "mol_id",
                            "scaffold", "n_assays", "pAct_spread"])
    assert cols["smiles"] == "smiles"
    assert cols["pAct"] == "pAct"
    assert cols["mol_id"] == "mol_id"


def test_accepts_etl_chembl_columns():
    """🔴 โมดูลตามสเปก (src/etl_chembl.py) ใช้ชื่อคอลัมน์ชุดนี้"""
    cols = resolve_columns(["inchikey", "molecule_chembl_id",
                            "canonical_smiles", "murcko_scaffold",
                            "pIC50", "pIC50_spread", "n_assays"])
    assert cols["smiles"] == "canonical_smiles"
    assert cols["pAct"] == "pIC50"
    assert cols["mol_id"] == "molecule_chembl_id"
    assert cols["scaffold"] == "murcko_scaffold"
    assert cols["spread"] == "pIC50_spread"


def test_reads_etl_chembl_file_end_to_end(tmp_path):
    """อ่านไฟล์รูปแบบ etl_chembl ได้จริง ไม่ใช่แค่จับคู่ชื่อคอลัมน์ได้"""
    p = tmp_path / "RAF1_ic50.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["inchikey", "molecule_chembl_id", "canonical_smiles",
                    "murcko_scaffold", "pIC50", "pIC50_spread", "n_assays"])
        w.writerow(["KEY1", "CHEMBL1336", SORAFENIB, "", "7.52", "0.3", "4"])
        w.writerow(["KEY2", "CHEMBL941", IMATINIB, "", "6.10", "0.1", "2"])
    rows = read_chembl_table(p)
    assert len(rows) == 2
    assert rows[0]["pAct"] == 7.52
    assert rows[0]["mol_id"] == "CHEMBL1336"
    assert rows[0]["smiles"] == SORAFENIB


def test_both_formats_give_the_same_reference_set(tmp_path):
    """
    🔴 ไฟล์เดียวกันที่เขียนด้วยชื่อคอลัมน์สองชุด ต้องได้ชุดอ้างอิงเดียวกันเป๊ะ

    ถ้าไม่เท่ากัน แปลว่าการจับคู่ชื่อคอลัมน์ทำให้ข้อมูลเพี้ยนไปบางส่วน
    ซึ่งจะกลายเป็นว่าผลลัพธ์ขึ้นกับว่าใช้โมดูลไหนดึงข้อมูล
    """
    data = [(SORAFENIB, 7.5, "CHEMBL1"), (REGORAFENIB, 6.2, "CHEMBL2"),
            (IMATINIB, 8.1, "CHEMBL3")]

    legacy = tmp_path / "legacy.csv"
    with open(legacy, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles", "pAct", "mol_id"])
        w.writerows([[s, a, m] for s, a, m in data])

    spec = tmp_path / "spec.csv"
    with open(spec, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["canonical_smiles", "pIC50", "molecule_chembl_id"])
        w.writerows([[s, a, m] for s, a, m in data])

    a = build_target_reference(legacy, "CRAF", "craf_model", CONFIG, 2, 2, 42)
    b = build_target_reference(spec, "CRAF", "craf_model", CONFIG, 2, 2, 42)
    assert [r["ligand_id"] for r in a.compounds] == \
           [r["ligand_id"] for r in b.compounds]
    assert [r["pAct"] for r in a.compounds] == [r["pAct"] for r in b.compounds]


def test_error_names_the_command_that_creates_the_file(tmp_path):
    p = tmp_path / "wrong.csv"
    p.write_text("compound,activity\nX,1\n", encoding="utf-8")
    with pytest.raises(ReferenceSetError) as exc:
        read_chembl_table(p)
    msg = str(exc.value)
    assert "etl-chembl" in msg           # บอกวิธีสร้างไฟล์ที่ถูกต้อง
    assert "compound" in msg             # บอกว่าไฟล์นี้มีอะไรอยู่


def test_every_alias_group_has_at_least_one_name():
    for canonical, names in COLUMN_ALIASES.items():
        assert names, canonical
        assert canonical in names or len(names) > 1


# ===========================================================================
# การหาไฟล์ให้อัตโนมัติ
# ===========================================================================

def test_finds_table_in_spec_module_directory(tmp_path, monkeypatch):
    """ผลจากโมดูลตามสเปกต้องถูกเลือกก่อนผลจากสคริปต์เดิม"""
    monkeypatch.chdir(tmp_path)
    for d in ("data/processed/chembl", "data/chembl"):
        Path(d).mkdir(parents=True)
        (Path(d) / "RAF1_ic50.csv").write_text("x", encoding="utf-8")
    got = find_target_table("RAF1")
    assert got.path == Path("data/processed/chembl/RAF1_ic50.csv")


def test_falls_back_to_legacy_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data/chembl").mkdir(parents=True)
    (Path("data/chembl") / "KDR_ic50.csv").write_text("x", encoding="utf-8")
    assert find_target_table("KDR").path == Path("data/chembl/KDR_ic50.csv")


def test_explicit_path_wins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data/chembl").mkdir(parents=True)
    (Path("data/chembl") / "RAF1_ic50.csv").write_text("x", encoding="utf-8")
    mine = tmp_path / "ของฉัน.csv"
    mine.write_text("x", encoding="utf-8")
    assert find_target_table("RAF1", str(mine)).path == mine


# ===========================================================================
# 🔴 scaffold split ต้องไม่ถูกทำลาย
#
# src/etl_chembl.py แบ่ง 80/20 ด้วย Bemis-Murcko scaffold แล้วเลือกชุดอ้างอิง
# จากฝั่ง calibration เท่านั้น ถ้าโมดูลนี้ไปอ่านสารทั้งหมดแล้วเลือกใหม่
# สารฝั่ง held-out จะหลุดเข้าสเกลเปอร์เซ็นไทล์ แปลว่าเราสร้างสเกลจากสาร
# ที่จะใช้ทดสอบ แล้วเอาสเกลนั้นไปวัดสารตัวเดียวกัน -> ผลตรวจสอบดูดีเกินจริง
# ===========================================================================

def test_prefers_preselected_reference_set_over_full_pool(tmp_path, monkeypatch):
    """🔴 ไฟล์ที่แบ่ง scaffold split มาแล้วต้องมาก่อนเสมอ"""
    monkeypatch.chdir(tmp_path)
    d = Path("data/processed/chembl")
    d.mkdir(parents=True)
    (d / "RAF1_ic50.csv").write_text("x", encoding="utf-8")
    (d / "RAF1_reference_set.csv").write_text("x", encoding="utf-8")

    got = find_target_table("RAF1")
    assert got.path == d / "RAF1_reference_set.csv"
    assert got.preselected is True


def test_full_pool_is_flagged_as_not_preselected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = Path("data/processed/chembl")
    d.mkdir(parents=True)
    (d / "RAF1_ic50.csv").write_text("x", encoding="utf-8")
    got = find_target_table("RAF1")
    assert got.preselected is False


def test_heldout_file_is_found_beside_the_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = Path("data/processed/chembl")
    d.mkdir(parents=True)
    (d / "RAF1_ic50.csv").write_text("x", encoding="utf-8")
    (d / "RAF1_heldout.csv").write_text("x", encoding="utf-8")
    assert find_target_table("RAF1").heldout_path == d / "RAF1_heldout.csv"


def test_heldout_keys_read_both_id_and_inchikey(tmp_path):
    """
    ต้องเก็บทั้งรหัส ChEMBL และ InChIKey เพราะ InChIKey ในไฟล์ held-out
    มาจากการปรับมาตรฐานของ etl_chembl ซึ่งคนละชุดกับของเรา จึงอาจไม่ตรง
    แต่รหัส ChEMBL ตรงเสมอ
    """
    p = tmp_path / "RAF1_heldout.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["inchikey", "molecule_chembl_id", "canonical_smiles", "pIC50"])
        w.writerow(["KEYAAA", "CHEMBL777", SORAFENIB, "7.0"])
    keys = heldout_keys(p)
    assert "CHEMBL777" in keys
    assert "KEYAAA" in keys


def test_heldout_compounds_are_excluded_from_the_scale(tmp_path):
    """
    🔴 สารฝั่ง held-out ต้องไม่อยู่ในชุดอ้างอิง และ funnel ต้องบันทึกว่าตัดกี่ตัว
    """
    p = tmp_path / "RAF1_ic50.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["canonical_smiles", "pIC50", "molecule_chembl_id"])
        w.writerow([SORAFENIB, "7.5", "CHEMBL1"])
        w.writerow([REGORAFENIB, "6.2", "CHEMBL2"])
        w.writerow([IMATINIB, "8.1", "CHEMBL3"])

    ref = build_target_reference(p, "CRAF", "craf_model", CONFIG,
                                 target_size=10, n_strata=2, seed=42,
                                 exclude_keys={"CHEMBL2"})
    ids = [r["ligand_id"] for r in ref.compounds]
    assert "CHEMBL2" not in ids
    assert len(ids) == 2
    stages = {s.name: s for s in ref.funnel.stages}
    assert stages["exclude_heldout"].n_removed == 1
    ref.funnel.validate()


def test_no_exclusion_stage_when_nothing_to_exclude(tmp_path):
    """ไม่มีอะไรต้องตัด ก็ไม่ควรมีชั้นว่าง ๆ ใน funnel ให้คนอ่านสับสน"""
    p = tmp_path / "t.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles", "pAct", "mol_id"])
        w.writerow([SORAFENIB, "7.5", "CHEMBL1"])
    ref = build_target_reference(p, "CRAF", "craf_model", CONFIG,
                                 10, 2, 42, exclude_keys=None)
    assert "exclude_heldout" not in {s.name for s in ref.funnel.stages}


def test_missing_table_lists_where_it_looked(tmp_path, monkeypatch):
    """
    หาตารางไม่เจอ ต้องบอกว่าไปหามาแล้วที่ไหนบ้าง และสร้างด้วยคำสั่งอะไร

    เทียบด้วย str(Path(d)) ไม่ใช่สตริงที่มี / ตายตัว
    ------------------------------------------------------------------
    Python เขียน path ด้วยตัวคั่นของระบบปฏิบัติการ ข้อความเดียวกันจึงเป็น
    data/processed/chembl บน Linux แต่เป็น data\\processed\\chembl บน Windows

    การแสดงตัวคั่นตามระบบเป็นพฤติกรรมที่ถูกต้อง ผู้ใช้ Windows ก๊อปไปวางใน
    File Explorer ได้ทันที สิ่งที่ผิดคือเทสต์ที่ฮาร์ดโค้ด / ไว้ ซึ่งทำให้
    เครื่อง Windows ขึ้นแดงทั้งที่โค้ดทำงานถูกต้องทุกอย่าง
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ReferenceSetError) as exc:
        find_target_table("RAF1")
    msg = str(exc.value)
    for d in DEFAULT_SEARCH_DIRS:
        assert str(Path(d)) in msg, "ต้องบอกด้วยว่าหาที่ {} มาแล้ว".format(d)
    assert "etl-chembl" in msg


# ===========================================================================
# 🔴 ชุดโครงสร้างที่ 2 (สำหรับ CRR)
#
# CRR วัดว่าอันดับเปลี่ยนไปแค่ไหนเมื่อเปลี่ยนโครงสร้างโปรตีน
# จึงต้องให้ "ทุกอย่างเหมือนเดิมยกเว้นโครงสร้าง" ไม่งั้นค่าที่ได้จะปนกัน
# สองเรื่อง แล้วแยกไม่ออกว่าอันดับเปลี่ยนเพราะอะไร
# ===========================================================================

from src.reference_set import receptor_not_ready            # noqa: E402


def test_receptor_without_a_box_is_not_ready():
    """
    🔴 มีอยู่ใน config ไม่ได้แปลว่าใช้ได้

    craf_9o0v ถูกเขียนไว้ใน config ตั้งแต่ต้นเพื่อวางแผน แต่ center/size
    ยังเป็น null ถ้าปล่อยให้สร้าง worklist ไปด้วย งานทุกชิ้นจะล้มเหลว
    ตอน dock หลังจากผู้ใช้สั่งรันทิ้งไว้ข้ามคืนไปแล้ว
    """
    why = receptor_not_ready("craf_9o0v", {
        "center": None, "size": None, "pdbqt": "receptors/craf_9o0v.pdbqt"})
    assert why is not None
    assert "กล่อง" in why


def test_receptor_without_a_file_is_not_ready(tmp_path):
    why = receptor_not_ready("x", {
        "center": [0, 0, 0], "size": [20, 20, 20],
        "pdbqt": str(tmp_path / "ไม่มีไฟล์นี้.pdbqt")})
    assert why is not None and "ไม่พบไฟล์" in why


def test_receptor_with_box_and_file_is_ready(tmp_path):
    f = tmp_path / "r.pdbqt"
    f.write_text("x", encoding="utf-8")
    assert receptor_not_ready("x", {
        "center": [1.0, 2.0, 3.0], "size": [20, 20, 20],
        "pdbqt": str(f)}) is None


def test_real_config_set2_craf_and_vegfr2_are_both_ready():
    """
    สถานะจริงของโครงงาน: ทั้ง VEGFR2 (3WZD) และ C-RAF (9O0V) มีโครงสร้าง
    ชุดที่ 2 ที่เตรียมเสร็จแล้ว (คำนวณกล่อง docking + redock ลิแกนด์ร่วมผลึก
    กลับเข้าช่องผ่านเกณฑ์) จึงทำ CRR ได้ทั้งสองเป้าหมาย

    🔴 ย้ำข้อจำกัดที่ต้องเขียนในรายงาน: craf_9o0v เป็น 9O0V กลายพันธุ์ DFG-in
    ลิแกนด์ร่วมผลึกเป็น type I.5 (PLX4720) ไม่ใช่ type II อย่างซอราเฟนิบ
    redock ที่ผ่าน (1.72 Å) จึงยืนยันแค่ท่า type I.5 ไม่ใช่ท่าที่ซอราเฟนิบจับ
    ใช้เป็นชุดทดสอบความสม่ำเสมอเท่านั้น (set 2) ตามที่ config กำหนด
    """
    recs = CONFIG["receptors"]
    assert receptor_not_ready("craf_9o0v", recs["craf_9o0v"]) is None
    assert receptor_not_ready("vegfr2_3wzd", recs["vegfr2_3wzd"]) is None


def _tiny_table(path, n=12, seed=0):
    """
    ตาราง IC50 เล็ก ๆ สำหรับเทสต์

    🔴 ห้ามใช้ไฟล์ ChEMBL จริงในเทสต์ที่เรียก main()
    ไฟล์จริงมี 650 สารต่อเป้าหมาย การปรับมาตรฐานด้วย RDKit ใช้เวลานาน
    เรียกไม่กี่ครั้งก็ทำให้ชุดเทสต์ทั้งชุดช้าเกินกว่าจะรันบ่อย ๆ
    แล้วคนจะเลิกรันเทสต์ ซึ่งแย่กว่าการมีเทสต์ที่ครอบคลุมน้อยลงนิดหน่อย
    """
    import itertools
    subs = ["F", "Cl", "C", "OC", "N", "Br", "CC", "O", "C#N", "CO", "I", "CCC"]
    rows = []
    for i in range(n):
        smi = "c1ccc({})cc1NC(=O)Nc1ccc({})cc1".format(
            subs[i % len(subs)], subs[(i * 5 + seed) % len(subs)])
        rows.append({"canonical_smiles": smi,
                     "pIC50": round(4.5 + i * 0.4, 2),
                     "molecule_chembl_id": "CHEMBL{}{:03d}".format(seed, i)})
    fields = ["canonical_smiles", "pIC50", "molecule_chembl_id"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def _run_ref(tmp_path, out, wl, extra=()):
    from src.reference_set import main as ref_main
    craf = _tiny_table(tmp_path / "RAF1_reference_set.csv", seed=1)
    kdr = _tiny_table(tmp_path / "KDR_reference_set.csv", seed=2)
    args = ["--craf", str(craf), "--vegfr2", str(kdr),
            "--out-dir", str(out), "--worklist-dir", str(wl), *extra]
    return ref_main(args)


def test_set2_uses_exactly_the_same_compounds_as_set1(tmp_path):
    """
    🔴 ข้อที่สำคัญที่สุดของ CRR

    ถ้าชุดที่ 2 เลือกสารอ้างอิงคนละชุด ค่า CRR จะปนกันระหว่าง
    "โครงสร้างต่างกัน" กับ "ชุดสารอ้างอิงต่างกัน" แล้วตีความไม่ได้เลย
    """
    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl) == 0
    assert _run_ref(tmp_path, out, wl, ["--set", "2"]) == 0

    def ligand_ids(path):
        with open(path, newline="", encoding="utf-8") as fh:
            return [r["ligand_id"] for r in csv.DictReader(fh)]

    one = ligand_ids(wl / "reference_vegfr2.csv")
    two = ligand_ids(wl / "reference_vegfr2_set2.csv")
    assert one and one == two, "ชุดที่ 2 ต้องใช้สารชุดเดียวกับชุดที่ 1 เป๊ะ"


def test_set2_points_at_the_second_receptor(tmp_path):
    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl, ["--set", "2"]) == 0
    with open(wl / "reference_vegfr2_set2.csv", newline="",
              encoding="utf-8") as fh:
        receptors = {r["receptor"] for r in csv.DictReader(fh)}
    assert receptors == {"vegfr2_3wzd"}


def test_set1_still_points_at_the_first_receptor(tmp_path):
    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl) == 0
    with open(wl / "reference_vegfr2.csv", newline="", encoding="utf-8") as fh:
        assert {r["receptor"] for r in csv.DictReader(fh)} == {"vegfr2_4asd"}


def test_set2_filenames_do_not_overwrite_set1(tmp_path):
    """ไฟล์ของสองชุดต้องอยู่คนละชื่อ ไม่งั้นรันชุดที่ 2 แล้วชุดที่ 1 หาย"""
    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl) == 0
    assert _run_ref(tmp_path, out, wl, ["--set", "2"]) == 0
    for name in ("reference_vegfr2.csv", "reference_vegfr2_set2.csv"):
        assert (wl / name).exists(), name
    for name in ("reference_ligands.csv", "reference_ligands_set2.csv"):
        assert (out / name).exists(), name


def test_set2_now_processes_craf_after_prep(tmp_path, capsys):
    """
    craf_9o0v เตรียมเสร็จแล้ว ชุดที่ 2 จึงต้องทำ C-RAF ด้วย ไม่ข้าม
    (ก่อนหน้านี้ข้ามเพราะยังไม่ได้คำนวณกล่อง docking)
    """
    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl, ["--set", "2"]) == 0
    text = capsys.readouterr().out
    assert "ข้าม craf_9o0v" not in text
    assert (wl / "reference_craf_set2.csv").exists()
    assert (wl / "reference_vegfr2_set2.csv").exists()


def test_set2_still_skips_a_receptor_that_is_not_ready(tmp_path, capsys):
    """
    กลไก "ข้ามตัวที่ยังไม่พร้อม" ต้องยังทำงาน ไม่ใช่ล้มทั้งคำสั่ง
    จำลองด้วย config ที่ลบกล่อง docking ของ craf_9o0v ออก (center/size = null)
    """
    import yaml

    cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
    cfg["receptors"]["craf_9o0v"]["center"] = None
    cfg["receptors"]["craf_9o0v"]["size"] = None
    cfg_path = tmp_path / "config_craf_notready.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    out, wl = tmp_path / "o", tmp_path / "w"
    assert _run_ref(tmp_path, out, wl, ["--set", "2", "--config", str(cfg_path)]) == 0
    text = capsys.readouterr().out
    assert "ข้าม craf_9o0v" in text
    assert not (wl / "reference_craf_set2.csv").exists()
    assert (wl / "reference_vegfr2_set2.csv").exists()


# ===========================================================================
# B-RAF — เป้าหมายที่สามที่ข้อเสนอกำหนดเป็นตัวชี้วัดเสริม
# ===========================================================================

def test_braf_is_a_known_target():
    """
    ข้อเสนอ 6.2 ข้อ 10 กำหนดให้ dock ชุดสารอ้างอิงของ B-RAF ด้วย
    เพื่อใช้เปอร์เซ็นไทล์ B-RAF เป็นตัวชี้วัดเสริม (6.3 ข้อ 6 และ 8)
    """
    from src.reference_set import TARGET_GENES

    assert TARGET_GENES["BRAF"] == "BRAF"
    assert set(TARGET_GENES) >= {"CRAF", "VEGFR2", "BRAF"}


def test_default_targets_do_not_include_braf():
    """
    🔴 ค่าเริ่มต้นต้องไม่เปลี่ยน

    ชุดสารอ้างอิงของ C-RAF และ VEGFR2 ถูก dock ไปแล้ว 394 CPU-hours
    ถ้าค่าเริ่มต้นเปลี่ยนไปรวม B-RAF ด้วย การรัน reference-set ซ้ำ
    จะเขียนทับไฟล์เดิม แล้วไม่มีใครรู้ว่าของเดิมเปลี่ยนไปหรือไม่
    """
    from src.reference_set import DEFAULT_TARGETS

    assert list(DEFAULT_TARGETS) == ["CRAF", "VEGFR2"]


def test_target_filter_changes_the_output_names():
    """
    🔴 รันเฉพาะ B-RAF ต้องไม่เขียนทับไฟล์ของสองเป้าหมายเดิม

    ถ้าเขียนชื่อเดียวกัน ไฟล์ reference_ligands.csv ที่ใช้อยู่จะหาย
    แล้ว load-reference รอบถัดไปจะไม่เห็นสารอ้างอิงของ C-RAF เลย
    """
    from src.reference_set import output_suffix

    assert output_suffix(1, ["CRAF", "VEGFR2"]) == ""
    assert output_suffix(2, ["CRAF", "VEGFR2"]) == "_set2"
    assert output_suffix(1, ["BRAF"]) == "_braf"
    assert output_suffix(1, ["BRAF", "CRAF"]) == "_braf_craf"


def test_an_unknown_target_is_refused():
    from src.reference_set import ReferenceSetError, resolve_targets

    with pytest.raises(ReferenceSetError) as exc:
        resolve_targets(["EGFR"])
    assert "BRAF" in str(exc.value)


def test_resolve_targets_keeps_the_order_given():
    from src.reference_set import resolve_targets

    assert resolve_targets(["BRAF"]) == ["BRAF"]
    assert resolve_targets(None) == ["CRAF", "VEGFR2"]
