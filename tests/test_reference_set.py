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
