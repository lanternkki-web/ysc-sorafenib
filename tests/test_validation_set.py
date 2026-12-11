# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/validation_set.py

ชุดนี้คือ "เกณฑ์กลาง" เดียวของโครงงาน — ฤทธิ์ที่วัดจริงในห้องปฏิบัติการ
ถ้าตรงนี้ผิด ข้อสรุปทั้งหมดในตอนที่ 10 จะผิดตามโดยไม่มีอะไรฟ้อง
"""

from __future__ import annotations

import csv

import pytest

from src.db import load_config
from src.errors import SetupError
from src.validation_set import (
    COLUMN_CRAF,
    COLUMN_VEGFR2,
    RANKED_TARGETS,
    VALIDATION_SOURCE,
    prepare_rows,
    read_overlap,
    usable_receptors,
    write_ligand_csv,
    write_worklist,
)

CONFIG = load_config("config/config.yaml")

# ยาจริงที่ปรับมาตรฐานได้แน่นอน
SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
IMATINIB = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
UREA = "c1ccc(NC(=O)Nc2ccccc2)cc1"


def write_overlap(path, rows):
    fields = ["inchikey", "molecule_chembl_id", "canonical_smiles",
              "murcko_scaffold", COLUMN_CRAF, COLUMN_VEGFR2,
              "delta_pIC50", "spread_a", "spread_b", "strict"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return path


# ===========================================================================
# 🔴 ทิศของ delta — ผิดแล้วสหสัมพันธ์จะกลับทิศทั้งหมด
# ===========================================================================

def test_delta_is_craf_minus_vegfr2(tmp_path):
    """
    🔴 delta สูง = เลือกจำเพาะ C-RAF มากกว่า ซึ่งคือสิ่งที่โครงงานต้องการ

    ถ้าสลับ a กับ b ค่าสหสัมพันธ์กับ RSPI จะออกมาเป็นลบ แล้วจะสรุปผิดว่า
    "วิธีของเราทำนายกลับทิศ" ทั้งที่จริงแค่อ่านคอลัมน์สลับกัน
    """
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0,
         COLUMN_VEGFR2: 6.0, "molecule_chembl_id": "CHEMBL1", "strict": "True"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    assert rows[0]["pIC50_craf"] == 8.0
    assert rows[0]["pIC50_vegfr2"] == 6.0
    assert rows[0]["delta_pIC50"] == pytest.approx(2.0)


def test_craf_selective_compound_ranks_above_vegfr2_selective(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": IMATINIB, COLUMN_CRAF: 5.0, COLUMN_VEGFR2: 9.0,
         "molecule_chembl_id": "VEGFR2_SELECTIVE", "strict": "True"},
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 9.0, COLUMN_VEGFR2: 5.0,
         "molecule_chembl_id": "CRAF_SELECTIVE", "strict": "True"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    assert rows[0]["molecule_chembl_id"] == "CRAF_SELECTIVE"
    assert rows[0]["delta_pIC50"] > 0 > rows[-1]["delta_pIC50"]


def test_delta_is_recomputed_not_read_from_file(tmp_path):
    """
    คำนวณ delta ใหม่จากค่าดิบ ไม่เชื่อคอลัมน์ delta ของไฟล์ต้นทาง
    เพื่อให้ทิศของเครื่องหมายมาจากที่เดียว ตรวจสอบได้ที่เดียว
    """
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0, COLUMN_VEGFR2: 6.0,
         "delta_pIC50": -99.0, "molecule_chembl_id": "X", "strict": "True"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    assert rows[0]["delta_pIC50"] == pytest.approx(2.0)


# ===========================================================================
# 🔴 InChIKey ต้องมาจากการปรับมาตรฐานของเราเอง
# ===========================================================================

def test_inchikey_comes_from_our_standardization(tmp_path):
    """
    🔴 คะแนน docking ในฐานข้อมูลผูกกับโมเลกุลที่ผ่านการปรับมาตรฐานของเรา

    ถ้าใช้ InChIKey ของ ChEMBL ตรง ๆ จะจับคู่กับคะแนนไม่ได้ แล้วตอนที่ 10
    จะได้ชุดว่างเปล่าโดยไม่มีข้อความผิดพลาดอะไรเลย
    """
    from src.standardize import standardize_smiles

    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0, COLUMN_VEGFR2: 6.0,
         "inchikey": "คีย์ปลอมจากไฟล์", "molecule_chembl_id": "X",
         "strict": "True"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    assert rows[0]["inchikey"] == standardize_smiles(SORAFENIB, CONFIG).inchikey
    assert rows[0]["inchikey"] != "คีย์ปลอมจากไฟล์"


def test_unparseable_smiles_is_dropped_with_reason(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0, COLUMN_VEGFR2: 6.0,
         "molecule_chembl_id": "OK", "strict": "True"},
        {"canonical_smiles": "C1CC", COLUMN_CRAF: 7.0, COLUMN_VEGFR2: 7.0,
         "molecule_chembl_id": "BAD", "strict": "True"},
    ])
    rows, dropped = prepare_rows(read_overlap(p), CONFIG)
    assert len(rows) == 1 and len(dropped) == 1
    assert "BAD" in dropped[0]


def test_duplicate_molecules_are_collapsed(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0, COLUMN_VEGFR2: 6.0,
         "molecule_chembl_id": "A", "strict": "True"},
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.1, COLUMN_VEGFR2: 6.1,
         "molecule_chembl_id": "B", "strict": "True"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    assert len(rows) == 1


def test_bad_pic50_value_is_dropped(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: "ไม่ใช่เลข",
         COLUMN_VEGFR2: 6.0, "molecule_chembl_id": "X", "strict": "True"},
    ])
    rows, dropped = prepare_rows(read_overlap(p), CONFIG)
    assert rows == [] and len(dropped) == 1


def test_strict_flag_is_read(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [
        {"canonical_smiles": SORAFENIB, COLUMN_CRAF: 8.0, COLUMN_VEGFR2: 6.0,
         "molecule_chembl_id": "A", "strict": "True"},
        {"canonical_smiles": UREA, COLUMN_CRAF: 7.0, COLUMN_VEGFR2: 7.0,
         "molecule_chembl_id": "B", "strict": "False"},
    ])
    rows, _ = prepare_rows(read_overlap(p), CONFIG)
    by_id = {r["molecule_chembl_id"]: r for r in rows}
    assert by_id["A"]["strict"] is True
    assert by_id["B"]["strict"] is False


# ===========================================================================
# 🔴 เลือก receptor ให้ถูก
# ===========================================================================

def test_braf_is_excluded_from_the_validation_docking():
    """
    🔴 B-RAF มี receptor ใน config แต่ไม่ได้อยู่ในวัตถุประสงค์ทั้งสอง
    ถ้าไม่กรองออกจะสร้างงาน docking เพิ่ม 48 งานที่ไม่มีใครเอาผลไปใช้
    """
    names = [n for n, _t in usable_receptors(CONFIG, [1])]
    assert "braf_1uwh" not in names
    assert "craf_model" in names and "vegfr2_4asd" in names


def test_set2_includes_both_ready_second_structures():
    # เตรียม craf_9o0v เสร็จแล้ว (คำนวณกล่อง + redock ผ่าน) จึงเข้าชุดที่ 2 ด้วย
    # ทั้งคู่ — ก่อนหน้านี้มีแต่ vegfr2_3wzd เพราะ C-RAF ชุดที่ 2 ยังไม่พร้อม
    names = [n for n, _t in usable_receptors(CONFIG, [1, 2])]
    assert "vegfr2_3wzd" in names
    assert "craf_9o0v" in names


def test_every_chosen_receptor_is_a_ranked_target():
    for _name, target in usable_receptors(CONFIG, [1, 2]):
        assert target.upper() in RANKED_TARGETS


def test_targets_can_be_narrowed():
    names = [n for n, _t in usable_receptors(CONFIG, [1], targets=["VEGFR2"])]
    assert names == ["vegfr2_4asd"]


# ===========================================================================
# ไฟล์ที่เขียนต้องเข้ากับเครื่องมือที่มีอยู่
# ===========================================================================

def test_ligand_csv_matches_what_load_reference_reads(tmp_path):
    from src.reference_db import read_reference_csv

    rows = [{"ligand_id": "VAL_CHEMBL1", "smiles": SORAFENIB,
             "inchikey": "K", "pIC50_craf": 8.0, "pIC50_vegfr2": 6.0,
             "delta_pIC50": 2.0, "strict": True,
             "molecule_chembl_id": "CHEMBL1", "input_smiles": SORAFENIB}]
    p = write_ligand_csv(rows, tmp_path / "v.csv")
    pairs = read_reference_csv(p)
    assert pairs == [("VAL_CHEMBL1", SORAFENIB)]


def test_ligand_csv_keeps_the_measured_activity(tmp_path):
    """ค่าที่วัดจริงต้องอยู่ในไฟล์เดียวกับ SMILES ที่ dock เพื่อจับคู่ได้ภายหลัง"""
    rows = [{"ligand_id": "VAL_A", "smiles": SORAFENIB, "inchikey": "K",
             "pIC50_craf": 8.25, "pIC50_vegfr2": 6.5, "delta_pIC50": 1.75,
             "strict": True, "molecule_chembl_id": "CHEMBL1",
             "input_smiles": SORAFENIB}]
    p = write_ligand_csv(rows, tmp_path / "v.csv")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        got = next(csv.DictReader(fh))
    assert got["pIC50_craf"] == "8.25"
    assert got["delta_pIC50"] == "1.75"


def test_worklist_pairs_every_compound_with_the_receptor(tmp_path):
    from src.reference_db import read_worklist

    rows = [{"ligand_id": "VAL_A"}, {"ligand_id": "VAL_B"}]
    p = write_worklist(rows, "craf_model", tmp_path / "w.csv")
    assert read_worklist(p) == [("VAL_A", "craf_model"),
                                ("VAL_B", "craf_model")]


# ===========================================================================
# ข้อความผิดพลาด
# ===========================================================================

def test_missing_overlap_file_names_the_command(tmp_path):
    with pytest.raises(SetupError, match="etl-chembl"):
        read_overlap(tmp_path / "ไม่มีไฟล์.csv")


def test_missing_column_lists_what_was_found(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SetupError) as exc:
        read_overlap(p)
    assert COLUMN_CRAF in str(exc.value)


def test_empty_file_is_refused(tmp_path):
    p = write_overlap(tmp_path / "o.csv", [])
    with pytest.raises(SetupError, match="ว่าง"):
        read_overlap(p)


def test_cli_knows_the_validation_step():
    from src.cli import STEPS
    assert "validation-set" in {name for name, _m, _d in STEPS}


def test_source_label_is_distinct_from_reference():
    """ป้ายต้องไม่ชนกับ 'reference' ไม่งั้นจะปนเข้าสเกลเปอร์เซ็นไทล์"""
    assert VALIDATION_SOURCE != "reference"
