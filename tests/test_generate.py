# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/generate.py

เน้นสองเรื่อง
  1. การคัดกรองให้ผลตรงกับ legacy/generate_library.py ที่สร้างไลบรารีจริง
  2. ตัวเลขใน attrition table บวกลบลงตัวเสมอ (ไม่มีโมเลกุลหายหรือโผล่มาลอย ๆ)
"""

from __future__ import annotations

import copy
import csv
import io

import pytest
from rdkit import Chem

from conftest import seed_receptor  # noqa: F401  (ใช้ fixture ร่วมจาก conftest)
from src.generate import (
    LibraryResult,
    build_library,
    describe_scaffold,
    read_library_csv,
    scaffold_and_replace_ids,
    write_outputs,
    write_to_database,
)


@pytest.fixture
def sorafenib(base_config) -> str:
    return base_config["chemistry"]["reference_ligand"]["smiles"]


@pytest.fixture
def tmp_config(base_config, tmp_path):
    """config ที่ชี้ output ไปโฟลเดอร์ชั่วคราว จะได้ไม่เขียนทับของจริง"""
    cfg = copy.deepcopy(base_config)
    cfg["generation"]["outputs"] = {
        "raw_csv": str(tmp_path / "library_raw.csv"),
        "annotated_csv": str(tmp_path / "annotated.csv"),
        "filtered_csv": str(tmp_path / "filtered.csv"),
        "funnel_csv": str(tmp_path / "funnel.csv"),
        "log_json": str(tmp_path / "log.json"),
    }
    return cfg


# ===========================================================================
# แกนและตำแหน่งที่ดัดแปลงได้
# ===========================================================================

def test_scaffold_16_atoms_and_16_modifiable(base_config, sorafenib):
    """
    ซอราเฟนิบมี 32 อะตอมหนัก = แกน 16 + ดัดแปลงได้ 16

    ตรงกับที่ CLAUDE.md บันทึกไว้ และเป็นตัวเลขที่ส่งให้ CReM เป็น replace_ids
    ถ้าผิด CReM จะไปแตะแกน ทำให้อนุพันธ์ที่ได้ไม่ใช่อนุพันธ์ของซอราเฟนิบอีกต่อไป
    """
    scaffold_ids, replace_ids = scaffold_and_replace_ids(base_config)

    assert len(scaffold_ids) == 16
    assert len(replace_ids) == 16
    assert set(scaffold_ids) & set(replace_ids) == set()
    assert len(scaffold_ids) + len(replace_ids) == \
        Chem.MolFromSmiles(sorafenib).GetNumAtoms()


def test_scaffold_ids_match_legacy_computation(base_config, sorafenib):
    """
    🔴 ต้องได้ชุดอะตอมเดียวกับที่ legacy/generate_library.py คำนวณ

    ถ้าต่างกันแม้อะตอมเดียว CReM จะดัดแปลงคนละตำแหน่ง ทำให้ไลบรารีใหม่
    ไม่มีทางตรงกับไลบรารีเดิม 3,864 ตัวที่ตรวจแล้ว
    """
    legacy_smarts = "c1ccccc1[NX3][CX3](=[OX1])[NX3]c1ccccc1"
    mol = Chem.MolFromSmiles(sorafenib)
    legacy_scaffold = set(mol.GetSubstructMatches(Chem.MolFromSmarts(legacy_smarts))[0])
    legacy_replace = sorted(set(range(mol.GetNumAtoms())) - legacy_scaffold)

    scaffold_ids, replace_ids = scaffold_and_replace_ids(base_config)
    assert set(scaffold_ids) == legacy_scaffold
    assert replace_ids == legacy_replace


def test_wrong_scaffold_smarts_is_rejected(base_config):
    """SMARTS ที่ match จำนวนอะตอมไม่ตรงกับที่ประกาศไว้ ต้องโยน error ไม่ใช่ปล่อยผ่าน"""
    cfg = copy.deepcopy(base_config)
    cfg["chemistry"]["scaffold"]["smarts"] = "[NX3][CX3](=[OX1])[NX3]"   # urea เปล่า ๆ 4 อะตอม

    with pytest.raises(ValueError) as exc:
        scaffold_and_replace_ids(cfg)
    assert "16" in str(exc.value)


def test_describe_scaffold_mentions_key_numbers(base_config):
    text = describe_scaffold(base_config)
    assert "16 อะตอม" in text
    assert "32" in text


# ===========================================================================
# ขั้นตอนการคัดกรอง
# ===========================================================================

@pytest.fixture
def mixed_input(sorafenib) -> list[str]:
    """ชุดทดสอบที่ครอบคลุมทุกเหตุผลที่โมเลกุลจะถูกตัดออก"""
    return [
        sorafenib,                                              # ผ่าน
        sorafenib,                                              # ซ้ำ -> ตัด
        "COc1ccc(NC(=O)Nc2ccc(Cl)c(C(F)(F)F)c2)cc1",            # ผ่าน
        "O=Cc1ccc(NC(=O)Nc2ccccc2)cc1",                         # Brenk (อัลดีไฮด์)
        "CCCCCCCC",                                             # ไม่มีแกน
        "C(C)(C)(C)(C)C",                                       # SMILES ผิดกฎเคมี
    ]


def test_funnel_counts_balance(base_config, mixed_input):
    """
    ทุกชั้นต้องต่อเนื่องกัน และยอดสุดท้ายต้องเท่ากับจำนวนที่เก็บไว้จริง

    นี่คือข้อตรวจที่สำคัญที่สุดของ attrition table ถ้าตัวเลขไม่ลงตัว
    กรรมการจะจับได้ทันทีว่ารายงานมีอะไรผิด
    """
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    result.funnel.validate()        # โยน FunnelError ถ้าชั้นไหนไม่ต่อเนื่อง

    assert result.funnel.n_start == len(mixed_input)
    assert result.funnel.n_final == result.n_kept
    assert all(r["passed"] for r in result.kept)


def test_each_rejection_reason_is_counted(base_config, mixed_input):
    """แต่ละขั้นต้องตัดออกตามเหตุผลที่คาดไว้พอดี"""
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    stages = {s.name: s for s in result.funnel.stages}

    assert stages["อ่าน SMILES ได้"].n_removed == 1          # C(C)(C)(C)(C)C
    assert stages["แกน diaryl urea ยังอยู่"].n_removed == 1   # CCCCCCCC
    assert stages["ไม่ซ้ำ (InChIKey)"].n_removed == 1         # ซอราเฟนิบซ้ำ
    assert stages["ไม่ติด Brenk"].n_removed == 1              # อัลดีไฮด์
    assert result.n_kept == 2


def test_every_kept_molecule_has_the_scaffold(base_config, mixed_input):
    """
    ทุกโมเลกุลที่เก็บไว้ต้องมีแกน diaryl urea ครบ

    ไลบรารีเดิมได้ 3,864/3,864 คือแกนไม่หายเลยสักตัว
    """
    from src.filters import has_scaffold

    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    assert result.kept
    assert all(has_scaffold(r["smiles"], base_config) for r in result.kept)


def test_ligand_id_format_matches_legacy(base_config, mixed_input):
    """รหัสต้องเป็น SOR00001, SOR00002, ... ตรงกับรูปแบบที่ไลบรารีเดิมใช้"""
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    ids = [r["ligand_id"] for r in result.kept]

    assert ids == ["SOR{:05d}".format(i + 1) for i in range(len(ids))]
    assert ids[0] == "SOR00001"


def test_annotated_keeps_rejected_molecules_with_reasons(base_config, mixed_input):
    """
    ตารางฉบับเต็มต้องเก็บโมเลกุลที่ถูกตัดไว้ด้วย พร้อมเหตุผล

    เพื่อให้ตรวจย้อนกลับได้ว่าโมเลกุลไหนหายไปในขั้นไหนเพราะอะไร
    ซึ่งจำเป็นต่อการเขียนข้อจำกัดในรายงาน
    """
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    rejected = [r for r in result.annotated if not r["passed"]]

    assert rejected
    assert all(r["reject_reason"] for r in rejected)
    assert any("Brenk" in r["reject_reason"] for r in rejected)


def test_compute_only_columns_are_present(base_config, mixed_input):
    """QED / SA score / Tanimoto ต้องถูกคำนวณและบันทึก แม้ไม่ได้ใช้ตัดออก"""
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    row = result.kept[0]
    for col in ["QED", "SA_score", "tanimoto_to_sorafenib", "tanimoto_band",
                "murcko_scaffold"]:
        assert col in row, col


# ===========================================================================
# โหมด import
# ===========================================================================

def _write_library_csv(path, rows):
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def test_import_csv_roundtrip(base_config, tmp_path, sorafenib):
    """
    เขียนไฟล์แบบเดียวกับ library_filtered.csv เดิม แล้วนำเข้ากลับมา
    ต้องได้จำนวนและ SMILES ตรงเดิม
    """
    rows = [
        {"ligand_id": "SOR00001", "smiles": sorafenib, "inchikey": "x"},
        {"ligand_id": "SOR00002",
         "smiles": "COc1ccc(NC(=O)Nc2ccc(Cl)c(C(F)(F)F)c2)cc1", "inchikey": "y"},
    ]
    path = _write_library_csv(tmp_path / "library_filtered.csv", rows)

    read_back = read_library_csv(path)
    assert len(read_back) == 2
    assert read_back[0]["ligand_id"] == "SOR00001"

    result = build_library([r["smiles"] for r in read_back], base_config,
                           source_label="นำเข้าจากไฟล์เดิม")
    assert result.n_kept == 2
    assert result.warnings == []


def test_import_warns_when_standardization_changes_smiles(base_config, tmp_path):
    """
    ถ้า SMILES ในไฟล์เดิมเปลี่ยนไปเมื่อปรับมาตรฐานด้วยโมดูลใหม่ ต้องเตือน

    เป็นสัญญาณว่าโมดูลใหม่ไม่เข้ากับโค้ดที่สร้างไลบรารีเดิม ซึ่งจะทำให้
    ข้อมูลที่ส่งผู้เชี่ยวชาญกับที่อยู่ในฐานข้อมูลไม่ตรงกัน ต้องรู้ทันที ไม่ใช่ปล่อยเงียบ
    """
    # เขียน SMILES ที่ยังไม่ปรับมาตรฐาน (มีเกลือติด) เข้าไป
    dirty = "COc1ccc(NC(=O)Nc2ccc(Cl)c(C(F)(F)F)c2)cc1.Cl"
    result = build_library([dirty], base_config, source_label="นำเข้า",
                           expected_smiles={dirty: dirty})

    assert result.warnings, "ควรเตือนเมื่อ SMILES เปลี่ยนหลังปรับมาตรฐาน"
    assert "ต่างจากไฟล์เดิม" in result.warnings[0]


def test_read_library_csv_rejects_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("ligand_id,foo\nSOR00001,1\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        read_library_csv(path)
    assert "smiles" in str(exc.value)


def test_read_library_csv_handles_bom(tmp_path, sorafenib):
    """ไฟล์ที่เขียนด้วย utf-8-sig (มี BOM สำหรับ Excel) ต้องอ่านได้ปกติ"""
    path = tmp_path / "bom.csv"
    with io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write("ligand_id,smiles\nSOR00001,{}\n".format(sorafenib))
    rows = read_library_csv(path)
    assert rows[0]["ligand_id"] == "SOR00001"
    assert rows[0]["smiles"] == sorafenib


# ===========================================================================
# การเขียนลงฐานข้อมูลและไฟล์
# ===========================================================================

def test_write_to_database_creates_molecules_and_structures(
    base_config, make_db, mixed_input
):
    """
    โมเลกุลและ protonation state ทุกรูปต้องถูกเขียนลงฐานข้อมูล
    และจำนวน structure ต้องไม่น้อยกว่าจำนวนโมเลกุล
    """
    db = make_db()
    run_id = db.start_run(command="test")
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")

    n_mol, n_struct = write_to_database(result, base_config, db, run_id, "test")

    assert n_mol == result.n_kept
    assert n_struct >= n_mol, "ทุกโมเลกุลต้องมี protonation state อย่างน้อย 1 รูป"
    assert db.conn.execute(
        "SELECT COUNT(*) AS n FROM molecules").fetchone()["n"] == n_mol
    assert db.conn.execute(
        "SELECT COUNT(*) AS n FROM structures").fetchone()["n"] == n_struct


def test_database_rows_link_back_to_run(base_config, make_db, mixed_input):
    """ทุกโมเลกุลต้องสาวกลับไปหา run ที่สร้างมันได้ (provenance)"""
    db = make_db()
    run_id = db.start_run(command="test")
    result = build_library(mixed_input, base_config, source_label="ทดสอบ")
    write_to_database(result, base_config, db, run_id, "crem")

    row = db.conn.execute(
        """SELECT m.source, m.generation_params, r.config_hash
             FROM molecules m JOIN runs r ON r.id = m.run_id LIMIT 1"""
    ).fetchone()
    assert row["source"] == "crem"
    assert "radius" in row["generation_params"]
    assert row["config_hash"]


def test_write_outputs_creates_all_files(tmp_config, mixed_input):
    """ต้องเขียนไฟล์ผลลัพธ์ครบทุกตัว และ funnel CSV ต้องมี BOM ให้ Excel อ่านไทยออก"""
    result = build_library(mixed_input, tmp_config, source_label="ทดสอบ")
    written = write_outputs(result, tmp_config, raw_smiles=mixed_input)

    for key in ["raw_csv", "annotated_csv", "filtered_csv", "funnel_csv", "log_json"]:
        assert written[key].exists(), key

    assert written["funnel_csv"].read_bytes().startswith(b"\xef\xbb\xbf")

    import json
    log = json.loads(written["log_json"].read_text(encoding="utf-8"))
    assert log["n_final"] == result.n_kept
    assert len(log["scaffold_atom_ids"]) == 16
    assert log["generation"]["seed"] == 42
