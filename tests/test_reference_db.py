# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/reference_db.py — นำชุดสารอ้างอิงเข้าฐานข้อมูลเพื่อรอ dock

ทำไมต้องมีโมดูลนี้
---------------------------------------------------------------------------
คะแนน Vina ดิบเทียบข้ามเป้าหมายไม่ได้ เพราะ C-RAF กับ VEGFR2 มีโพรงต่างกัน
วิธีแก้ของโครงงานคือแปลงเป็นเปอร์เซ็นไทล์เทียบกับสารที่รู้ฤทธิ์จริงของเป้าหมายนั้น
ซึ่งแปลว่า **ต้อง dock ชุดสารอ้างอิงด้วย** ไม่ใช่แค่ไลบรารีอนุพันธ์

reference_set.py สร้างรายชื่อสารอ้างอิงไว้แล้ว แต่ยังอยู่ในไฟล์ CSV
โมดูลนี้พามันเข้าฐานข้อมูลเพื่อให้ `enqueue` สร้างคิวงานให้ได้ตามปกติ

🔴 สิ่งที่สำคัญที่สุดของไฟล์นี้
---------------------------------------------------------------------------
สารอ้างอิงต้องแยกออกจากไลบรารีได้เสมอ (`molecules.source = 'reference'`)
เพราะมันทำหน้าที่ "นิยามสเกล" ไม่ใช่ "ผู้สมัครที่เราจะพัฒนา"
ถ้าปนกันแล้วแยกไม่ออก สารอ้างอิงจะโผล่ไปอยู่ในอันดับผลลัพธ์สุดท้าย
ซึ่งผิดความหมายทั้งหมด และเป็นความผิดพลาดที่ไม่มีอะไรในตัวเลขฟ้องให้เห็น
"""

from __future__ import annotations

import copy
import csv
import io
from pathlib import Path

import pytest

from src.db import Database
from src.errors import SetupError
from src.reference_db import load_reference_ligands

REFERENCE_SMILES = [
    ("REF00001", "CCOc1ccccc1"),
    ("REF00002", "c1ccc2ccccc2c1"),
    ("REF00003", "CC(=O)Nc1ccccc1"),
    ("REF00004", "COc1ccc(CCN)cc1"),
]


def _write_reference_csv(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "smiles"])
        for lig_id, smi in rows:
            w.writerow([lig_id, smi])
    return path


@pytest.fixture
def db(tmp_path, base_config):
    cfg = copy.deepcopy(base_config)
    database = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    database.init_schema()
    yield database
    database.close()


# ===========================================================================
# 1. หน้าที่หลัก
# ===========================================================================

def test_reference_ligands_enter_the_database(db, tmp_path, base_config):
    """สารอ้างอิงต้องเข้าไปอยู่ในตาราง molecules และ structures ครบทุกตัว"""
    path = _write_reference_csv(tmp_path / "reference_ligands.csv", REFERENCE_SMILES)

    run_id = db.start_run(command="load reference")
    report = load_reference_ligands(db, path, config=base_config, run_id=run_id)

    assert report.loaded == 4
    n = db.conn.execute("SELECT COUNT(*) AS n FROM structures").fetchone()["n"]
    assert n == 4


def test_reference_molecules_are_marked_as_reference(db, tmp_path, base_config):
    """
    ต้องติดป้าย source='reference' ให้แยกออกจากไลบรารีได้เสมอ

    สารอ้างอิงทำหน้าที่นิยามสเกลของเปอร์เซ็นไทล์ ไม่ใช่ผู้สมัครที่เราจะพัฒนา
    ถ้าแยกไม่ออก มันจะโผล่ไปอยู่ในอันดับผลลัพธ์สุดท้าย ซึ่งผิดความหมายทั้งหมด
    และไม่มีอะไรในตัวเลขฟ้องให้เห็น
    """
    path = _write_reference_csv(tmp_path / "reference_ligands.csv", REFERENCE_SMILES)

    run_id = db.start_run(command="load reference")
    load_reference_ligands(db, path, config=base_config, run_id=run_id)

    sources = {r["source"] for r in db.conn.execute(
        "SELECT DISTINCT source FROM molecules")}
    assert sources == {"reference"}


def test_loading_twice_does_not_duplicate(db, tmp_path, base_config):
    """รันซ้ำต้องไม่เกิดโมเลกุลซ้ำ — ผู้ใช้จะรันซ้ำเมื่อไม่แน่ใจเสมอ"""
    path = _write_reference_csv(tmp_path / "reference_ligands.csv", REFERENCE_SMILES)

    run_id = db.start_run(command="load reference")
    first = load_reference_ligands(db, path, config=base_config, run_id=run_id)
    second = load_reference_ligands(db, path, config=base_config, run_id=run_id)

    assert first.loaded == 4
    assert second.loaded == 0
    assert second.already_present == 4
    n = db.conn.execute("SELECT COUNT(*) AS n FROM molecules").fetchone()["n"]
    assert n == 4


def test_a_compound_already_in_the_library_keeps_its_original_source(
        db, tmp_path, base_config):
    """
    สารที่บังเอิญอยู่ทั้งในไลบรารีและในชุดอ้างอิง ต้องไม่ถูกเปลี่ยนป้าย

    ซอราเฟนิบเองอยู่ทั้งสองที่ ถ้าโหลดชุดอ้างอิงแล้วไปเขียนทับ source
    ของสารที่ไลบรารีมีอยู่แล้ว โมเลกุลนั้นจะหลุดออกจากผลการจัดอันดับ
    ทั้งที่เป็นตัวที่เราสนใจที่สุด
    """
    from src.standardize import standardize_smiles

    std = standardize_smiles("CCOc1ccccc1", base_config)
    db.add_molecule(smiles=std.smiles, inchikey=std.inchikey, source="crem")

    path = _write_reference_csv(tmp_path / "reference_ligands.csv", REFERENCE_SMILES)
    run_id = db.start_run(command="load reference")
    load_reference_ligands(db, path, config=base_config, run_id=run_id)

    row = db.conn.execute(
        "SELECT source FROM molecules WHERE inchikey = ?", (std.inchikey,)).fetchone()
    assert row["source"] == "crem", "ห้ามเขียนทับป้ายของสารที่ไลบรารีมีอยู่แล้ว"


# ===========================================================================
# 2. ปฏิเสธอย่างชัดเจนเมื่อข้อมูลไม่พร้อม
# ===========================================================================

def test_missing_file_is_refused(db, tmp_path, base_config):
    """ยังไม่ได้รัน reference-set ต้องบอกให้ชัดว่าต้องรันอะไรก่อน"""
    run_id = db.start_run(command="load reference")
    with pytest.raises(SetupError, match="reference-set"):
        load_reference_ligands(db, tmp_path / "ไม่มีไฟล์.csv",
                               config=base_config, run_id=run_id)


def test_unreadable_smiles_are_reported_not_dropped(db, tmp_path, base_config):
    """
    SMILES ที่ปรับมาตรฐานไม่ได้ต้องถูกนับและรายงาน

    ถ้าหายไปเงียบ ๆ สเกลเปอร์เซ็นไทล์จะสร้างจากสารน้อยกว่าที่ระบุในรายงาน
    ซึ่งทำให้ตัวเลขทุกตัวที่อ้างอิงสเกลนี้คลาดเคลื่อนโดยไม่มีใครรู้
    """
    rows = list(REFERENCE_SMILES) + [("REF99999", "ไม่ใช่ SMILES")]
    path = _write_reference_csv(tmp_path / "reference_ligands.csv", rows)

    run_id = db.start_run(command="load reference")
    report = load_reference_ligands(db, path, config=base_config, run_id=run_id)

    assert report.loaded == 4
    assert report.unreadable == ["REF99999"]


# ===========================================================================
# 3. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_load_reference_step():
    from src.cli import STEPS
    assert "load-reference" in {name for name, _module, _desc in STEPS}
