# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/add_parent.py — เติมซอราเฟนิบเข้าไลบรารี

ทำไมต้องมีคำสั่งนี้
---------------------------------------------------------------------------
ไลบรารีที่สร้างด้วย CReM มีแต่ "อนุพันธ์" ที่ดัดแปลงมาจากซอราเฟนิบ
แต่ไม่มีตัวซอราเฟนิบเองอยู่ด้วย ซึ่งเป็นช่องว่างที่มองข้ามได้ง่ายมาก
เพราะทุกอย่างดูครบถ้วนจนกระทั่งถึงขั้นจัดอันดับ

เกณฑ์ทั้งหมดของโครงงานวัดเทียบกับซอราเฟนิบ
    percentile_CRAF   >= ของซอราเฟนิบ
    percentile_VEGFR2 <  ของซอราเฟนิบ

ถ้าไม่มีคะแนน docking ของซอราเฟนิบเอง ก็ไม่มีจุดอ้างอิง และตัดสินไม่ได้เลย
ว่าอนุพันธ์ตัวไหน "ดีกว่า" — ทั้งที่ dock ไปแล้วเป็นหมื่นงาน

🔴 ต้องไม่ติดป้าย source='reference'
---------------------------------------------------------------------------
คำว่า reference ในโครงงานนี้มีสองความหมายที่ต่างกันสิ้นเชิง
  source='reference'        สารจาก ChEMBL ที่ใช้ "นิยามสเกล" เปอร์เซ็นไทล์
  ซอราเฟนิบ                  "ผู้ถูกเทียบ" ที่ต้องอยู่ในกลุ่มผู้สมัคร

ถ้าติดป้ายผิด ซอราเฟนิบจะถูกตัดออกจากกลุ่มผู้สมัคร แล้วหาจุดอ้างอิงไม่เจอ
ซึ่งเป็นอาการเดียวกับตอนที่ยังไม่ได้เติมมันเข้าไปเลย
"""

from __future__ import annotations

import copy

import pytest

from src.add_parent import add_parent_ligand
from src.db import Database


@pytest.fixture
def db(tmp_path, base_config):
    cfg = copy.deepcopy(base_config)
    database = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    database.init_schema()
    yield database, cfg
    database.close()


def _inchikey(config):
    from src.standardize import standardize_smiles
    return standardize_smiles(config["chemistry"]["reference_ligand"]["smiles"],
                              config).inchikey


# ===========================================================================
# 1. หน้าที่หลัก
# ===========================================================================

def test_sorafenib_enters_the_library(db):
    """ซอราเฟนิบต้องเข้าฐานข้อมูลด้วย InChIKey ที่ผ่านการปรับมาตรฐานชุดเดียวกัน"""
    database, cfg = db
    run_id = database.start_run(command="add parent")

    report = add_parent_ligand(database, cfg, run_id)

    assert report.added is True
    row = database.conn.execute(
        "SELECT source FROM molecules WHERE inchikey = ?", (_inchikey(cfg),)).fetchone()
    assert row is not None, "ต้องหาซอราเฟนิบเจอในตาราง molecules"


def test_it_is_not_labelled_as_a_percentile_reference(db):
    """
    ต้องไม่ติดป้าย source='reference'

    ป้ายนั้นสงวนไว้สำหรับสาร ChEMBL ที่ใช้นิยามสเกลเปอร์เซ็นไทล์
    ถ้าซอราเฟนิบติดป้ายเดียวกัน มันจะถูกตัดออกจากกลุ่มผู้สมัคร
    แล้วขั้นจัดอันดับจะหาจุดอ้างอิงไม่เจอ เหมือนไม่ได้เติมมันเข้าไปเลย
    """
    database, cfg = db
    run_id = database.start_run(command="add parent")
    add_parent_ligand(database, cfg, run_id)

    row = database.conn.execute(
        "SELECT source FROM molecules WHERE inchikey = ?", (_inchikey(cfg),)).fetchone()
    assert row["source"] != "reference"
    assert row["source"] == "reference_ligand"


def test_jobs_are_created_only_for_the_two_ranking_targets(db):
    """
    สร้างคิวงานเฉพาะ C-RAF กับ VEGFR2 ซึ่งเป็นสองเป้าหมายที่ใช้จัดอันดับ

    BRAF อยู่ใน config ด้วย แต่การจัดอันดับไม่ได้ใช้ การสร้างงานให้มัน
    คือการใช้เวลาเครื่องกับผลที่ไม่มีใครเอาไปใช้
    """
    database, cfg = db
    run_id = database.start_run(command="add parent")
    add_parent_ligand(database, cfg, run_id)

    rows = database.conn.execute(
        """SELECT r.target AS target FROM jobs j
             JOIN receptors r ON r.id = j.receptor_id""").fetchall()
    assert {r["target"] for r in rows} == {"CRAF", "VEGFR2"}
    assert len(rows) == 2


def test_running_twice_does_not_duplicate(db):
    """รันซ้ำต้องไม่เกิดโมเลกุลหรืองานซ้ำ — ผู้ใช้จะรันซ้ำเมื่อไม่แน่ใจเสมอ"""
    database, cfg = db
    run_id = database.start_run(command="add parent")

    first = add_parent_ligand(database, cfg, run_id)
    second = add_parent_ligand(database, cfg, run_id)

    assert first.added is True
    assert second.added is False
    assert second.already_present is True

    n_mol = database.conn.execute(
        "SELECT COUNT(*) AS n FROM molecules").fetchone()["n"]
    n_job = database.conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"]
    assert n_mol == 1 and n_job == 2


# ===========================================================================
# 2. ต่อกับขั้นจัดอันดับได้จริง
# ===========================================================================

def test_ranking_can_find_it_after_docking(tmp_path, base_config):
    """
    หลังเติมและมีคะแนนแล้ว ขั้นจัดอันดับต้องหาจุดอ้างอิงเจอ

    นี่คือเหตุผลทั้งหมดที่คำสั่งนี้มีอยู่ ถ้าข้อนี้ไม่ผ่านก็ไม่ต้องมีคำสั่งนี้
    """
    import copy as _copy

    from src.add_parent import add_parent_ligand as add
    from src.rank_results import build_ranking
    from src.standardize import standardize_smiles

    cfg = _copy.deepcopy(base_config)
    database = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    database.init_schema()

    run_id = database.start_run(command="setup")

    # สารอ้างอิงสำหรับนิยามสเกล (ต้องมี ไม่งั้นแปลงเปอร์เซ็นไทล์ไม่ได้)
    receptors = {}
    for name, target in (("craf_model", "CRAF"), ("vegfr2_4asd", "VEGFR2")):
        r = cfg["receptors"][name]
        receptors[name] = database.add_receptor(
            name=name, target=target, file_hash=name + "0" * 60,
            box_center=r["center"], box_size=r["size"], file_path=r["pdbqt"])

    for i, smi in enumerate(["CCOc1ccccc1", "c1ccc2ccccc2c1", "CC(=O)Nc1ccccc1"]):
        std = standardize_smiles(smi, cfg)
        mid = database.add_molecule(smiles=std.smiles, inchikey=std.inchikey,
                                    source="reference")
        sid = database.add_structure(molecule_id=mid, protonation_state="s0",
                                     smiles=std.smiles, inchikey=std.inchikey)
        for rec in receptors.values():
            jid, _ = database.enqueue_job(structure_id=sid, receptor_id=rec,
                                          exhaustiveness=8, seed=42,
                                          vina_version="1.2.7")
            database.complete_job(job_id=jid, run_id=run_id, affinity=-8.0,
                                  wall_seconds=1.0, cpu_seconds=1.0,
                                  vina_version="1.2.7")

    # เติมซอราเฟนิบแล้วให้คะแนนงานของมัน
    add(database, cfg, run_id)
    for jid, in database.conn.execute(
            "SELECT id FROM jobs WHERE status = 'pending'").fetchall():
        database.complete_job(job_id=jid, run_id=run_id, affinity=-9.0,
                              wall_seconds=1.0, cpu_seconds=1.0,
                              vina_version="1.2.7")

    _rows, report = build_ranking(database, cfg)
    assert report.sorafenib_found is True
    database.close()


# ===========================================================================
# 3. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_add_parent_step():
    from src.cli import STEPS
    assert "add-parent" in {name for name, _module, _desc in STEPS}
