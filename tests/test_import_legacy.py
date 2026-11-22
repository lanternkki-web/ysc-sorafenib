# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/import_legacy.py — นำผล docking จากสคริปต์รุ่นเก่าเข้าฐานข้อมูล

ทำไมต้องมีโมดูลนี้
---------------------------------------------------------------------------
งาน docking ส่วนใหญ่ของโครงงานถูกทำไปแล้วด้วย legacy/dock_runner.py
ซึ่งเขียนผลเป็น results.csv ส่วน pipeline ปัจจุบันเก็บทุกอย่างในฐานข้อมูล
และขั้นตอนวิเคราะห์ทั้งหมด (surrogate, cascade, ฯลฯ) อ่านจากฐานข้อมูล

ถ้าไม่มีสะพานเชื่อม ผล docking หลายพันงานที่ใช้เวลาหลายสิบชั่วโมงกว่าจะได้มา
จะเอามาใช้กับเครื่องมือวิเคราะห์ที่เขียนไว้ไม่ได้เลย

🔴 สิ่งที่ห้ามทำคือเติมข้อมูลที่ไม่มีให้ดูเหมือนมี
---------------------------------------------------------------------------
สคริปต์รุ่นเก่าไม่ได้บันทึก CPU time และไม่ได้แจกแจง protonation state
การนำเข้าต้องบอกตามตรงว่าอะไรเป็นค่าที่วัดจริง อะไรเป็นค่าที่อนุมาน
ไม่ใช่กรอกตัวเลขให้ช่องว่างเต็มแล้วปล่อยให้คนอ่านเข้าใจผิดว่าวัดมาทั้งหมด
"""

from __future__ import annotations

import copy
import csv
import io
from pathlib import Path

import pytest

from src.db import Database
from src.errors import SetupError
from src.import_legacy import (
    import_legacy_results,
    read_manifest,
)

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
SIMPLE = ["CCO", "CCCO", "c1ccccc1O", "CC(=O)O"]


def _write_manifest(path: Path, pairs: list[tuple[str, str]]) -> None:
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "status", "pdbqt", "detail", "smiles"])
        for lig_id, smi in pairs:
            w.writerow([lig_id, "ok", "ligands/pdbqt/{}.pdbqt".format(lig_id), "", smi])


def _write_results(directory: Path, rows: list[dict]) -> Path:
    """เขียน results.csv ด้วยคอลัมน์ชุดเดียวกับ legacy/dock_runner.py"""
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["job_id", "ligand_id", "receptor", "seed", "affinity",
              "rmsd_lb", "rmsd_ub", "n_modes", "wall_s", "exhaustiveness",
              "center", "size", "vina_exe", "timestamp_utc"]
    path = directory / "results.csv"
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return path


def _row(lig_id: str, receptor: str = "craf_model", affinity: float = -9.0,
         seed: int = 42, wall_s: float = 80.0) -> dict:
    return {
        "job_id": "{}__{}__s{}".format(lig_id, receptor, seed),
        "ligand_id": lig_id, "receptor": receptor, "seed": seed,
        "affinity": affinity, "rmsd_lb": 0.0, "rmsd_ub": 0.0, "n_modes": 9,
        "wall_s": wall_s, "exhaustiveness": 8,
        "center": "43.105,-37.4,5.92", "size": "30,28,29",
        "vina_exe": "vina.exe", "timestamp_utc": "2026-11-13T10:00:00Z",
    }


@pytest.fixture
def legacy_project(tmp_path):
    """โครงสร้างไฟล์แบบเดียวกับที่ dock_runner.py ทิ้งไว้"""
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("SOR{:05d}".format(i + 1), smi)
                               for i, smi in enumerate(SIMPLE)])
    results_dir = tmp_path / "results" / "craf"
    _write_results(results_dir, [
        _row("SOR00001", affinity=-9.1),
        _row("SOR00002", affinity=-8.4),
        _row("SOR00003", affinity=-10.2),
    ])
    return {"manifest": manifest, "sources": [tmp_path / "results" / "craf"]}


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

def test_scores_land_in_the_database(db, legacy_project, base_config):
    """
    คะแนนจาก results.csv ต้องเข้าไปอยู่ในตาราง scores พร้อมโมเลกุลและงานที่ผูกกัน

    ถ้าข้อนี้พัง ผล docking หลายพันงานที่ทำไปแล้วจะใช้กับ surrogate
    และ cascade ไม่ได้เลย เท่ากับเสียเวลาเครื่องหลายสิบชั่วโมงไปเปล่า ๆ
    """
    run_id = db.start_run(command="import")
    report = import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id)

    assert report.imported == 3

    rows = db.conn.execute(
        "SELECT sc.affinity FROM scores sc ORDER BY sc.affinity").fetchall()
    assert [r["affinity"] for r in rows] == pytest.approx([-10.2, -9.1, -8.4])


def test_import_is_idempotent(db, legacy_project, base_config):
    """
    นำเข้าซ้ำต้องไม่เกิดคะแนนซ้ำ — ผู้ใช้จะรันซ้ำเมื่อไม่แน่ใจเสมอ

    ถ้าเกิดแถวซ้ำ โมเลกุลเดียวจะมีสองคะแนน แล้วการจัดอันดับจะเพี้ยน
    โดยที่ตัวเลขแต่ละตัวยังดูถูกต้องทุกประการ
    """
    run_id = db.start_run(command="import")
    first = import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id)
    second = import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id)

    assert first.imported == 3
    assert second.imported == 0
    assert second.already_present == 3
    assert db.conn.execute("SELECT COUNT(*) AS n FROM scores").fetchone()["n"] == 3


# ===========================================================================
# 2. ความซื่อตรงของข้อมูล
# ===========================================================================

def test_unknown_ligand_is_reported_not_dropped(db, tmp_path, base_config):
    """
    แถวที่หาโมเลกุลไม่เจอใน manifest ต้องถูกนับและรายงาน ไม่ใช่ข้ามเงียบ ๆ

    ถ้าข้ามเงียบ ๆ จำนวนโมเลกุลในฐานข้อมูลจะน้อยกว่าที่ dock ไปจริง
    แล้วไม่มีใครรู้ว่าหายไปไหน ซึ่งเป็นคำถามแรกที่กรรมการจะถาม
    """
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("SOR00001", "CCO")])
    src = tmp_path / "results" / "craf"
    _write_results(src, [_row("SOR00001"), _row("SOR09999")])

    run_id = db.start_run(command="import")
    report = import_legacy_results(
        db, sources=[src], manifest_path=manifest, config=base_config, run_id=run_id)

    assert report.imported == 1
    assert report.unknown_ligand == ["SOR09999"]


def test_duplicate_molecules_are_counted_separately(db, tmp_path, base_config):
    """
    ligand_id คนละตัวแต่เป็นโมเลกุลเดียวกัน ต้องรายงานแยกจาก "นำเข้าซ้ำ"

    สองกรณีนี้ต่างกันโดยสิ้นเชิง
      นำเข้าซ้ำ        -> รันคำสั่งเดิมอีกรอบ ไม่มีอะไรต้องทำ
      โมเลกุลซ้ำ       -> ไลบรารีมีสารเดียวกันหลายรหัส เป็นข้อค้นพบเกี่ยวกับข้อมูล
                          ที่ต้องอธิบายในรายงาน เพราะจำนวนโมเลกุลที่ dock จริง
                          น้อยกว่าจำนวนงานที่รัน

    ถ้ายุบรวมสองกรณีเป็นตัวเลขเดียว ผู้ใช้จะเห็นแค่ "ตัวเลขหายไป"
    แล้วอธิบายไม่ได้ว่าหายไปไหน ซึ่งเป็นคำถามแรกที่กรรมการถาม
    """
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("SOR00001", "CCO"),
                               ("SOR00002", "CCO"),      # โมเลกุลเดียวกัน คนละรหัส
                               ("SOR00003", "CCCO")])
    src = tmp_path / "results" / "craf"
    _write_results(src, [_row("SOR00001"), _row("SOR00002"), _row("SOR00003")])

    run_id = db.start_run(command="import")
    report = import_legacy_results(
        db, sources=[src], manifest_path=manifest, config=base_config, run_id=run_id)

    assert report.imported == 2
    assert report.duplicate_molecule == 1
    assert report.already_present == 0, "ยังไม่เคยนำเข้ามาก่อน ไม่ใช่การนำเข้าซ้ำ"


def test_unknown_receptor_is_refused(db, tmp_path, base_config):
    """
    ชื่อ receptor ที่ไม่มีใน config ต้องหยุดทันที ไม่ใช่เดาว่าหมายถึงตัวไหน

    คะแนน docking ผูกกับ receptor ที่ใช้คำนวณ ถ้าเดาผิดคือเอาคะแนนไปแปะ
    กับโปรตีนผิดตัว ซึ่งทำให้ข้อสรุปทั้งหมดผิดโดยไม่มีอะไรฟ้อง
    """
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("SOR00001", "CCO")])
    src = tmp_path / "results" / "x"
    _write_results(src, [_row("SOR00001", receptor="ไม่มีตัวนี้")])

    run_id = db.start_run(command="import")
    with pytest.raises(SetupError, match="ไม่มีตัวนี้"):
        import_legacy_results(db, sources=[src], manifest_path=manifest,
                              config=base_config, run_id=run_id)


def test_cpu_seconds_is_derived_from_wall_and_marked(db, legacy_project, base_config):
    """
    legacy ไม่ได้บันทึก CPU time ค่าที่เก็บต้องเป็นค่าที่อนุมานอย่างเปิดเผย

    scores.cpu_seconds เป็น NOT NULL จึงต้องใส่ค่าอะไรสักอย่าง
    เราเลือกใส่ wall_s x cpu_per_job ซึ่งถูกต้องเมื่อ cpu_per_job = 1
    และบันทึกไว้ในรายงานว่าเป็นค่าอนุมาน ไม่ใช่ค่าที่วัดมา

    ทางเลือกที่แย่กว่าคือใส่ 0 เงียบ ๆ ซึ่งจะทำให้สรุปงบ CPU ของทั้งโครงงาน
    ต่ำกว่าความจริงหลายสิบชั่วโมง
    """
    run_id = db.start_run(command="import")
    report = import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id, cpu_per_job=1)

    row = db.conn.execute(
        "SELECT wall_seconds, cpu_seconds FROM scores LIMIT 1").fetchone()
    assert row["wall_seconds"] == pytest.approx(80.0)
    assert row["cpu_seconds"] == pytest.approx(80.0)
    assert report.cpu_seconds_is_estimated is True


def test_structures_are_marked_as_coming_from_legacy(db, legacy_project, base_config):
    """
    legacy ไม่ได้แจกแจง protonation state — ต้องบันทึกไว้ว่าเป็นสภาพที่ได้มา

    pipeline ปัจจุบันออกแบบให้ dock หลาย protonation state ต่อหนึ่งโมเลกุล
    ถ้านำเข้าแล้วติดป้ายเหมือนกับที่ pipeline สร้างเอง จะแยกไม่ออกว่า
    แถวไหนผ่านการแจกแจงมาแล้วและแถวไหนไม่เคย
    """
    run_id = db.start_run(command="import")
    import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id)

    states = {r["protonation_state"] for r in db.conn.execute(
        "SELECT DISTINCT protonation_state FROM structures")}
    assert states == {"legacy_as_supplied"}


def test_every_imported_score_traces_back_to_the_import_run(db, legacy_project, base_config):
    """คะแนนทุกแถวต้องสาวกลับไปหา run ที่นำเข้ามันได้ (หลักการออกแบบข้อ 2)"""
    run_id = db.start_run(command="import legacy results")
    import_legacy_results(
        db, sources=legacy_project["sources"], manifest_path=legacy_project["manifest"],
        config=base_config, run_id=run_id)

    rows = db.conn.execute("SELECT DISTINCT run_id FROM scores").fetchall()
    assert [r["run_id"] for r in rows] == [run_id]


# ===========================================================================
# 3. การอ่าน manifest
# ===========================================================================

def test_manifest_maps_ligand_id_to_smiles(tmp_path):
    path = tmp_path / "manifest.csv"
    _write_manifest(path, [("SOR00001", "CCO"), ("SOR00002", "CCCO")])
    assert read_manifest(path) == {"SOR00001": "CCO", "SOR00002": "CCCO"}


def test_missing_manifest_is_refused(tmp_path):
    """ไม่มี manifest = ไม่รู้ว่า ligand_id ไหนคือโมเลกุลอะไร ต้องบอกให้ชัด"""
    with pytest.raises(SetupError, match="manifest"):
        read_manifest(tmp_path / "ไม่มีไฟล์.csv")


# ===========================================================================
# 4. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_import_legacy_step():
    from src.cli import STEPS
    assert "import-legacy" in {name for name, _module, _desc in STEPS}
