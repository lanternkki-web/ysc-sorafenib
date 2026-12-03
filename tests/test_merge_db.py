# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/merge_db.py — รวมฐานข้อมูลผล docking จากสองเครื่อง

ทำไมต้องมีโมดูลนี้แยกจาก merge_results.py
---------------------------------------------------------------------------
merge_results.py รวมไฟล์ results.csv ซึ่งเป็นผลผลิตของ legacy/dock_runner.py
แต่ pipeline ปัจจุบัน (src/worker.py) เขียนผลลง SQLite ไม่ได้เขียน CSV เลย
ผลจาก `python -m src.cli dock --shard 0 --of 2` จึงรวมด้วยเครื่องมือเดิมไม่ได้

เทสต์ในไฟล์นี้คือ "นิยามว่าการรวมผลสองเครื่องถูกต้อง" ไม่ใช่ของประดับ
ถ้าข้อใดพัง ผลจากสองเครื่องจะเชื่อถือไม่ได้โดยไม่มีใครรู้ตัว
"""

from __future__ import annotations

import copy
import shutil
import sqlite3
from pathlib import Path

import pytest

from conftest import seed_jobs, seed_receptor
from src.db import Database
from src.merge_db import merge_databases


# ===========================================================================
# เครื่องมือช่วยสร้างสถานการณ์ "สองเครื่องที่แบ่งงานกัน"
# ===========================================================================

def _make_queue(tmp_path: Path, base_config: dict, n_jobs: int = 6) -> Path:
    """
    สร้างฐานข้อมูลที่มีคิวงานแล้วหนึ่งไฟล์ คืน path

    นี่คือขั้นตอนจริงที่ผู้ใช้ทำ: สร้างคิวครั้งเดียวบนเครื่องเดียว
    """
    path = tmp_path / "queue.sqlite"
    cfg = copy.deepcopy(base_config)
    db = Database(path, config=cfg, worker_id="QUEUE")
    db.init_schema()
    seed_jobs(db, n_jobs)
    db.close()
    return path


def _copy_as(src: Path, dest_name: str) -> Path:
    """
    คัดลอกคิวไปเป็นฐานข้อมูลของอีกเครื่อง

    ต้องคัดลอกไฟล์ ไม่ใช่สร้างคิวใหม่ เพราะ db.claim_job แบ่งงานด้วย
    jobs.id % of ถ้าเลข id ของสองเครื่องเหลื่อมกัน งานบางชิ้นจะไม่มีใครทำ
    """
    dest = src.parent / dest_name
    shutil.copy(src, dest)
    return dest


def _score_shard(path: Path, base_config: dict, shard: int, of: int,
                 worker_id: str, affinity: float = -9.0) -> list[str]:
    """
    จำลองว่าเครื่องนี้ dock เฉพาะงานของ shard ตัวเอง คืนรายการ cache_key ที่ทำ

    ใช้ claim_job ตัวจริงเพื่อให้การแบ่งงานเป็นไปตามโค้ดจริง ไม่ใช่ที่เราเดาเอง
    """
    cfg = copy.deepcopy(base_config)
    db = Database(path, config=cfg, worker_id=worker_id)
    run_id = db.start_run(command="test shard={}".format(shard))
    done: list[str] = []
    while True:
        job = db.claim_job(shard=shard, of=of)
        if job is None:
            break
        db.complete_job(
            job_id=int(job["id"]), run_id=run_id, affinity=affinity,
            wall_seconds=1.0, cpu_seconds=1.0, vina_version="1.2.7",
        )
        done.append(job["cache_key"])
    db.finish_run(run_id)
    db.close()
    return done


def _scores_by_cache_key(path: Path) -> dict[str, float]:
    """อ่านคะแนนออกมาเป็น cache_key -> affinity เพื่อตรวจผลลัพธ์"""
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT j.cache_key AS k, s.affinity AS a "
            "FROM scores s JOIN jobs j ON j.id = s.job_id"
        ).fetchall()
    finally:
        con.close()
    return {r["k"]: r["a"] for r in rows}


# ===========================================================================
# 1. หน้าที่หลัก — รวมผลสองเครื่องให้ครบ
# ===========================================================================

def test_merge_combines_scores_from_both_machines(tmp_path, base_config):
    """
    เครื่อง A ทำ shard 0 เครื่อง B ทำ shard 1 รวมแล้วต้องได้คะแนนครบทุกงาน

    ถ้าข้อนี้พัง = แบ่งงานกันทำแล้วรวมไม่ได้ ซึ่งทำให้การแบ่งสองเครื่องไร้ความหมาย
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=6)
    db_a = _copy_as(queue, "machine_a.sqlite")
    db_b = _copy_as(queue, "machine_b.sqlite")

    done_a = _score_shard(db_a, base_config, shard=0, of=2, worker_id="A", affinity=-9.5)
    done_b = _score_shard(db_b, base_config, shard=1, of=2, worker_id="B", affinity=-8.5)
    assert done_a and done_b, "การแบ่ง shard ต้องให้งานกับทั้งสองเครื่อง"

    out = tmp_path / "merged.sqlite"
    report = merge_databases([db_a, db_b], out=out)

    merged = _scores_by_cache_key(out)
    assert len(merged) == 6, "ต้องได้คะแนนครบทุกงานหลังรวม"
    for key in done_a:
        assert merged[key] == pytest.approx(-9.5)
    for key in done_b:
        assert merged[key] == pytest.approx(-8.5)

    assert report.is_consistent
    assert report.scored_jobs == 6
    assert report.missing_jobs == 0


def test_merged_jobs_are_marked_done(tmp_path, base_config):
    """
    งานที่รับคะแนนมาจากอีกเครื่อง ต้องถูกทำเครื่องหมายว่าเสร็จด้วย

    ถ้าไม่ทำ `cli status` บนไฟล์ที่รวมแล้วจะรายงานว่ายังเหลืองานค้างครึ่งหนึ่ง
    แล้วผู้ใช้จะสั่ง dock ซ้ำทั้งที่ทำเสร็จแล้ว
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")
    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")
    _score_shard(db_b, base_config, shard=1, of=2, worker_id="B")

    out = tmp_path / "merged.sqlite"
    merge_databases([db_a, db_b], out=out)

    con = sqlite3.connect(str(out))
    try:
        pending = con.execute(
            "SELECT COUNT(*) FROM jobs WHERE status != 'done'").fetchone()[0]
    finally:
        con.close()
    assert pending == 0


# ===========================================================================
# 2. ความปลอดภัยของข้อมูล — สิ่งที่สำคัญกว่าการรวมสำเร็จ
# ===========================================================================

def test_conflicting_affinity_is_reported_and_blocks_write(tmp_path, base_config):
    """
    งานเดียวกันได้คะแนนต่างกันจากสองเครื่อง = ผลเทียบกันไม่ได้ ต้องไม่เขียนไฟล์

    Vina ที่ seed เดียวกันต้องให้คะแนนเท่ากันเสมอ ถ้าต่างแปลว่ามีอะไรผิด
    (คนละเวอร์ชัน / config ต่างกัน / receptor คนละไฟล์)
    การเลือกค่าใดค่าหนึ่งมาเงียบ ๆ คือการซ่อนหลักฐานว่าการทดลองทำซ้ำไม่ได้
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")

    # ทั้งสองเครื่องทำงานชุดเดียวกันทั้งหมด (ไม่ได้แบ่ง shard) แต่ได้คะแนนคนละค่า
    _score_shard(db_a, base_config, shard=0, of=1, worker_id="A", affinity=-9.0)
    _score_shard(db_b, base_config, shard=0, of=1, worker_id="B", affinity=-7.0)

    out = tmp_path / "merged.sqlite"
    report = merge_databases([db_a, db_b], out=out)

    assert not report.is_consistent
    assert len(report.conflicts) == 4
    assert not out.exists(), "พบค่าขัดกันแล้วต้องไม่เขียนไฟล์ผลลัพธ์"


def test_merge_does_not_modify_source_databases(tmp_path, base_config):
    """
    ไฟล์ต้นทางต้องไม่ถูกแก้ ถ้ารวมพลาดต้องยังมีของเดิมให้ตั้งต้นใหม่ได้

    ข้อมูล docking ใช้เวลาหลายชั่วโมงกว่าจะได้มา การเผลอเขียนทับคือหายนะ
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")
    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")
    _score_shard(db_b, base_config, shard=1, of=2, worker_id="B")

    before = (db_a.read_bytes(), db_b.read_bytes())
    merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")
    after = (db_a.read_bytes(), db_b.read_bytes())

    assert before == after, "merge ต้องเปิดไฟล์ต้นทางแบบอ่านอย่างเดียว"


def test_queue_mismatch_is_detected(tmp_path, base_config):
    """
    ถ้าสองเครื่องสร้างคิวแยกกันจน job id ไม่ตรง ต้องตรวจจับและไม่รวมให้

    นี่คือกับดักที่อันตรายที่สุดของการแบ่ง shard: claim_job ใช้ jobs.id % of
    ถ้า id เหลื่อมกัน งานบางชิ้นจะไม่มีเครื่องไหนทำเลย และไม่มีสัญญาณเตือนใด ๆ
    """
    cfg = copy.deepcopy(base_config)

    db_a = tmp_path / "a.sqlite"
    a = Database(db_a, config=cfg, worker_id="A")
    a.init_schema()
    seed_jobs(a, 4)
    a.close()

    # เครื่อง B สร้างคิวเองโดยมีโมเลกุลเกินมาหนึ่งตัว -> เลข id เลื่อนทั้งแถว
    db_b = tmp_path / "b.sqlite"
    b = Database(db_b, config=cfg, worker_id="B")
    b.init_schema()
    seed_jobs(b, 5)
    b.close()

    report = merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")

    assert report.queue_mismatch, "ต้องรายงานว่าคิวงานของสองเครื่องไม่ตรงกัน"
    assert not report.is_consistent


def test_jobs_nobody_finished_are_reported(tmp_path, base_config):
    """
    งานที่ไม่มีเครื่องไหนทำเสร็จต้องถูกนับและรายงาน ไม่ใช่หายไปเงียบ ๆ

    ถ้าเครื่องหนึ่งดับกลางคืนแล้วเราไม่รู้ จะเอาผลที่ขาดไปครึ่งหนึ่งไปจัดอันดับ
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=6)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")

    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")
    # เครื่อง B ไม่ได้ทำอะไรเลย

    report = merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")

    assert report.missing_jobs == 3
    assert report.scored_jobs == 3


def test_different_config_is_detected(tmp_path, base_config):
    """
    ถ้าเครื่องหนึ่งแก้ config.yaml หลังคัดลอกคิวไปแล้ว ต้องตรวจจับให้ได้

    นี่คือกรณีที่ไม่มีอะไรอื่นจับได้เลย: cache_key ถูกคำนวณตอน enqueue
    มันจึงยังเหมือนเดิมทั้งสองเครื่อง คิวงานก็ตรงกันเป๊ะ แต่คะแนนที่ได้
    มาจากพารามิเตอร์คนละชุด ร่องรอยเดียวที่เหลืออยู่คือ config_hash ในตาราง runs

    `doctor` เทียบ config hash ได้ก็จริง แต่ต้องอาศัยคนจำไปเทียบเอง
    ส่วนการตรวจตรงนี้เกิดขึ้นเองทุกครั้งที่รวมผล จึงลืมไม่ได้
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")

    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")

    changed = copy.deepcopy(base_config)
    changed["docking"]["exhaustiveness"] = int(changed["docking"]["exhaustiveness"]) + 8
    _score_shard(db_b, changed, shard=1, of=2, worker_id="B")

    out = tmp_path / "merged.sqlite"
    report = merge_databases([db_a, db_b], out=out)

    assert report.config_mismatch, "ต้องรายงานว่าสองเครื่องใช้ config คนละชุด"
    assert not report.is_consistent
    assert not out.exists(), "config ไม่ตรงกันแล้วต้องไม่เขียนไฟล์ผลลัพธ์"


def test_same_config_passes_the_check(tmp_path, base_config):
    """
    คู่กับเทสต์บน — ถ้า config ตรงกันต้องไม่ขึ้นคำเตือน

    คำเตือนที่ขึ้นพร่ำเพรื่อทำให้คนเลิกอ่านคำเตือน ซึ่งอันตรายกว่าไม่เตือนเลย
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")
    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")
    _score_shard(db_b, base_config, shard=1, of=2, worker_id="B")

    report = merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")

    assert report.config_mismatch == []
    assert report.is_consistent


def test_merge_is_idempotent(tmp_path, base_config):
    """รวมซ้ำสองครั้งต้องได้ผลเหมือนเดิม — ผู้ใช้จะรันซ้ำเมื่อไม่แน่ใจเสมอ"""
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")
    _score_shard(db_a, base_config, shard=0, of=2, worker_id="A")
    _score_shard(db_b, base_config, shard=1, of=2, worker_id="B")

    out = tmp_path / "merged.sqlite"
    merge_databases([db_a, db_b], out=out)
    first = _scores_by_cache_key(out)

    merge_databases([db_a, db_b], out=out)
    second = _scores_by_cache_key(out)

    assert first == second


# ===========================================================================
# 3. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_merge_db_step():
    """CLI รวมต้องรู้จักขั้นตอนนี้ ไม่งั้นผู้ใช้หาไม่เจอว่ามีเครื่องมือนี้อยู่"""
    from src.cli import STEPS
    names = {name for name, _module, _desc in STEPS}
    assert "merge-db" in names


# ===========================================================================
# แยก "ข้อมูลร่วมที่คัดลอกมาก่อนเริ่ม" ออกจาก "การทำงานซ้ำจริง"
# ===========================================================================

def test_shared_baseline_is_not_reported_as_wasted_work(tmp_path, base_config):
    """
    คะแนนที่ทั้งสองเครื่องมีเหมือนกันเพราะคัดลอกฐานข้อมูลมาก่อนเริ่ม
    ต้องไม่ถูกรายงานว่าเป็น "งานที่ทำซ้ำกัน เสียเวลาเครื่องฟรี"

    ทำไมเรื่องนี้สำคัญ
    ------------------------------------------------------------------
    วิธีใช้งานสองเครื่องคือคัดลอกฐานข้อมูลที่มีคะแนนเดิมอยู่แล้วไปอีกเครื่อง
    คะแนนชุดเดิมจึงปรากฏในทั้งสองไฟล์โดยธรรมชาติ ไม่มีใคร dock ซ้ำเลย

    ถ้ารายงานว่าเป็นการทำงานซ้ำ ผู้ใช้จะเข้าใจว่าเสียเวลาเครื่องไปหลายร้อย
    ชั่วโมงโดยเปล่าประโยชน์ แล้วอาจเขียนตัวเลขผิดลงในรายงานโครงงาน

    แยกด้วย run_uuid: คะแนนที่มาจาก run เดียวกันคือข้อมูลร่วมที่คัดลอกมา
    ส่วนคะแนนที่มาจากคนละ run คือการคำนวณสองครั้งจริง
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=6)
    db_a = _copy_as(queue, "a.sqlite")

    # ให้ a มีคะแนนก่อน แล้วค่อยคัดลอกไปเป็น b — จำลองการแจกฐานข้อมูลให้อีกเครื่อง
    _score_shard(db_a, base_config, shard=0, of=1, worker_id="A", affinity=-9.0)
    db_b = _copy_as(db_a, "b.sqlite")

    report = merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")

    assert report.is_consistent
    assert report.shared_baseline == 6, "คะแนนที่คัดลอกมาต้องนับเป็นข้อมูลร่วม"
    assert sum(report.overlap.values()) == 0, "และต้องไม่นับเป็นการทำงานซ้ำ"


def test_real_duplicated_work_is_still_reported(tmp_path, base_config):
    """
    ถ้าสองเครื่อง dock งานเดียวกันจริง ๆ ต้องยังรายงานว่าเสียเวลาซ้ำ

    คู่กับเทสต์บน — การแยกสองกรณีต้องไม่กลบกรณีที่ควรเตือนจริง
    เพราะงานที่ทับซ้อนเยอะผิดปกติคือสัญญาณว่าการแบ่ง shard มีบั๊ก
    """
    queue = _make_queue(tmp_path, base_config, n_jobs=4)
    db_a = _copy_as(queue, "a.sqlite")
    db_b = _copy_as(queue, "b.sqlite")

    # สองเครื่องต่างคนต่าง dock งานชุดเดียวกัน = คนละ run
    _score_shard(db_a, base_config, shard=0, of=1, worker_id="A", affinity=-9.0)
    _score_shard(db_b, base_config, shard=0, of=1, worker_id="B", affinity=-9.0)

    report = merge_databases([db_a, db_b], out=tmp_path / "merged.sqlite")

    assert report.shared_baseline == 0
    assert sum(report.overlap.values()) == 4, "ทำซ้ำจริงต้องยังถูกรายงาน"


# ===========================================================================
# 🔴 ผลที่ "นำเข้า" มาจากไฟล์เดียวกัน ไม่ใช่การ dock ซ้ำ
#
# เหตุที่เกิดจริง 25 พ.ย. 2026: สองเครื่องต่างคนต่าง import ผล docking
# รุ่นเก่า (results.csv ไฟล์เดียวกัน) เข้าฐานข้อมูลของตัวเอง
# merge-db รายงานว่า "ทำซ้ำกันระหว่างเครื่อง (เสียเวลาเครื่องฟรี) 6,611 งาน"
#
# ซึ่งผิด เพราะคะแนนชุดนั้นมาจากการคำนวณครั้งเดียว ที่ถูกคัดลอกเข้าสองที่
# ไม่มีเครื่องไหนเสียเวลาเลยสักวินาที
#
# ถ้าไม่แก้ ตัวเลข "เสียเวลาไปกี่งาน" ในรายงานจะผิดเป็นพันงาน
# ซึ่งเป็นความผิดพลาดแบบเดียวกับที่ shared_baseline ตั้งใจกันไว้แต่แรก
# run_uuid อย่างเดียวแยกไม่ออก เพราะการนำเข้าสองครั้งคือสอง run คนละ uuid
# ===========================================================================

def _import_scores(path: Path, base_config: dict, worker_id: str,
                   affinity: float = -9.0) -> list[str]:
    """
    จำลองการ import ผลรุ่นเก่าเข้าฐานข้อมูล

    จุดสำคัญคือ command ขึ้นต้นด้วย 'import-legacy' เหมือนของจริง
    และแต่ละเครื่องมี run_uuid ของตัวเอง (เพราะเป็นคนละการนำเข้า)
    """
    cfg = copy.deepcopy(base_config)
    db = Database(path, config=cfg, worker_id=worker_id)
    run_id = db.start_run(
        command="import-legacy sources=C:\\YSC\\results\\craf")
    done: list[str] = []
    while True:
        job = db.claim_job(shard=0, of=1)
        if job is None:
            break
        db.complete_job(
            job_id=int(job["id"]), run_id=run_id, affinity=affinity,
            wall_seconds=1.0, cpu_seconds=1.0, vina_version="1.2.7",
        )
        done.append(job["cache_key"])
    db.finish_run(run_id)
    db.close()
    return done


def test_imported_scores_are_not_counted_as_duplicated_work(tmp_path, base_config):
    """
    🔴 สองเครื่อง import ผลชุดเดียวกัน -> ต้องไม่ถือว่าเสียเวลาเครื่องฟรี

    run_uuid ต่างกัน (คนละการนำเข้า) แต่ runs.command บอกว่าเป็นการนำเข้า
    ไม่ใช่การ dock จึงแยกสองกรณีนี้ออกจากกันได้
    """
    src = _make_queue(tmp_path, base_config, n_jobs=6)
    a = _copy_as(src, "a.sqlite")
    b = _copy_as(src, "b.sqlite")

    keys_a = _import_scores(a, base_config, worker_id="A")
    keys_b = _import_scores(b, base_config, worker_id="B")
    assert set(keys_a) == set(keys_b), "ทั้งสองเครื่องนำเข้าชุดเดียวกัน"

    report = merge_databases([a, b], out=None)
    assert report.shared_baseline == 6
    assert report.overlap == {}, (
        "ผลที่นำเข้ามาจากแหล่งเดียวกันต้องไม่ถูกนับเป็นการ dock ซ้ำ")


def test_real_duplicate_docking_is_still_reported_after_the_fix(
        tmp_path, base_config):
    """
    ต้องไม่แก้จนกลบกรณีจริง — ถ้าสองเครื่อง dock งานเดียวกันจริง
    (command เป็น worker run ไม่ใช่ import) ยังต้องรายงานว่าเสียเวลา
    """
    src = _make_queue(tmp_path, base_config, n_jobs=4)
    a = _copy_as(src, "a2.sqlite")
    b = _copy_as(src, "b2.sqlite")

    _score_shard(a, base_config, shard=0, of=1, worker_id="A")
    _score_shard(b, base_config, shard=0, of=1, worker_id="B")

    report = merge_databases([a, b], out=None)
    assert report.shared_baseline == 0
    assert sum(report.overlap.values()) == 4


def test_mixed_import_and_real_docking(tmp_path, base_config):
    """
    กรณีจริงของโครงงาน: ไลบรารีมาจากการนำเข้า ส่วนสารอ้างอิง dock เอง
    ทั้งสองอย่างต้องถูกนับคนละหมวด
    """
    src = _make_queue(tmp_path, base_config, n_jobs=6)
    a = _copy_as(src, "a3.sqlite")

    # นำเข้าฝั่ง A ทั้งหมด แล้วคัดลอกไปเป็นเครื่อง B
    _import_scores(a, base_config, worker_id="A")
    b = _copy_as(a, "b3.sqlite")

    report = merge_databases([a, b], out=None)
    assert report.overlap == {}
    assert report.shared_baseline == 6


# ===========================================================================
# ข้อความผิดพลาดตอนหาไฟล์ไม่เจอ
# ===========================================================================

def test_missing_input_file_says_the_path_not_a_sqlite_error(tmp_path):
    """
    🔴 ไฟล์ไม่มีอยู่ ต้องบอกว่าไฟล์ไหน ไม่ใช่ 'unable to open database file'

    เคสจริง: ผู้ใช้ดาวน์โหลดไฟล์จากเพื่อน Windows ตั้งชื่อให้เป็น
    'from_friend (2).sqlite' เพราะมีไฟล์ชื่อเดิมอยู่แล้ว พอพิมพ์คำสั่งโดยไม่ใส่
    เครื่องหมายคำพูด เทอร์มินัลตัดที่ช่องว่างเป็นสอง argument
    โปรแกรมจึงไปเปิด 'db/from_friend' ซึ่งไม่มีอยู่

    สิ่งที่ได้คือ sqlite3.OperationalError: unable to open database file
    พร้อม traceback เก้าบรรทัด ซึ่งไม่ได้บอกเลยว่าไฟล์ไหนหาไม่เจอ
    ผู้ใช้จึงไม่มีทางเดาได้ว่าปัญหาคือชื่อไฟล์มีช่องว่าง
    """
    from src.errors import SetupError
    from src.merge_db import open_readonly

    missing = tmp_path / "from_friend"
    with pytest.raises(SetupError) as exc:
        open_readonly(missing)

    msg = str(exc.value)
    assert "from_friend" in msg, "ต้องบอกว่าไฟล์ไหนที่หาไม่เจอ"
    assert "unable to open database file" not in msg


def test_hint_about_spaces_when_a_similar_file_exists(tmp_path):
    """
    ถ้ามีไฟล์ที่ชื่อขึ้นต้นเหมือนกันอยู่ในโฟลเดอร์ ให้ชี้เป้าไปเลย

    เป็นเบาะแสที่ชัดที่สุดว่าผู้ใช้เจอปัญหาชื่อไฟล์มีช่องว่าง
    การให้ชื่อไฟล์จริงที่มีอยู่ ทำให้แก้ได้ทันทีโดยไม่ต้องเดา
    """
    from src.errors import SetupError
    from src.merge_db import open_readonly

    (tmp_path / "from_friend (2).sqlite").write_bytes(b"")
    with pytest.raises(SetupError) as exc:
        open_readonly(tmp_path / "from_friend")

    assert "from_friend (2).sqlite" in str(exc.value), \
        "ต้องบอกชื่อไฟล์ที่มีอยู่จริง เพื่อให้เห็นว่าชื่อต่างกันตรงไหน"


def test_a_directory_is_not_mistaken_for_a_missing_file(tmp_path):
    """ชี้ไปที่โฟลเดอร์ต้องบอกว่าเป็นโฟลเดอร์ ไม่ใช่บอกว่าไม่มีไฟล์"""
    from src.errors import SetupError
    from src.merge_db import open_readonly

    with pytest.raises(SetupError) as exc:
        open_readonly(tmp_path)
    assert "โฟลเดอร์" in str(exc.value)


# ===========================================================================
# compare_configs — เตือนเฉพาะตอนที่เครื่องใช้ config ไม่ตรงกันจริง
# ===========================================================================

def test_same_config_history_on_every_machine_is_not_a_mismatch():
    """
    🔴 config ที่เปลี่ยนไปตามเวลา แต่เปลี่ยนเหมือนกันทุกเครื่อง ไม่ใช่ความไม่ตรงกัน

    เคสจริง: โครงงานรันข้ามหลายสัปดาห์ ระหว่างนั้นมีการเพิ่ม receptor ตัวที่สอง
    ลง config.yaml ทำให้ config hash เปลี่ยน ทั้งสองเครื่อง `git pull` เหมือนกัน
    จึงมีคะแนนจาก config ทั้งสามรุ่นเหมือนกันทั้งคู่

        config 353dbd9d ใช้โดย: ของเพื่อน, ของเรา
        config 8b1d16dc ใช้โดย: ของเพื่อน, ของเรา
        config e5f2275f ใช้โดย: ของเพื่อน, ของเรา

    ไม่มีเครื่องไหนใช้ config ที่อีกเครื่องไม่ได้ใช้เลย — ไม่มีอะไรขัดกัน
    แต่โค้ดเดิมเตือนเพราะนับแค่ว่า "มี hash มากกว่าหนึ่งอัน"
    ผลคือ merge-db ปฏิเสธไม่ยอมรวมผล ทั้งที่ข้อมูลถูกต้องทุกอย่าง
    """
    from src.merge_db import compare_configs

    hashes = {
        "ของเรา":    {"aaa", "bbb", "ccc"},
        "ของเพื่อน": {"aaa", "bbb", "ccc"},
    }
    assert compare_configs(hashes) == []


def test_a_config_used_by_only_one_machine_is_a_mismatch():
    """
    เครื่องหนึ่งใช้ config ที่อีกเครื่องไม่ได้ใช้ = อันตรายจริง ต้องเตือน

    นี่คือกรณีที่กลไกนี้ถูกสร้างมาเพื่อจับ: มีคนแก้ config.yaml หลังคัดลอกคิว
    ไปแล้ว คิวยังเหมือนเดิมทุกประการ แต่ vina ถูกเรียกด้วยพารามิเตอร์คนละชุด
    """
    from src.merge_db import compare_configs

    problems = compare_configs({
        "ของเรา":    {"aaa", "bbb"},
        "ของเพื่อน": {"aaa"},
    })
    assert problems, "ต้องเตือน"
    assert any("bbb"[:16] in p for p in problems), "ต้องบอกว่า hash ไหนที่ไม่ตรง"
    assert all("aaa"[:16] not in p for p in problems), \
        "hash ที่ทุกเครื่องใช้เหมือนกัน ไม่ควรถูกรายงานว่าเป็นปัญหา"


def test_single_source_is_never_a_mismatch():
    """ไฟล์เดียวจะขัดกับใครไม่ได้ ต่อให้มี config หลายรุ่นก็ตาม"""
    from src.merge_db import compare_configs
    assert compare_configs({"ของเรา": {"aaa", "bbb", "ccc"}}) == []


def test_merge_is_allowed_when_config_history_matches(tmp_path, base_config):
    """
    ปลายทางของบั๊กนี้: ต้องรวมผลได้จริง ไม่ใช่แค่ compare_configs คืนค่าว่าง

    ถ้าข้อนี้ไม่ผ่าน แปลว่าผู้ใช้ยังรวมผลไม่ได้อยู่ดี
    """
    import copy as _copy

    from src.db import Database
    from src.merge_db import merge_databases

    paths = []
    for i, name in enumerate(("a.sqlite", "b.sqlite")):
        cfg = _copy.deepcopy(base_config)
        db = Database(tmp_path / name, config=cfg, worker_id="M{}".format(i))
        db.init_schema()
        rec = seed_receptor(db)
        job_ids = seed_jobs(db, 4, receptor_id=rec)

        # รันสองรอบด้วย config คนละรุ่น — เหมือนกันทั้งสองเครื่อง
        for round_no, extra in enumerate(({}, {"เพิ่มทีหลัง": 1})):
            cfg2 = _copy.deepcopy(base_config)
            cfg2.update(extra)
            db.config = cfg2
            run_id = db.start_run(command="dock รอบ {}".format(round_no))
            for jid in job_ids[round_no * 2:(round_no + 1) * 2]:
                db.complete_job(job_id=jid, run_id=run_id, affinity=-8.0 - jid,
                                wall_seconds=1.0, cpu_seconds=1.0,
                                vina_version="1.2.7")
        db.close()
        paths.append(str(tmp_path / name))

    report = merge_databases(paths, out=str(tmp_path / "merged.sqlite"))
    assert report.config_mismatch == [], report.config_mismatch
    assert report.is_consistent, "ต้องรวมได้"
    assert report.written_to, "ต้องเขียนไฟล์ผลลัพธ์จริง"


# ===========================================================================
# 🔴 ข้อความช่วยเหลือต้องไม่แนะนำคำสั่งที่ทำลายข้อมูล
# ===========================================================================

def test_the_hint_never_suggests_renaming_onto_an_existing_file(tmp_path):
    """
    🔴 เคสจริง 3 ธ.ค. 2569 — เกือบทับฐานข้อมูลที่ใช้งานอยู่

    ผู้ใช้พิมพ์ path ที่มีช่องว่างโดยไม่ครอบเครื่องหมายคำพูด
        --inputs db/ysc.sqlite db/ysc (2).sqlite

    เชลล์ตัดเป็น db/ysc ซึ่งไม่มีอยู่ ข้อความช่วยเหลือจึงหาไฟล์ชื่อคล้ายกัน
    แล้วแนะนำว่า

        ren "...\\db\\ysc-ก่อนรวม-สำรอง.sqlite" ysc.sqlite

    ไฟล์นั้นคือ **ไฟล์สำรองเก่าของผู้ใช้เอง** ไม่ใช่ไฟล์ของเพื่อน
    ถ้าคำสั่งสำเร็จ ฐานข้อมูลที่มีผล docking 394 CPU-hours จะถูกทับด้วย
    ของเก่า โชคดีที่ Windows ปฏิเสธเพราะมีไฟล์ชื่อนั้นอยู่แล้ว

    ความผิดพลาดคือโค้ดหยิบไฟล์แรกที่ชื่อคล้ายกันมาแนะนำ โดยไม่มีเหตุผลเลย
    ว่าทำไมถึงเป็นไฟล์นั้น และไม่ได้ดูว่าปลายทางมีไฟล์อยู่แล้วหรือไม่
    """
    from src.merge_db import missing_input_message

    folder = tmp_path / "db"
    folder.mkdir()
    (folder / "ysc.sqlite").write_bytes(b"live")
    (folder / "ysc-ก่อนรวม-สำรอง.sqlite").write_bytes(b"old-backup")

    msg = missing_input_message(folder / "ysc")

    assert "ren " not in msg, "ยังแนะนำคำสั่งเปลี่ยนชื่อที่อาจทับไฟล์"
    assert "ysc-ก่อนรวม-สำรอง.sqlite" in msg, "ควรยังบอกว่ามีไฟล์อะไรอยู่"


def test_the_hint_lists_candidates_without_choosing_one(tmp_path):
    """
    บอกว่ามีไฟล์อะไรอยู่ได้ แต่ห้ามเดาแทนผู้ใช้ว่าอันไหนคืออันที่ต้องการ

    โปรแกรมไม่มีทางรู้ว่าไฟล์ไหนคือของเพื่อน การเดาแล้วใส่มาในคำสั่ง
    ที่คัดลอกไปวางได้เลย ทำให้ผู้ใช้เชื่อว่าโปรแกรมรู้ ทั้งที่ไม่รู้
    """
    from src.merge_db import missing_input_message

    folder = tmp_path / "db"
    folder.mkdir()
    (folder / "ysc.sqlite").write_bytes(b"a")
    (folder / "ysc-สำรอง.sqlite").write_bytes(b"b")

    msg = missing_input_message(folder / "ysc")

    assert "เครื่องหมายคำพูด" in msg, "ต้องยังสอนเรื่องช่องว่างในชื่อไฟล์"
    assert msg.count("--inputs") <= 1
