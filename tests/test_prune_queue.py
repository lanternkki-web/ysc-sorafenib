# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/prune_queue.py — ลบงานที่ยังไม่ได้ทำออกจากคิว

ทำไมต้องมีเครื่องมือนี้
---------------------------------------------------------------------------
`enqueue` จับทุกโครงสร้างคูณทุก receptor ซึ่งถูกต้องสำหรับไลบรารี แต่ผิด
สำหรับสารอ้างอิงที่ต้องคู่กับเป้าหมายของตัวเองเท่านั้น เมื่อเผลอสร้างงาน
ที่ไม่ได้ตั้งใจไปแล้ว ต้องมีทางเอาออกโดยไม่แตะผลที่คำนวณไปแล้ว

🔴 เส้นที่ห้ามข้าม: ห้ามลบงานที่มีคะแนนแล้วเด็ดขาด
---------------------------------------------------------------------------
งานที่ยังไม่ได้ทำลบแล้วสร้างใหม่ได้ในไม่กี่วินาที
แต่งานที่มีคะแนนแล้วคือผลการคำนวณจริงที่ใช้เวลาเป็นนาทีต่อชิ้น
และบางชิ้นเป็นผลจากการรันข้ามคืนที่ทำซ้ำไม่ได้ในเวลาอันสั้น
"""

from __future__ import annotations

import copy

import pytest

from conftest import seed_jobs, seed_receptor
from src.db import Database
from src.prune_queue import prune_pending_jobs


@pytest.fixture
def db(tmp_path, base_config):
    cfg = copy.deepcopy(base_config)
    database = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    database.init_schema()
    yield database
    database.close()


def _count_jobs(db) -> int:
    return db.conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"]


# ===========================================================================
# 1. ต้องแสดงก่อนลบเสมอ
# ===========================================================================

def test_dry_run_reports_but_deletes_nothing(db):
    """
    ค่าเริ่มต้นต้องเป็นการดูเฉย ๆ ไม่ใช่ลบจริง

    คำสั่งที่ลบข้อมูลทันทีที่พิมพ์ผิดคือคำสั่งที่รอทำลายงานของใครสักคน
    ต้องเห็นก่อนว่าจะลบอะไรบ้าง แล้วค่อยยืนยัน
    """
    seed_jobs(db, 10)
    report = prune_pending_jobs(db)

    assert report.matched == 10
    assert report.deleted == 0
    assert _count_jobs(db) == 10


def test_apply_actually_deletes(db):
    seed_jobs(db, 10)
    report = prune_pending_jobs(db, apply=True)

    assert report.matched == 10
    assert report.deleted == 10
    assert _count_jobs(db) == 0


# ===========================================================================
# 2. เส้นที่ห้ามข้าม
# ===========================================================================

def test_jobs_with_scores_are_never_deleted(db):
    """
    งานที่มีคะแนนแล้วต้องรอดเสมอ ไม่ว่าสถานะในตารางจะเป็นอะไร

    ตรวจซ้ำที่ระดับคำสั่งลบ ไม่พึ่งแค่คอลัมน์ status เพราะถ้าสถานะเพี้ยน
    ด้วยเหตุใดก็ตาม ผลการคำนวณจริงจะหายไปอย่างกู้ไม่ได้
    """
    job_ids = seed_jobs(db, 6)
    run_id = db.start_run(command="test")
    for jid in job_ids[:3]:
        db.claim_job()
    for jid in job_ids[:3]:
        db.complete_job(job_id=jid, run_id=run_id, affinity=-9.0,
                        wall_seconds=10.0, cpu_seconds=10.0, vina_version="1.2.7")

    # จงใจทำให้สถานะเพี้ยน: งานที่มีคะแนนแล้วกลับเป็น pending
    db.conn.execute("UPDATE jobs SET status = 'pending' WHERE id = ?", (job_ids[0],))

    report = prune_pending_jobs(db, apply=True)

    survived = {r["id"] for r in db.conn.execute("SELECT id FROM jobs")}
    assert job_ids[0] in survived, "งานที่มีคะแนนแล้วต้องไม่ถูกลบ"
    assert report.protected == 3, "ทั้งสามงานที่มีคะแนนต้องถูกกันไว้หมด"


def test_scores_table_is_untouched(db):
    """จำนวนคะแนนต้องเท่าเดิมหลังล้างคิว"""
    job_ids = seed_jobs(db, 6)
    run_id = db.start_run(command="test")
    db.claim_job()
    db.complete_job(job_id=job_ids[0], run_id=run_id, affinity=-9.0,
                    wall_seconds=10.0, cpu_seconds=10.0, vina_version="1.2.7")

    before = db.conn.execute("SELECT COUNT(*) AS n FROM scores").fetchone()["n"]
    prune_pending_jobs(db, apply=True)
    after = db.conn.execute("SELECT COUNT(*) AS n FROM scores").fetchone()["n"]

    assert before == after == 1


# ===========================================================================
# 3. จำกัดขอบเขตได้
# ===========================================================================

def test_can_limit_to_one_receptor(db, base_config):
    """
    ลบเฉพาะงานของ receptor ที่ระบุได้ — ใช้ตอนตัดสินใจไม่ทำเป้าหมายนั้น

    ของอื่นต้องไม่ถูกแตะ เพราะการล้างเกินคือการทำลายงานที่ตั้งใจจะทำ
    """
    # ต้องให้ file_hash และกล่องต่างกันจริง ไม่งั้น cache_key จะชนกัน
    # เพราะคีย์คำนวณจากเนื้อหาของงาน: receptor ที่ไฟล์เหมือนกันและกล่องเดียวกัน
    # ถือเป็นเงื่อนไขการคำนวณเดียวกัน ระบบจึงไม่สร้างงานซ้ำให้ — ซึ่งถูกต้องแล้ว
    craf = db.add_receptor(
        name="craf_model", target="CRAF", file_hash="a" * 64,
        box_center=(10.0, 20.0, 30.0), box_size=(22.0, 22.0, 22.0))
    braf = db.add_receptor(
        name="braf_1uwh", target="BRAF", file_hash="b" * 64,
        box_center=(74.7, 43.8, 66.1), box_size=(26.0, 30.0, 28.0))
    seed_jobs(db, 4, receptor_id=craf)
    seed_jobs(db, 3, receptor_id=braf)

    report = prune_pending_jobs(db, receptor="braf_1uwh", apply=True)

    assert report.deleted == 3
    remaining = db.conn.execute(
        """SELECT r.name AS name, COUNT(*) AS n FROM jobs j
             JOIN receptors r ON r.id = j.receptor_id GROUP BY r.name""").fetchall()
    assert {r["name"]: r["n"] for r in remaining} == {"craf_model": 4}


def test_unknown_receptor_name_is_refused(db):
    """พิมพ์ชื่อผิดต้องหยุด ไม่ใช่ลบศูนย์งานแล้วบอกว่าสำเร็จ"""
    from src.errors import SetupError

    seed_jobs(db, 3)
    with pytest.raises(SetupError, match="ไม่พบ receptor"):
        prune_pending_jobs(db, receptor="พิมพ์ผิด", apply=True)


# ===========================================================================
# 4. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_prune_queue_step():
    from src.cli import STEPS
    assert "prune-queue" in {name for name, _module, _desc in STEPS}
