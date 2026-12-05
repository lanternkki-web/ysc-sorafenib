# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/db.py

เทสต์เหล่านี้คือ "นิยามว่างานข้อ 1 เสร็จแล้ว" ไม่ใช่ของประดับ
แต่ละตัวพิสูจน์คุณสมบัติที่ถ้าพังแล้วจะทำให้ข้อมูลการทดลองเชื่อถือไม่ได้
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import FakeClock, PROJECT_ROOT, seed_jobs, seed_receptor
from src.db import Database, canonical_json, compute_cache_key, config_hash


# ===========================================================================
# 1. การจองงานพร้อมกันหลายเธรด — คุณสมบัติที่สำคัญที่สุด
# ===========================================================================

def test_concurrent_claim_no_duplicate(make_db):
    """
    8 เธรดแย่งจองงานพร้อมกัน ต้องไม่มีงานใดถูกจองซ้ำ และไม่มีงานตกหล่น

    ถ้าข้อนี้พัง = เครื่องสองเครื่องจะ dock โมเลกุลเดียวกันซ้ำ เปลืองเวลาหลายชั่วโมง
    และอาจได้คะแนนสองค่าสำหรับงานเดียวกัน ทำให้สถิติผิด
    """
    db = make_db()
    n_jobs = 200
    seed_jobs(db, n_jobs)

    claimed: list[int] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        mine: list[int] = []
        try:
            while True:
                job = db.claim_job()
                if job is None:
                    break
                mine.append(job["id"])
        except BaseException as exc:          # pragma: no cover
            errors.append(exc)
        finally:
            with lock:
                claimed.extend(mine)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not errors, "เธรดมี exception: {}".format(errors)
    assert len(claimed) == len(set(claimed)), "มีงานถูกจองซ้ำ!"
    assert len(claimed) == n_jobs, "จองได้ {} จาก {} งาน".format(len(claimed), n_jobs)
    assert db.pending_count() == 0


# ===========================================================================
# 2. กู้คืนหลัง process ตายกลางคัน
# ===========================================================================

def _wait_until(predicate, timeout: float = 30.0, interval: float = 0.05) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def test_crash_recovery(make_db):
    """
    kill worker กลางคัน แล้วรันใหม่ ต้องทำงานต่อได้ ไม่มีงานหาย ไม่มีงานซ้ำ

    นี่คือสถานการณ์จริงที่จะเกิดแน่ ๆ: docking ใช้เวลาหลายวัน ระหว่างนั้น
    ไฟดับ ต้องปิดเครื่องไปโรงเรียน หรือเผลอกด Ctrl-C
    ถ้าข้อนี้พัง = เสียงาน docking ที่รันไปแล้วหลายชั่วโมง
    """
    stale = 0.5
    db = make_db(stale_heartbeat_seconds=stale)
    run_id = db.start_run(command="test_crash_recovery")
    n_jobs = 20
    seed_jobs(db, n_jobs)

    def done_count() -> int:
        return db.job_status_counts().get("done", 0)

    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "tests" / "_crash_worker.py"),
         str(db.path), str(run_id), "0.4"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        assert _wait_until(lambda: done_count() >= 2, timeout=30), "worker ไม่เริ่มทำงาน"
        # ตอนนี้ worker กำลังนอนรอกลางงานชิ้นที่ 3 -> ฆ่าทิ้งเลย
        proc.kill()          # portable: Windows -> TerminateProcess
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:              # pragma: no cover
            proc.kill()
            proc.wait(timeout=15)

    counts = db.job_status_counts()
    assert counts.get("claimed", 0) == 1, "ควรมีงานค้างคาสถานะ claimed 1 ชิ้น ได้ {}".format(counts)
    done_before = counts.get("done", 0)
    assert done_before >= 2

    # ยังไม่ถึงเวลา stale -> ยังไม่คืนงาน
    assert db.requeue_stale_jobs() == 0

    time.sleep(stale + 0.2)
    assert db.requeue_stale_jobs() == 1, "งานของ worker ที่ตายต้องถูกคืนเข้าคิว"
    assert db.job_status_counts().get("claimed", 0) == 0

    # รันต่อจนจบด้วย worker ตัวใหม่
    while True:
        job = db.claim_job()
        if job is None:
            break
        db.complete_job(job["id"], run_id, affinity=-8.0, wall_seconds=0.01,
                        cpu_seconds=0.01, vina_version="1.2.7")

    rows = db.conn.execute("SELECT job_id FROM scores").fetchall()
    job_ids = [r["job_id"] for r in rows]
    assert len(job_ids) == n_jobs, "งานหาย: ได้คะแนน {} จาก {}".format(len(job_ids), n_jobs)
    assert len(set(job_ids)) == n_jobs, "มีคะแนนซ้ำสำหรับงานเดียวกัน"
    assert db.job_status_counts() == {"done": n_jobs}

    # งานที่ถูกกู้คืนต้องมี attempts = 2 (ครั้งแรกตายไป ครั้งที่สองสำเร็จ)
    retried = db.conn.execute("SELECT COUNT(*) AS n FROM jobs WHERE attempts > 1").fetchone()["n"]
    assert retried == 1


# ===========================================================================
# 3. heartbeat ขาด -> คืนงานเข้าคิว (ใช้นาฬิกาปลอม)
# ===========================================================================

def test_stale_heartbeat_requeue(make_db):
    """
    ทดสอบเกณฑ์ 15 นาทีจริงโดยไม่ต้องรอ 15 นาที — ด้วยการฉีดนาฬิกาปลอม
    """
    clock = FakeClock()
    db = make_db(clock=clock)              # ใช้ stale_heartbeat_seconds = 900 ตาม config จริง
    seed_jobs(db, 3)

    job = db.claim_job()
    assert job is not None
    assert db.job_status_counts()["claimed"] == 1

    # ผ่านไป 10 นาที ยังไม่ถึงเกณฑ์
    clock.advance(600)
    assert db.requeue_stale_jobs() == 0

    # worker ยังมีชีวิต ส่ง heartbeat มา -> นาฬิกาเดินต่ออีก 10 นาทีก็ยังไม่ stale
    db.heartbeat(job["id"])
    clock.advance(600)
    assert db.requeue_stale_jobs() == 0

    # worker ตาย ไม่มี heartbeat อีก ผ่านไปเกิน 15 นาที
    clock.advance(901)
    assert db.requeue_stale_jobs() == 1
    assert db.job_status_counts().get("claimed", 0) == 0

    # จองใหม่ได้ และเป็นงานชิ้นเดิม
    again = db.claim_job()
    assert again is not None and again["id"] == job["id"]
    assert again["attempts"] == 2


def test_stale_job_exceeding_max_attempts_is_failed(make_db):
    """งานที่ตายซ้ำเกิน max_attempts ต้องกลายเป็น failed ไม่ใช่วนคืนคิวไม่รู้จบ"""
    clock = FakeClock()
    db = make_db(clock=clock, max_attempts=2)
    seed_jobs(db, 1)

    for _ in range(2):
        assert db.claim_job() is not None
        clock.advance(901)
        db.requeue_stale_jobs()

    assert db.job_status_counts().get("failed", 0) == 1
    assert db.claim_job() is None, "งานที่ failed แล้วต้องไม่ถูกหยิบมาทำอีก"


# ===========================================================================
# 4. cache
# ===========================================================================

def test_cache_hit(make_db):
    """
    คีย์เดิม -> คืนคะแนนเดิม ไม่ต้องเรียก vina ซ้ำ และตัวนับ cache_hit ต้องเพิ่ม
    """
    db = make_db()
    run_id = db.start_run()
    seed_jobs(db, 1)

    job = db.claim_job()
    db.complete_job(job["id"], run_id, affinity=-10.25, wall_seconds=42.0,
                    cpu_seconds=40.5, vina_version="1.2.7")

    cached = db.lookup_cached_score(job["cache_key"], run_id=run_id)
    assert cached is not None
    assert cached["affinity"] == pytest.approx(-10.25)
    assert db.get_counter(run_id, "cache_hit") == 1
    assert db.get_counter(run_id, "cache_miss") == 0

    assert db.lookup_cached_score("ไม่มีคีย์นี้", run_id=run_id) is None
    assert db.get_counter(run_id, "cache_miss") == 1


def test_enqueue_same_job_twice_is_deduplicated(make_db):
    """enqueue งานเดิมซ้ำต้องได้ job เดิม ไม่เกิดแถวใหม่ (ชั้นกันงานซ้ำชั้นแรก)"""
    db = make_db()
    rec = seed_receptor(db)
    mol = db.add_molecule(smiles="CCO", inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N")
    st = db.add_structure(mol, "pH7.4_s0", "CCO", "AAAAAAAAAAAAAA-BBBBBBBBBB-N")

    kw = dict(structure_id=st, receptor_id=rec, exhaustiveness=8,
              seed=42, vina_version="1.2.7")
    id1, created1 = db.enqueue_job(**kw)
    id2, created2 = db.enqueue_job(**kw)

    assert created1 is True and created2 is False
    assert id1 == id2
    assert db.conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"] == 1

    # เปลี่ยน seed = งานคนละชิ้น เพราะผลลัพธ์อาจต่างกัน
    id3, created3 = db.enqueue_job(**{**kw, "seed": 43})
    assert created3 is True and id3 != id1


def test_cache_key_sensitivity():
    """
    cache_key ต้องเปลี่ยนเมื่อเงื่อนไขใด ๆ ที่มีผลต่อคะแนนเปลี่ยน

    ถ้าข้อนี้พัง = เราจะดึงคะแนนเก่าที่คำนวณด้วยเงื่อนไขคนละอย่างมาใช้
    ซึ่งเป็นความผิดพลาดที่ร้ายแรงที่สุดแบบหนึ่ง เพราะมันเงียบ ไม่มี error ให้เห็น
    """
    base = dict(
        canonical_smiles="CCO", inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N",
        receptor_file_hash="f" * 64, box_center=(10.0, 20.0, 30.0),
        box_size=(22.0, 22.0, 22.0), exhaustiveness=8, seed=42,
        vina_version="1.2.7",
    )
    k0 = compute_cache_key(**base)

    # เรียกซ้ำด้วยค่าเดิมต้องได้คีย์เดิมเสมอ (deterministic)
    assert compute_cache_key(**base) == k0

    variants = {
        "canonical_smiles": "CCC",
        "inchikey": "ZZZZZZZZZZZZZZ-BBBBBBBBBB-N",
        "receptor_file_hash": "e" * 64,
        "box_center": (10.5, 20.0, 30.0),
        "box_size": (24.0, 22.0, 22.0),
        "exhaustiveness": 32,
        "seed": 43,
        "vina_version": "1.2.5",
    }
    for field, value in variants.items():
        changed = compute_cache_key(**{**base, field: value})
        assert changed != k0, "เปลี่ยน {} แล้วคีย์ไม่เปลี่ยน".format(field)

    # ความต่างต่ำกว่าความละเอียดที่ปัด (3 ตำแหน่ง) ต้อง "ไม่" ทำให้คีย์เปลี่ยน
    # มิฉะนั้น cache จะ miss เพราะ float repr ต่างกันนิดเดียว
    near = compute_cache_key(**{**base, "box_center": (10.0000001, 20.0, 30.0)})
    assert near == k0

    # -0.0 กับ 0.0 ต้องได้คีย์เดียวกัน
    a = compute_cache_key(**{**base, "box_center": (0.0, 20.0, 30.0)})
    b = compute_cache_key(**{**base, "box_center": (-0.0, 20.0, 30.0)})
    assert a == b


# ===========================================================================
# 5. เวลาต้องถูกบันทึกเสมอ
# ===========================================================================

def test_timing_recorded(make_db):
    """ทุกคะแนนต้องมี wall_seconds และ cpu_seconds — เป็นหลักฐานการวัดประสิทธิภาพ"""
    db = make_db()
    run_id = db.start_run()
    seed_jobs(db, 5)

    while True:
        job = db.claim_job()
        if job is None:
            break
        db.complete_job(job["id"], run_id, affinity=-7.5, wall_seconds=12.5,
                        cpu_seconds=11.0, vina_version="1.2.7")

    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM scores WHERE wall_seconds IS NULL OR cpu_seconds IS NULL"
    ).fetchone()
    assert row["n"] == 0

    summary = db.compute_cost_summary(run_id)
    assert summary["n_scores"] == 5
    assert summary["cpu_seconds_total"] == pytest.approx(55.0)
    assert summary["mean_cpu_seconds"] == pytest.approx(11.0)


def test_schema_rejects_missing_timing(make_db):
    """
    บังคับที่ระดับ schema ไม่ใช่แค่มารยาทในโค้ด

    ต่อให้โค้ดส่วนอื่นเขียนผิดในอนาคต ฐานข้อมูลก็จะปฏิเสธการบันทึกคะแนนที่ไม่มีเวลา
    """
    db = make_db()
    run_id = db.start_run()
    seed_jobs(db, 1)
    job = db.claim_job()

    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute(
            """INSERT INTO scores (job_id, run_id, affinity, wall_seconds,
                                   cpu_seconds, vina_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (job["id"], run_id, -9.0, None, 1.0, "1.2.7", 0.0),
        )


def test_scores_unique_per_job(make_db):
    """1 job มีคะแนนได้ไม่เกิน 1 ค่า — กันการนับงานซ้ำที่ระดับ schema"""
    db = make_db()
    run_id = db.start_run()
    seed_jobs(db, 1)
    job = db.claim_job()
    db.complete_job(job["id"], run_id, -9.0, 1.0, 1.0, "1.2.7")

    with pytest.raises(sqlite3.IntegrityError):
        db.complete_job(job["id"], run_id, -9.1, 1.0, 1.0, "1.2.7")


# ===========================================================================
# 6. การแบ่งงานข้ามเครื่อง
# ===========================================================================

def test_shard_partition(make_db):
    """
    --shard 0 --of 2 กับ --shard 1 --of 2 ต้องแบ่งงานครบ ไม่ทับกัน ไม่ขาด

    นี่คือวิธีที่เครื่อง A กับเครื่อง B แบ่งงานกันโดยไม่ต้องคุยกันผ่านเครือข่าย
    """
    db = make_db()
    n_jobs = 100
    all_ids = set(seed_jobs(db, n_jobs))

    def drain(shard: int, of: int) -> set[int]:
        got = set()
        while True:
            job = db.claim_job(shard=shard, of=of)
            if job is None:
                break
            got.add(job["id"])
        return got

    s0 = drain(0, 2)
    s1 = drain(1, 2)

    assert s0 & s1 == set(), "สอง shard จองงานชิ้นเดียวกัน"
    assert s0 | s1 == all_ids, "มีงานตกหล่นจากการแบ่ง shard"
    assert all(i % 2 == 0 for i in s0)
    assert all(i % 2 == 1 for i in s1)


def test_shard_arguments_validated(make_db):
    db = make_db()
    with pytest.raises(ValueError):
        db.claim_job(shard=0)
    with pytest.raises(ValueError):
        db.claim_job(of=2)
    with pytest.raises(ValueError):
        db.claim_job(shard=2, of=2)


# ===========================================================================
# 7. provenance — ทุกผลลัพธ์ย้อนกลับไปหา run ได้
# ===========================================================================

def test_prediction_provenance(make_db):
    """
    ค่าที่โมเดลทำนายทุกค่าต้องสาวกลับไปได้ว่า มาจากโมเดลตัวไหน เทรนในรอบไหน
    ด้วยโค้ดคอมมิตไหน และค่า config อะไร

    สำคัญต่อ active learning เป็นพิเศษ เพราะโมเดลถูกเทรนใหม่หลายรอบ
    ถ้าไม่ผูก prediction กับ model จะอธิบายไม่ได้ว่าทำไมถึงเลือก dock ตัวนี้
    """
    db = make_db()
    run_id = db.start_run(command="train surrogate")
    rec = seed_receptor(db)
    mol = db.add_molecule(smiles="CCO", inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N")
    st = db.add_structure(mol, "pH7.4_s0", "CCO", "AAAAAAAAAAAAAA-BBBBBBBBBB-N")

    model_id = db.conn.execute(
        """INSERT INTO models (worker_id, run_id, receptor_id, al_round, algo,
                               hyperparams_json, feature_spec_hash, n_train,
                               cv_spearman, delta_calibration, trained_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        ("T", run_id, rec, 3, "RandomForestRegressor",
         canonical_json({"n_estimators": 500, "random_state": 42}),
         "feat-hash", 480, 0.71, 0.83, 0.0),
    ).lastrowid

    db.conn.execute(
        """INSERT INTO predictions (model_id, structure_id, predicted_affinity,
                                    uncertainty, created_at)
           VALUES (?,?,?,?,?)""",
        (model_id, st, -9.2, 0.45, 0.0),
    )

    row = db.conn.execute(
        """SELECT p.predicted_affinity, p.uncertainty, m.al_round, m.algo,
                  m.delta_calibration, r.id AS run_id, r.config_hash, r.git_commit
             FROM predictions p
             JOIN models m ON m.id = p.model_id
             JOIN runs   r ON r.id = m.run_id
            WHERE p.structure_id = ?""",
        (st,),
    ).fetchone()

    assert row["run_id"] == run_id
    assert row["al_round"] == 3
    assert row["algo"] == "RandomForestRegressor"
    assert row["uncertainty"] == pytest.approx(0.45)
    assert row["config_hash"] == config_hash(db.config)


def test_run_records_provenance(make_db):
    db = make_db()
    run_id = db.start_run(command="pytest", notes="ทดสอบ")
    row = db.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()

    assert row["config_hash"] == config_hash(db.config)
    assert "python" in row["package_versions_json"]
    assert row["finished_at"] is None
    db.finish_run(run_id)
    row2 = db.conn.execute("SELECT finished_at FROM runs WHERE id = ?", (run_id,)).fetchone()
    assert row2["finished_at"] is not None


# ===========================================================================
# 8. ความถูกต้องพื้นฐานของฐานข้อมูล
# ===========================================================================

def test_wal_and_foreign_keys_enabled(make_db):
    """
    WAL ทำให้อ่าน-เขียนพร้อมกันได้ / foreign_keys บังคับความสัมพันธ์ระหว่างตาราง
    SQLite ปิด foreign_keys เป็นค่าเริ่มต้น ถ้าลืมเปิดจะลบข้อมูลทิ้งกำพร้าได้เงียบ ๆ
    """
    db = make_db()
    assert db.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert db.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute(
            """INSERT INTO structures (worker_id, molecule_id, protonation_state,
                                       smiles, inchikey, created_at)
               VALUES ('T', 999999, 'x', 'CCO', 'K', 0.0)"""
        )


def test_molecule_deduplicated_by_inchikey(make_db):
    """InChIKey ซ้ำ = โมเลกุลเดียวกัน -> คืน id เดิม (กลไกกันซ้ำตอน merge สองเครื่อง)"""
    db = make_db()
    key = "AAAAAAAAAAAAAA-BBBBBBBBBB-N"
    a = db.add_molecule(smiles="CCO", inchikey=key)
    b = db.add_molecule(smiles="CCO", inchikey=key, source="อีกแหล่ง")
    assert a == b
    assert db.conn.execute("SELECT COUNT(*) AS n FROM molecules").fetchone()["n"] == 1


@pytest.mark.slow
def test_multiprocess_claim_no_duplicate(make_db):
    """
    6 process แยกกันจริงแย่งจองงาน 300 ชิ้นจากไฟล์เดียวกัน

    ต่างจากเทสต์เธรดตรงที่ process แยกกันคนละ interpreter ไม่มี GIL คอยกั้น
    และเป็นสถานการณ์จริงที่สุด: เวลารัน worker หลายตัวบนเครื่องเดียว
    เราจะเปิดหลาย process ไม่ใช่หลายเธรด (เพราะ vina เป็นโปรแกรมภายนอก)

    นี่คือข้อพิสูจน์ว่า BEGIN IMMEDIATE + WAL ทำงานถูกต้องจริงในระดับระบบปฏิบัติการ
    """
    import json

    db = make_db()
    n_jobs = 300
    all_ids = set(seed_jobs(db, n_jobs))

    procs = [
        subprocess.Popen(
            [sys.executable, str(PROJECT_ROOT / "tests" / "_claim_worker.py"),
             str(db.path), "W{}".format(k)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for k in range(6)
    ]

    claimed: list[int] = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, "worker ล้มเหลว: {}".format(err[-500:])
        claimed.extend(json.loads(out.strip().splitlines()[-1]))

    assert len(claimed) == len(set(claimed)), "มีงานถูกจองซ้ำข้าม process"
    assert set(claimed) == all_ids, "งานตกหล่น"
    assert db.pending_count() == 0


def test_identical_chemistry_shares_one_job_but_both_resolve(make_db):
    """
    structure สองแถวที่เนื้อหาเคมีเหมือนกันเป๊ะต้องใช้ job เดียวกัน (ประหยัดการคำนวณ)
    แต่ "ทั้งคู่" ต้องอ่านคะแนนได้

    กรณีนี้เกิดจริงได้สองทาง:
      1) Dimorphite-DL คืน protonation state ที่ซ้ำกันสำหรับโมเลกุลบางตัว
      2) CReM สร้างโมเลกุลเดียวกันจากคนละเส้นทางการดัดแปลง

    ถ้าไม่มีกลไกนี้ เราจะ dock ซ้ำโดยเปล่าประโยชน์ หรือแย่กว่านั้นคือ
    หาคะแนนของ structure ตัวที่สองไม่เจอทั้งที่คำนวณไปแล้ว
    """
    db = make_db()
    run_id = db.start_run()
    rec = seed_receptor(db)
    key = "SAMECHEM00000A-BBBBBBBBBB-N"
    mol = db.add_molecule(smiles="CCO", inchikey=key)

    # สอง state ที่บังเอิญได้โครงสร้างเดียวกัน
    st_a = db.add_structure(mol, "pH7.4_s0", "CCO", key)
    st_b = db.add_structure(mol, "pH7.4_s1", "CCO", key)
    assert st_a != st_b, "ต้องเป็นคนละแถวในตาราง structures"

    params = dict(receptor_id=rec, exhaustiveness=8, seed=42, vina_version="1.2.7")
    job_a, created_a = db.enqueue_job(structure_id=st_a, **params)
    job_b, created_b = db.enqueue_job(structure_id=st_b, **params)

    assert created_a is True and created_b is False
    assert job_a == job_b, "เนื้อหาเหมือนกันต้องใช้ job เดียวกัน"
    assert db.conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"] == 1

    job = db.claim_job()
    db.complete_job(job["id"], run_id, affinity=-8.8, wall_seconds=30.0,
                    cpu_seconds=29.0, vina_version="1.2.7")

    # ทั้งสอง structure ต้องอ่านคะแนนได้เท่ากัน แม้ job จะชี้ไปที่ตัวเดียว
    for st in (st_a, st_b):
        got = db.get_score_for_structure(structure_id=st, **params)
        assert got is not None, "structure {} อ่านคะแนนไม่ได้".format(st)
        assert got["affinity"] == pytest.approx(-8.8)

    # ตรวจว่า job ชี้ไปที่ตัวแรกเท่านั้น -> ยืนยันว่าถ้าค้นแบบตรง ๆ จะพลาดตัวที่สอง
    owner = db.conn.execute("SELECT structure_id FROM jobs").fetchone()["structure_id"]
    assert owner == st_a


def test_distinct_protonation_states_get_separate_jobs(make_db):
    """protonation state ที่โครงสร้างต่างกันจริงต้องได้คนละ job (จะได้ dock ครบทุกแบบ)"""
    db = make_db()
    rec = seed_receptor(db)
    mol = db.add_molecule(smiles="CC(=O)O", inchikey="ACID0000000AA-BBBBBBBBBB-N")

    st_neutral = db.add_structure(mol, "pH7.4_s0", "CC(=O)O", "ACID0000000AA-BBBBBBBBBB-N",
                                  net_charge=0)
    st_anion = db.add_structure(mol, "pH7.4_s1", "CC(=O)[O-]", "ACID0000000AB-CCCCCCCCCC-M",
                                net_charge=-1)

    params = dict(receptor_id=rec, exhaustiveness=8, seed=42, vina_version="1.2.7")
    job1, c1 = db.enqueue_job(structure_id=st_neutral, **params)
    job2, c2 = db.enqueue_job(structure_id=st_anion, **params)

    assert c1 and c2
    assert job1 != job2
    assert db.conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"] == 2


# ===========================================================================
# 🔴 งานที่ล้มเหลวต้องบอกได้ว่าล้มเพราะอะไร
#
# เหตุที่เกิดจริง 25 พ.ย. 2026: status ขึ้น "failed 2" แล้วจบแค่นั้น
# ผู้ใช้ถามว่าจะดูรายละเอียดยังไง — คำตอบคือดูไม่ได้เลยจากบรรทัดคำสั่ง
# ต้องเปิด SQLite เองเท่านั้น ทั้งที่เหตุผลถูกบันทึกใน jobs.last_error อยู่แล้ว
#
# เรื่องนี้สำคัญเพราะสองสาเหตุนี้ต้องทำคนละอย่างกันโดยสิ้นเชิง:
#   timeout            -> ไม่เป็นไร บันทึกลงตารางการสูญเสียแล้วเดินต่อ
#   ไม่พบไฟล์ ligand   -> ตั้งค่าผิด ต้องหยุดแก้ก่อน ไม่งั้นงานที่เหลือพังหมด
# ถ้าเห็นแค่ตัวเลข แยกสองกรณีนี้ไม่ออก
# ===========================================================================

def _fail_jobs(db, reasons):
    """ทำให้งานที่ยังไม่ทำกลายเป็นล้มเหลว พร้อมเหตุผลที่กำหนด"""
    ids = [r["id"] for r in db.conn.execute(
        "SELECT id FROM jobs WHERE status='pending' ORDER BY id LIMIT ?",
        (len(reasons),))]
    assert len(ids) == len(reasons), "มีงานไม่พอให้ทำให้ล้มเหลว"
    for job_id, reason in zip(ids, reasons):
        db.conn.execute(
            "UPDATE jobs SET status='failed', attempts=3, last_error=? WHERE id=?",
            (reason, job_id))
    db.conn.commit()
    return ids


def test_failed_jobs_returns_the_recorded_reason(make_db):
    db = make_db()
    seed_jobs(db, 5)
    _fail_jobs(db, ["timeout: vina ไม่จบภายใน 900 วินาที"])

    rows = db.failed_jobs()
    assert len(rows) == 1
    assert "timeout" in rows[0]["last_error"]
    assert rows[0]["attempts"] == 3
    assert rows[0]["receptor"], "ต้องบอกด้วยว่าล้มที่ receptor ไหน"


def test_failed_jobs_is_empty_when_nothing_failed(make_db):
    db = make_db()
    seed_jobs(db, 3)
    assert db.failed_jobs() == []


def test_failed_jobs_respects_limit(make_db):
    db = make_db()
    seed_jobs(db, 10)
    _fail_jobs(db, ["timeout"] * 6)
    assert len(db.failed_jobs(limit=2)) == 2
    assert len(db.failed_jobs(limit=99)) == 6


def test_failure_reasons_groups_by_cause_not_by_job(make_db):
    """
    🔴 ต้องจัดกลุ่มตามสาเหตุ ไม่ใช่ตามข้อความเต็ม

    ข้อความเต็มมักมีชื่อไฟล์เฉพาะของงานนั้นติดมาด้วย ถ้าจัดกลุ่มด้วย
    ข้อความเต็มจะได้หนึ่งกลุ่มต่อหนึ่งงาน ซึ่งไม่ช่วยให้เห็นภาพรวมเลย
    """
    db = make_db()
    seed_jobs(db, 10)
    _fail_jobs(db, [
        "timeout: vina ไม่จบภายใน 900 วินาที",
        "timeout: vina ไม่จบภายใน 900 วินาที",
        "timeout: vina ไม่จบภายใน 900 วินาที",
        "ไม่พบไฟล์ ligand: ligands/pdbqt_ref/CHEMBL1.pdbqt",
        "ไม่พบไฟล์ ligand: ligands/pdbqt_ref/CHEMBL2.pdbqt",
    ])
    reasons = db.failure_reasons()
    assert len(reasons) == 2, "ชื่อไฟล์ต่างกันต้องไม่กลายเป็นคนละกลุ่ม"
    assert reasons[0] == ("timeout", 3)          # เรียงจากมากไปน้อย
    assert reasons[1][1] == 2


def test_failure_reasons_handles_missing_message(make_db):
    db = make_db()
    seed_jobs(db, 3)
    job_id = db.conn.execute(
        "SELECT id FROM jobs WHERE status='pending' LIMIT 1").fetchone()["id"]
    db.conn.execute(
        "UPDATE jobs SET status='failed', last_error=NULL WHERE id=?", (job_id,))
    db.conn.commit()
    assert db.failure_reasons() == [("(ไม่ได้บันทึกเหตุผล)", 1)]


# ===========================================================================
# 🔴 "ยังทำงานอยู่ไหม" — คำถามที่จำนวนงานค้างตอบไม่ได้
#
# ถ้าโปรแกรม docking ตายกลางคัน ตัวเลข pending จะค้างอยู่เท่าเดิมตลอดไป
# โดยไม่มีอะไรบอก ผู้ใช้จะนั่งรอข้ามคืนโดยไม่รู้ว่าไม่มีอะไรเกิดขึ้นแล้ว
# เวลาของคะแนนล่าสุดคือสัญญาณที่ตรงที่สุด
# ===========================================================================

def _score_some(db, n, at):
    """บันทึกคะแนน n งาน โดยกำหนดเวลาที่บันทึกเอง"""
    run_id = db.start_run(command="test")
    ids = [r["id"] for r in db.conn.execute(
        "SELECT id FROM jobs WHERE status='pending' ORDER BY id LIMIT ?", (n,))]
    for job_id in ids:
        db.complete_job(job_id=job_id, run_id=run_id, affinity=-9.0,
                        wall_seconds=1.0, cpu_seconds=1.0, vina_version="1.2.7")
    db.conn.execute("UPDATE scores SET created_at = ? WHERE job_id IN ({})"
                    .format(",".join("?" * len(ids))), [at, *ids])
    db.conn.commit()
    return ids


def test_activity_reports_no_scores_yet(make_db):
    db = make_db()
    seed_jobs(db, 5)
    act = db.recent_activity()
    assert act["seconds_since"] is None
    assert act["n_total"] == 0


def test_activity_detects_a_running_worker(make_db):
    """คะแนนเพิ่งถูกบันทึก = ยังทำงานอยู่"""
    clock = [1_000_000.0]
    db = make_db(clock=lambda: clock[0])
    seed_jobs(db, 10)
    _score_some(db, 3, at=clock[0] - 30)        # 30 วินาทีที่แล้ว

    act = db.recent_activity()
    assert act["seconds_since"] == pytest.approx(30, abs=2)
    assert act["n_recent"] == 3


def test_activity_detects_a_dead_worker(make_db):
    """
    🔴 คะแนนล่าสุดนานมากแล้ว = โปรแกรมตายไปแล้ว
    ถ้าดูแต่ pending จะแยกกรณีนี้จาก "กำลังทำงานช้า ๆ" ไม่ออกเลย
    """
    clock = [1_000_000.0]
    db = make_db(clock=lambda: clock[0])
    seed_jobs(db, 10)
    _score_some(db, 3, at=clock[0] - 7200)      # 2 ชั่วโมงที่แล้ว

    act = db.recent_activity(window_minutes=10)
    assert act["seconds_since"] == pytest.approx(7200, abs=5)
    assert act["n_recent"] == 0, "ในหน้าต่าง 10 นาทีต้องไม่มีงานเสร็จเลย"
    assert act["jobs_per_hour"] == 0.0


def test_activity_measures_real_throughput(make_db):
    """
    ความเร็วจริงจากงานที่เพิ่งเสร็จ ใช้ประมาณเวลาที่เหลือได้แม่นกว่า
    ค่าเฉลี่ยตลอดทั้งการรัน ซึ่งรวมช่วงที่เครื่องหยุดไปด้วย
    """
    clock = [1_000_000.0]
    db = make_db(clock=lambda: clock[0])
    seed_jobs(db, 20)
    _score_some(db, 5, at=clock[0] - 60)        # 5 งานในนาทีที่ผ่านมา

    act = db.recent_activity(window_minutes=10)
    assert act["n_recent"] == 5
    assert act["jobs_per_hour"] == pytest.approx(30.0)   # 5 งาน / 10 นาที


def test_failure_summary_uses_only_the_first_line(make_db):
    """
    🔴 ข้อความผิดพลาดหลายอันมีคำอธิบายเพิ่มในบรรทัดถัดไป
    ถ้าตัดด้วยจำนวนตัวอักษรเฉย ๆ จะได้เศษของบรรทัดที่สองห้อยท้าย
    ในตารางสรุป ซึ่งอ่านแล้วงง (เจอจริงในผลลัพธ์ของผู้ใช้)
    """
    db = make_db()
    seed_jobs(db, 5)
    _fail_jobs(db, [
        "vina ใช้เวลาเกินกำหนด (900 วินาที) — ถูกหยุดการทำงาน\n"
        "อาจเกิดจาก box ใหญ่เกินไปหรือโมเลกุลมีพันธะหมุนได้มากผิดปกติ",
        "vina ใช้เวลาเกินกำหนด (900 วินาที) — ถูกหยุดการทำงาน\n"
        "อาจเกิดจาก box ใหญ่เกินไป",
    ])
    reasons = db.failure_reasons()
    assert len(reasons) == 1
    key = reasons[0][0]
    assert "\n" not in key
    assert "อาจเกิด" not in key, "เศษบรรทัดที่สองไม่ควรติดมา"


# ===========================================================================
# เลือกจองเฉพาะงานของสารกลุ่มหนึ่ง (claim_job(source=...))
# ===========================================================================

def _seed_one(db, source: str, receptor_id: int, tag: str) -> int:
    """สร้างโมเลกุล 1 ตัวที่ติดป้าย source ที่กำหนด คืน job_id"""
    mol = db.add_molecule(smiles="CCO", inchikey=tag + "-AAAAAAAAAA-N",
                          source=source)
    st = db.add_structure(molecule_id=mol, protonation_state="s0",
                          smiles="CCO", inchikey=tag + "-AAAAAAAAAA-N")
    job_id, _ = db.enqueue_job(structure_id=st, receptor_id=receptor_id,
                               exhaustiveness=8, seed=42, vina_version="1.2.7")
    return job_id


def test_claim_job_can_be_limited_to_one_source(make_db):
    """
    🔴 ต้องเลือก dock เฉพาะสารกลุ่มที่ต้องการก่อนได้

    เคสจริง: คิวมีงานค้าง 4,065 ชิ้น งานที่ขั้นตอน evaluate ต้องใช้มีแค่ 117 ชิ้น
    แต่ดันอยู่ "ท้ายคิว" เพราะ id สูงกว่า การรัน dock เฉย ๆ จะไล่จาก id น้อยไปมาก
    คือทำงานอีก 3,948 ชิ้น (~11 ชั่วโมงบนสองเครื่อง) ก่อนจะถึงงานที่ต้องใช้จริง

    ถ้าไม่มีตัวกรองนี้ ทางเลือกเดียวคือรอทั้งคิว หรือลบงานที่เหลือทิ้ง
    ซึ่งทั้งสองทางแย่กว่าการเลือกทำก่อน
    """
    db = make_db()
    rec = seed_receptor(db)
    _early = _seed_one(db, "legacy_import", rec, "AAAAAAAAAAAAAA")   # id น้อยกว่า
    wanted = _seed_one(db, "validation", rec, "BBBBBBBBBBBBBB")      # id มากกว่า

    job = db.claim_job(source="validation")
    assert job is not None, "ต้องหางานของกลุ่มนี้เจอ แม้ id จะอยู่ท้ายคิว"
    assert job["id"] == wanted, "ต้องข้ามงานกลุ่มอื่นที่ id น้อยกว่าไป"


def test_claim_job_with_source_returns_none_when_that_group_is_done(make_db):
    """หมดงานของกลุ่มนั้นแล้วต้องคืน None ไม่ใช่ไปหยิบงานกลุ่มอื่นมาแทน"""
    db = make_db()
    rec = seed_receptor(db)
    _seed_one(db, "legacy_import", rec, "CCCCCCCCCCCCCC")
    only = _seed_one(db, "validation", rec, "DDDDDDDDDDDDDD")

    assert db.claim_job(source="validation")["id"] == only
    assert db.claim_job(source="validation") is None, \
        "ต้องไม่หลุดไปหยิบงานของ legacy_import มาทำ"


def test_claim_job_without_source_still_takes_everything(make_db):
    """ไม่ใส่ตัวกรอง = พฤติกรรมเดิม ไล่ตาม id จากน้อยไปมาก"""
    db = make_db()
    rec = seed_receptor(db)
    first = _seed_one(db, "legacy_import", rec, "EEEEEEEEEEEEEE")
    _second = _seed_one(db, "validation", rec, "FFFFFFFFFFFFFF")

    assert db.claim_job()["id"] == first


def test_source_filter_combines_with_shard(make_db):
    """ตัวกรอง source ต้องใช้ร่วมกับการแบ่ง shard ได้ ไม่ใช่เลือกได้อย่างเดียว"""
    db = make_db()
    rec = seed_receptor(db)
    ids = [_seed_one(db, "validation", rec, "G{:013d}".format(i)) for i in range(6)]

    seen = []
    while (job := db.claim_job(shard=0, of=2, source="validation")) is not None:
        seen.append(job["id"])
    assert seen, "ต้องได้งานบ้าง"
    assert all(i % 2 == 0 for i in seen), "ต้องได้เฉพาะงานของ shard 0"
    assert set(seen) <= set(ids)


# ===========================================================================
# คืนงานเข้าคิวโดยไม่นับเป็นการลอง
# ===========================================================================

def _one_job(db) -> int:
    rec = seed_receptor(db)
    mol = db.add_molecule(smiles="CCO", inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N")
    st = db.add_structure(mol, "pH7.4_s0", "CCO", "AAAAAAAAAAAAAA-BBBBBBBBBB-N")
    job_id, _ = db.enqueue_job(structure_id=st, receptor_id=rec,
                               exhaustiveness=8, seed=42, vina_version="1.2.7")
    return job_id


def test_release_job_puts_it_back_without_counting_an_attempt(make_db):
    """
    🔴 เครื่องหลับระหว่างรัน ต้องไม่กินโควตาการลอง

    ถ้านับเป็นการลอง เครื่องที่หลับสามคืนติดกันจะทำให้งานที่ไม่มีปัญหาอะไร
    ถูกตีตราว่าล้มเหลวถาวร แล้วไม่มีใครรู้ว่าเสียผลไปเพราะอะไร
    """
    db = make_db()
    job_id = _one_job(db)

    claimed = db.claim_job()
    assert claimed is not None and claimed["attempts"] == 1

    db.release_job(job_id, "เครื่องหลับ")

    row = db.conn.execute(
        "SELECT status, attempts, last_error FROM jobs WHERE id = ?",
        (job_id,)).fetchone()
    assert row["status"] == "pending"
    assert row["attempts"] == 0, "ยังนับเป็นการลองอยู่"
    assert "หลับ" in (row["last_error"] or "")


def test_release_job_never_makes_attempts_negative(make_db):
    db = make_db()
    job_id = _one_job(db)

    db.release_job(job_id, "ยังไม่เคยลอง")
    row = db.conn.execute(
        "SELECT attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()
    assert row["attempts"] == 0


# ===========================================================================
# แบ่งงานข้ามเครื่องด้วย selected_by
# ===========================================================================

def test_claim_job_can_filter_by_selected_by(make_db):
    """
    🔴 แบ่งงานข้ามเครื่องโดยไม่ให้ซ้อนกัน

    เคสจริง 5 ธ.ค. 2569: คิวมีงานสองชุดที่เข้ามาคนละเหตุผล

        dude            995 งาน
        seed_variance   784 งาน  (อยู่ใน source สองกลุ่ม)

    สองเครื่องต้องแบ่งกันทำโดยไม่ชน การแบ่งด้วย shard ใช้ไม่ได้เพราะ
    ต้องตกลงค่า of ให้ตรงกันทั้งสองเครื่อง ซึ่งเครื่องหนึ่งเริ่มรันไปแล้ว
    ส่วนการแบ่งด้วย source ก็ไม่ตรง เพราะ seed_variance คร่อม source
    สองกลุ่ม (legacy_import กับ reference_ligand)

    selected_by บอกตรง ๆ ว่างานชิ้นนี้ถูกเข้าคิวมาด้วยเหตุผลอะไร
    จึงเป็นแกนที่ตรงกับวิธีที่คนแบ่งงานกันจริง
    """
    db = make_db()
    rec = seed_receptor(db)
    ids = {}
    for i, tag in enumerate(("dude", "seed_variance")):
        mol = db.add_molecule(smiles="CC" * (i + 1),
                              inchikey="KEY{:011d}-X-N".format(i))
        st = db.add_structure(mol, "pH7.4_s0", "CC" * (i + 1),
                              "KEY{:011d}-X-N".format(i))
        ids[tag], _ = db.enqueue_job(
            structure_id=st, receptor_id=rec, exhaustiveness=8,
            seed=42, vina_version="1.2.7", selected_by=tag)

    got = db.claim_job(selected_by="dude")
    assert got is not None and got["id"] == ids["dude"]

    again = db.claim_job(selected_by="dude")
    assert again is None, "มีงาน dude แค่ชิ้นเดียว ต้องไม่หยิบของกลุ่มอื่นมา"

    other = db.claim_job(selected_by="seed_variance")
    assert other is not None and other["id"] == ids["seed_variance"]


def test_selected_by_and_shard_work_together(make_db):
    db = make_db()
    rec = seed_receptor(db)
    for i in range(6):
        key = "AAA{:011d}-X-N".format(i)
        mol = db.add_molecule(smiles="C" * (i + 2), inchikey=key)
        st = db.add_structure(mol, "pH7.4_s0", "C" * (i + 2), key)
        db.enqueue_job(structure_id=st, receptor_id=rec, exhaustiveness=8,
                       seed=42, vina_version="1.2.7", selected_by="dude")

    seen = []
    while True:
        job = db.claim_job(shard=0, of=2, selected_by="dude")
        if job is None:
            break
        seen.append(job["id"])
    assert seen and all(i % 2 == 0 for i in seen)
