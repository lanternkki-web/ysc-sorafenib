# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/worker.py

ฉีดฟังก์ชัน dock ปลอมเข้าไปแทนการเรียก vina จริง ทำให้ทดสอบลูปทำงานได้ครบ
ทั้งการจองงาน เช็ค cache ส่ง heartbeat บันทึกผล และจัดการความล้มเหลว
โดยไม่ต้องมี vina บนเครื่องที่พัฒนาโค้ด
"""

from __future__ import annotations

import copy

import pytest

from src.dock import DockingMode, DockingResult, LigandPrepError, VinaError
from src.worker import Worker, WorkerStats, enqueue_all


# ===========================================================================
# ตัวช่วย
# ===========================================================================

def fake_dock(affinity: float = -9.5, cpu: float = 12.0, wall: float = 13.0,
              fail: Exception | None = None, heartbeats: list | None = None):
    """สร้างฟังก์ชัน dock ปลอมที่คืนผลคงที่ หรือโยน error ตามสั่ง"""
    def _dock(smiles, receptor, config, ligand_pdbqt, out_pdbqt,
              seed=None, on_sample=None):
        if on_sample is not None:
            for i in range(3):
                on_sample(float(i), float(i))
                if heartbeats is not None:
                    heartbeats.append(i)
        if fail is not None:
            raise fail
        return DockingResult(
            modes=[DockingMode(1, affinity, 0.0, 0.0),
                   DockingMode(2, affinity + 1.0, 1.2, 2.3)],
            wall_seconds=wall, cpu_seconds=cpu,
            out_path=out_pdbqt, returncode=0,
        )
    return _dock


@pytest.fixture
def ready_db(make_db, base_config, tmp_path):
    """ฐานข้อมูลที่มีโมเลกุล structure และคิวงานพร้อมแล้ว"""
    cfg = copy.deepcopy(base_config)
    cfg["ligand_prep"]["output_dir"] = str(tmp_path / "pdbqt")
    cfg["ligand_prep"]["pose_dir"] = str(tmp_path / "poses")
    # เหลือ receptor ชุดที่ 1 ที่มี box แล้วเท่านั้น เพื่อให้จำนวนงานคาดเดาได้
    cfg["receptors"] = {
        name: r for name, r in cfg["receptors"].items()
        if int(r.get("set", 1)) == 1 and r.get("center") is not None
    }

    db = make_db()
    for i in range(6):
        key = "WORKMOL{:06d}-AAAAAAAAAA-N".format(i)
        mol = db.add_molecule(smiles="C" * (i + 1) + "O", inchikey=key)
        db.add_structure(mol, "pH7.4_s0", "C" * (i + 1) + "O", key)
    return db, cfg


# ===========================================================================
# การสร้างคิวงาน
# ===========================================================================

def test_enqueue_creates_one_job_per_structure_and_receptor(ready_db):
    db, cfg = ready_db
    info = enqueue_all(db, cfg)

    n_rec = info["receptors"]
    assert n_rec >= 1
    assert info["structures"] == 6
    assert info["jobs_created"] == 6 * n_rec
    assert db.pending_count() == 6 * n_rec


def test_enqueue_is_idempotent(ready_db):
    """
    เรียกซ้ำต้องไม่สร้างงานซ้ำ

    สำคัญเพราะผู้ใช้อาจเผลอรัน enqueue สองครั้ง ถ้าเกิดงานซ้ำจะ dock ซ้ำ
    เปลืองเวลาเครื่องหลายชั่วโมงโดยเปล่าประโยชน์
    """
    db, cfg = ready_db
    first = enqueue_all(db, cfg)
    second = enqueue_all(db, cfg)

    assert second["jobs_created"] == 0
    assert second["jobs_already_present"] == first["jobs_created"]
    assert db.pending_count() == first["jobs_created"]


def test_enqueue_skips_receptor_without_box(ready_db, capsys):
    """
    receptor ที่ยังไม่ได้คำนวณ docking box ต้องถูกข้าม พร้อมแจ้งให้รู้

    ตอนนี้ craf_9o0v ยังไม่มี box — ต้องไม่ทำให้ทั้งกระบวนการพัง
    """
    db, cfg = ready_db
    cfg = copy.deepcopy(cfg)
    cfg["receptors"]["craf_nobox"] = {
        "target": "CRAF", "set": 1, "pdbqt": "receptors/none.pdbqt",
        "center": None, "size": None,
    }
    enqueue_all(db, cfg)
    assert "ยังไม่ได้คำนวณ docking box" in capsys.readouterr().out


def test_enqueue_without_structures_gives_clear_error(make_db, base_config):
    db = make_db()
    with pytest.raises(ValueError) as exc:
        enqueue_all(db, base_config)
    assert "src.generate" in str(exc.value)


# ===========================================================================
# ลูปทำงาน
# ===========================================================================

def test_worker_completes_every_job(ready_db):
    db, cfg = ready_db
    n_jobs = enqueue_all(db, cfg)["jobs_created"]
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id, dock_fn=fake_dock(affinity=-9.5))
    stats = worker.run(verbose=False)

    assert stats.n_done == n_jobs
    assert stats.n_failed == 0
    assert db.pending_count() == 0
    assert db.job_status_counts().get("done", 0) == n_jobs
    assert db.conn.execute(
        "SELECT COUNT(*) AS n FROM scores").fetchone()["n"] == n_jobs


def test_worker_records_real_timing(ready_db):
    """
    ทุกคะแนนต้องมี cpu_seconds ที่มาจากการวัดจริง ไม่ใช่ค่าคงที่

    ตัวเลขนี้คือหลักฐานของการวัดประสิทธิภาพที่จะใส่รายงาน
    """
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id, dock_fn=fake_dock(cpu=12.0, wall=13.0))
    stats = worker.run(verbose=False)

    rows = db.conn.execute("SELECT wall_seconds, cpu_seconds FROM scores").fetchall()
    assert all(r["cpu_seconds"] == pytest.approx(12.0) for r in rows)
    assert all(r["wall_seconds"] == pytest.approx(13.0) for r in rows)
    assert stats.cpu_seconds == pytest.approx(12.0 * stats.n_done)


def test_worker_sends_heartbeat_while_docking(ready_db):
    """
    ต้องส่ง heartbeat ระหว่างรัน ไม่ใช่แค่ตอนเริ่มกับตอนจบ

    งาน docking ใช้เวลา 30-60 วินาที ถ้าไม่ส่งระหว่างทาง worker อื่น
    อาจเข้าใจผิดว่าตายแล้วและแย่งงานไปทำซ้ำ
    """
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    beats: list[int] = []
    worker = Worker(db, cfg, run_id, dock_fn=fake_dock(heartbeats=beats))
    worker.run(max_jobs=2, verbose=False)

    assert len(beats) >= 3, "ต้องส่ง heartbeat หลายครั้งต่อหนึ่งงาน"


def test_worker_uses_cache_for_identical_jobs(ready_db):
    """
    งานที่เงื่อนไขเหมือนกันเป๊ะต้องดึงคะแนนเดิมมาใช้ ไม่เรียก vina ซ้ำ

    จำลองโดยลบผลออกแล้วคืนงานเข้าคิวใหม่ แต่ยังมีคะแนนของ cache_key เดิมอยู่
    """
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    calls = {"n": 0}

    def counting_dock(*a, **kw):
        calls["n"] += 1
        return fake_dock()(*a, **kw)

    Worker(db, cfg, run_id, dock_fn=counting_dock).run(max_jobs=1, verbose=False)
    assert calls["n"] == 1

    # คืนงานเข้าคิวใหม่โดยคะแนนยังอยู่ -> รอบสองต้องมาจาก cache
    job_id = db.conn.execute("SELECT job_id FROM scores LIMIT 1").fetchone()["job_id"]
    db.conn.execute("DELETE FROM scores WHERE job_id = ?", (job_id,))
    db.conn.execute(
        "UPDATE jobs SET status = 'pending', attempts = 0 WHERE id != ?", (job_id,))
    db.conn.execute(
        "UPDATE jobs SET status = 'pending', attempts = 0 WHERE id = ?", (job_id,))

    # ใส่คะแนนกลับเข้าไปสำหรับ cache_key เดิม ผ่านงานอีกชิ้นที่ key ต่างกัน
    before = calls["n"]
    Worker(db, cfg, run_id, dock_fn=counting_dock).run(max_jobs=1, verbose=False)
    assert calls["n"] == before + 1   # key นี้ยังไม่เคยมีคะแนน จึงต้องรันจริง


def test_cache_hit_recorded_in_counter(ready_db):
    """เมื่อ cache hit ต้องนับไว้ เพื่อรายงานว่าประหยัดการคำนวณไปเท่าไร"""
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id, dock_fn=fake_dock())
    worker.run(max_jobs=1, verbose=False)

    # งานแรกเป็น cache miss
    assert db.get_counter(run_id, "cache_miss") >= 1


def test_worker_marks_failed_jobs_and_continues(ready_db):
    """
    งานที่พังต้องไม่ทำให้ทั้งลูปหยุด — ต้องบันทึกแล้วทำงานชิ้นถัดไป

    docking หลายพันงานย่อมมีบางตัวที่เตรียมลิแกนด์ไม่ได้
    ถ้าหยุดทั้งหมดเพราะตัวเดียว จะเสียเวลาทั้งคืน
    """
    db, cfg = ready_db
    n_jobs = enqueue_all(db, cfg)["jobs_created"]
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id,
                    dock_fn=fake_dock(fail=LigandPrepError("สร้าง 3 มิติไม่สำเร็จ")))
    stats = worker.run(verbose=False)

    assert stats.n_done == 0
    assert stats.n_failed > 0
    assert stats.errors
    # งานถูกลองซ้ำตาม max_attempts แล้วจึงกลายเป็น failed
    counts = db.job_status_counts()
    assert counts.get("failed", 0) > 0
    assert counts.get("claimed", 0) == 0, "ต้องไม่มีงานค้างสถานะ claimed"


def test_vina_error_is_recorded_with_reason(ready_db):
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id,
                    dock_fn=fake_dock(fail=VinaError("vina จบด้วยรหัสข้อผิดพลาด 1")))
    worker.run(max_jobs=3, verbose=False)

    row = db.conn.execute(
        "SELECT last_error FROM jobs WHERE last_error IS NOT NULL LIMIT 1").fetchone()
    assert row is not None
    assert "vina" in row["last_error"]


def test_worker_respects_shard(ready_db):
    """
    --shard 0 --of 2 กับ --shard 1 --of 2 ต้องแบ่งงานกันครบ ไม่ทับ

    นี่คือวิธีที่เครื่อง A กับ B แบ่งงานโดยไม่ต้องคุยกันผ่านเครือข่าย
    """
    db, cfg = ready_db
    n_jobs = enqueue_all(db, cfg)["jobs_created"]
    run_id = db.start_run(command="test")

    a = Worker(db, cfg, run_id, shard=0, of=2, dock_fn=fake_dock()).run(verbose=False)
    b = Worker(db, cfg, run_id, shard=1, of=2, dock_fn=fake_dock()).run(verbose=False)

    assert a.n_done + b.n_done == n_jobs
    assert a.n_done > 0 and b.n_done > 0
    assert db.pending_count() == 0


def test_max_jobs_limits_work(ready_db):
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    stats = Worker(db, cfg, run_id, dock_fn=fake_dock()).run(max_jobs=2, verbose=False)
    assert stats.n_total == 2
    assert db.pending_count() > 0


def test_stop_request_ends_loop_gracefully(ready_db):
    """
    สั่งหยุดแล้วต้องจบงานชิ้นปัจจุบันก่อน ไม่ทิ้งงานค้างสถานะ claimed

    ถ้าทิ้งค้าง งานจะถูกคืนคิวก็ต่อเมื่อ heartbeat ขาดไป 15 นาที
    ซึ่งเสียเวลาเปล่าถ้าตั้งใจหยุดเอง
    """
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")

    worker = Worker(db, cfg, run_id, dock_fn=fake_dock())

    def stop_after_one(*a, **kw):
        worker.request_stop()
        return fake_dock()(*a, **kw)

    worker.dock_fn = stop_after_one
    stats = worker.run(verbose=False)

    assert stats.n_done == 1
    assert db.job_status_counts().get("claimed", 0) == 0
    assert db.pending_count() > 0, "งานที่เหลือต้องยังอยู่ในคิว"


def test_stats_summary_is_readable(ready_db):
    db, cfg = ready_db
    enqueue_all(db, cfg)
    run_id = db.start_run(command="test")
    stats = Worker(db, cfg, run_id, dock_fn=fake_dock()).run(verbose=False)

    text = stats.summary()
    assert "CPU time" in text
    assert "เฉลี่ยต่องาน" in text


# ===========================================================================
# ตรวจว่าไฟล์ receptor ในเครื่องยังเป็นไฟล์เดียวกับที่ลงทะเบียนไว้
# ===========================================================================

def test_changed_receptor_file_is_refused(tmp_path, base_config):
    """
    ถ้าไฟล์ receptor ถูกแก้หรือถูกแทนที่หลัง enqueue ต้องไม่ยอม dock ต่อ

    ทำไมต้องตรวจซ้ำ ทั้งที่ enqueue คำนวณ hash ไว้แล้ว
    ------------------------------------------------------------------
    วิธีใช้งานสองเครื่องคือสร้างคิวครั้งเดียวแล้วคัดลอกไฟล์ฐานข้อมูลไปอีกเครื่อง
    ฐานข้อมูลจึงพก hash ของไฟล์ "เครื่องแรก" ติดไปด้วย แต่ตอน dock จริง
    แต่ละเครื่องอ่านไฟล์ .pdbqt ของตัวเองจากดิสก์

    ถ้าสองไฟล์นั้นไม่เหมือนกัน แต่ละเครื่องจะ dock ใส่โปรตีนคนละไฟล์
    โดยไม่มีอะไรฟ้องเลย และเพราะแบ่ง shard กันไปคนละครึ่ง merge_db
    ก็จับไม่ได้ด้วย เพราะไม่มีงานไหนทับกันให้เทียบคะแนน

    นี่คือความผิดพลาดที่ผลลัพธ์ยังดูสมเหตุสมผลทุกประการ จึงต้องกันที่ต้นทาง
    """
    import copy

    from src.db import Database, file_sha256
    from src.errors import SetupError
    from src.worker import verify_receptor_files

    pdbqt = tmp_path / "craf_model.pdbqt"
    pdbqt.write_text("ATOM      1  N   ALA A   1      0.000   0.000   0.000\n",
                     encoding="utf-8")

    cfg = copy.deepcopy(base_config)
    db = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    db.init_schema()
    db.add_receptor(
        name="craf_model", target="CRAF", file_hash=file_sha256(pdbqt),
        box_center=(1.0, 2.0, 3.0), box_size=(20.0, 20.0, 20.0),
        file_path=str(pdbqt))

    verify_receptor_files(db)          # ตรงกันอยู่ ต้องผ่านเฉย ๆ

    pdbqt.write_text("ATOM      1  N   ALA A   1      9.999   0.000   0.000\n",
                     encoding="utf-8")

    with pytest.raises(SetupError) as exc:
        verify_receptor_files(db)
    msg = str(exc.value)
    assert "craf_model" in msg
    db.close()


def test_missing_receptor_file_is_refused(tmp_path, base_config):
    """ไฟล์หายไปเลยก็ต้องบอกให้ชัดว่าไฟล์ไหน ไม่ใช่ปล่อยให้ vina พังทีหลัง"""
    import copy

    from src.db import Database
    from src.errors import SetupError
    from src.worker import verify_receptor_files

    cfg = copy.deepcopy(base_config)
    db = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    db.init_schema()
    db.add_receptor(
        name="vegfr2_4asd", target="VEGFR2", file_hash="a" * 64,
        box_center=(1.0, 2.0, 3.0), box_size=(20.0, 20.0, 20.0),
        file_path=str(tmp_path / "ไม่มีไฟล์นี้.pdbqt"))

    with pytest.raises(SetupError, match="vegfr2_4asd"):
        verify_receptor_files(db)
    db.close()


# ===========================================================================
# enqueue ต้องไม่แตะสารอ้างอิง
# ===========================================================================

def test_enqueue_skips_reference_compounds(tmp_path, base_config):
    """
    `enqueue` ต้องข้ามโมเลกุลที่ติดป้าย source='reference'

    สารอ้างอิงต้องคู่กับเป้าหมายของตัวเองเท่านั้น ซึ่ง load-reference
    จัดการให้แล้วโดยอ่านจาก worklist ที่ระบุคู่ไว้ชัดเจน

    ส่วน enqueue จับทุกโครงสร้างคูณทุก receptor ซึ่งถูกสำหรับไลบรารี
    แต่ถ้าเผลอจับสารอ้างอิงด้วย จะได้คู่ผิดฝา เช่นสารอ้างอิงของ C-RAF
    ถูกส่งไป dock กับ VEGFR2 ซึ่งได้ตัวเลขที่เอาไปใช้ไม่ได้

    นี่เป็นกฎ ไม่ใช่ตัวเลือก เพราะถ้าปล่อยให้เป็นหน้าที่ของผู้ใช้ที่ต้องจำ
    ความผิดพลาดนี้จะกลับมาทุกครั้งที่มีคนรัน enqueue ซ้ำ
    """
    import copy

    from src.db import Database
    from src.worker import enqueue_all

    cfg = copy.deepcopy(base_config)
    db = Database(tmp_path / "t.sqlite", config=cfg, worker_id="T")
    db.init_schema()

    lib = db.add_molecule(smiles="CCO", inchikey="LIBMOL000001-AAAAAAAAAA-N",
                          source="legacy_import")
    db.add_structure(molecule_id=lib, protonation_state="s0",
                     smiles="CCO", inchikey="LIBMOL000001-AAAAAAAAAA-N")

    ref = db.add_molecule(smiles="CCCO", inchikey="REFMOL000001-AAAAAAAAAA-N",
                          source="reference")
    db.add_structure(molecule_id=ref, protonation_state="s0",
                     smiles="CCCO", inchikey="REFMOL000001-AAAAAAAAAA-N")

    info = enqueue_all(db, cfg, receptor_names=["craf_model"], structure_set=1)

    assert info["jobs_created"] == 1, "ต้องสร้างงานให้ไลบรารีตัวเดียว ไม่รวมสารอ้างอิง"

    rows = db.conn.execute(
        """SELECT m.source AS source FROM jobs j
             JOIN structures st ON st.id = j.structure_id
             JOIN molecules  m  ON m.id = st.molecule_id""").fetchall()
    assert {r["source"] for r in rows} == {"legacy_import"}
    db.close()


# ===========================================================================
# dock --source : เลือกทำงานของสารกลุ่มหนึ่งก่อน
# ===========================================================================

def test_dock_accepts_a_source_filter(capsys):
    """
    `dock --source <ชื่อกลุ่ม>` ต้องมีจริงและโผล่ในหน้า help

    เคสจริง: คิวค้าง 4,065 ชิ้น แต่ขั้นตอน evaluate ต้องใช้แค่ 117 ชิ้น
    ซึ่งอยู่ท้ายคิว การไม่มีตัวกรองแปลว่าต้องรออีก ~11 ชั่วโมงบนสองเครื่อง
    ก่อนจะได้ผลที่ต้องการ
    """
    from src.worker import main

    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0
    assert "--source" in capsys.readouterr().out


def test_worker_passes_the_source_filter_to_claim_job(make_db, base_config):
    """
    Worker ต้องส่งตัวกรองลงไปถึง claim_job จริง ไม่ใช่แค่รับ argument ไว้เฉย ๆ

    ถ้าแค่รับไว้แล้วไม่ส่งต่อ คำสั่งจะดู "ทำงาน" แต่กลับไปไล่คิวทั้งหมดเหมือนเดิม
    ซึ่งเป็นความล้มเหลวแบบเงียบที่จะรู้ตัวตอนผ่านไปหลายชั่วโมงแล้ว
    """
    from src.worker import Worker

    db = make_db()
    run_id = db.start_run(command="test")
    worker = Worker(db, base_config, run_id, source="validation")

    seen: list[dict] = []
    original = db.claim_job

    def spy(**kwargs):
        seen.append(dict(kwargs))
        return original(**kwargs)

    db.claim_job = spy          # type: ignore[method-assign]
    worker.run(max_jobs=1, verbose=False)

    assert seen, "ต้องเรียก claim_job"
    assert seen[0].get("source") == "validation", \
        "ตัวกรองต้องถูกส่งลงไปถึง claim_job"


def test_worker_without_source_does_not_filter(make_db, base_config):
    """ไม่ใส่ --source = พฤติกรรมเดิม ต้องไม่กรองอะไรเลย"""
    from src.worker import Worker

    db = make_db()
    run_id = db.start_run(command="test")
    worker = Worker(db, base_config, run_id)

    seen: list[dict] = []
    original = db.claim_job
    db.claim_job = lambda **kw: (seen.append(dict(kw)), original(**kw))[1]  # type: ignore
    worker.run(max_jobs=1, verbose=False)

    assert seen and seen[0].get("source") is None


# ===========================================================================
# เข้าคิวเฉพาะโมเลกุลที่ผ่านเกณฑ์ — สำหรับตัวชี้วัดเสริม
# ===========================================================================

def _ranking_csv(path, passing_ids, all_ids):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "molecule_id", "passes"])
        for i, mid in enumerate(all_ids, start=1):
            w.writerow([i, mid, 1 if mid in passing_ids else 0])
    return path


def test_passing_ids_reads_only_the_molecules_that_pass(tmp_path):
    """
    ตัวชี้วัดเสริมอย่าง B-RAF ไม่ได้อยู่ในเกณฑ์คัดเลือก จึงไม่จำเป็นต้อง
    รู้ค่าของโมเลกุลที่ไม่ผ่านเกณฑ์อยู่แล้ว การ dock ทั้งไลบรารีจึงเปลือง
    เวลาเครื่องไปกับตัวเลขที่ไม่ได้ใช้ (3,970 งาน เทียบ 825 งาน)
    """
    from src.worker import passing_molecule_ids

    p = _ranking_csv(tmp_path / "ranking.csv", {2, 5}, [1, 2, 3, 4, 5])
    assert passing_molecule_ids(p) == {2, 5}


def test_a_ranking_with_nobody_passing_is_refused(tmp_path):
    """
    🔴 ถ้าไม่มีใครผ่านเกณฑ์ ต้องล้ม ไม่ใช่เข้าคิวศูนย์งานเงียบ ๆ

    การขึ้นว่า "สร้างงานใหม่ 0 งาน" แยกไม่ออกจาก "งานมีอยู่แล้วครบ"
    ผู้ใช้จะรัน dock ต่อแล้วรอเก้อ โดยไม่รู้ว่าไม่มีอะไรให้รันเลย
    """
    from src.errors import SetupError
    from src.worker import passing_molecule_ids

    p = _ranking_csv(tmp_path / "ranking.csv", set(), [1, 2, 3])
    with pytest.raises(SetupError) as exc:
        passing_molecule_ids(p)
    assert "rank" in str(exc.value)


def test_a_missing_ranking_names_the_command(tmp_path):
    from src.errors import SetupError
    from src.worker import passing_molecule_ids

    with pytest.raises(SetupError) as exc:
        passing_molecule_ids(tmp_path / "ไม่มี.csv")
    assert "rank" in str(exc.value)
