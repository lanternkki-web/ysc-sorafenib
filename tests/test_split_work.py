# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/split_work.py — วางแผนแบ่งงาน docking ข้ามเครื่อง

ทำไมต้องมีเครื่องมือนี้
---------------------------------------------------------------------------
การแบ่งงานสองเครื่องมีรายละเอียดที่พลาดง่ายหลายจุด: เลข shard ต้องไม่ซ้ำกัน
ต้องครบทุกช่อง และต้องรู้ว่าแต่ละเครื่องจะได้งานกี่ชิ้นจริง ๆ

และที่สำคัญกว่านั้น **เครื่องสองเครื่องมักเร็วไม่เท่ากัน** ถ้าแบ่งครึ่ง-ครึ่ง
ตายตัว เครื่องเร็วจะเสร็จก่อนแล้วนั่งว่าง ส่วนเครื่องช้ากลายเป็นคอขวด
เวลารวมจึงเท่ากับเวลาของเครื่องช้า ไม่ใช่ครึ่งหนึ่งของเวลาเดิม
"""

from __future__ import annotations

import pytest

from src.split_work import plan_split


# ===========================================================================
# 1. แบ่งเท่ากัน
# ===========================================================================

def test_two_machines_split_in_half():
    """สองเครื่องเร็วเท่ากัน ได้คนละหนึ่ง shard จากสอง"""
    plans = plan_split(n_machines=2)

    assert [p.of for p in plans] == [2, 2]
    assert [p.shards for p in plans] == [[0], [1]]


def test_three_machines_each_get_one_shard():
    plans = plan_split(n_machines=3)
    assert [p.shards for p in plans] == [[0], [1], [2]]
    assert all(p.of == 3 for p in plans)


# ===========================================================================
# 2. แบ่งตามความเร็วที่ต่างกัน
# ===========================================================================

def test_faster_machine_takes_more_shards():
    """
    เครื่องที่เร็วกว่าสองเท่าต้องได้งานสองเท่า

    ถ้าแบ่งครึ่ง-ครึ่งทั้งที่เครื่องหนึ่งเร็วกว่า เครื่องเร็วจะเสร็จก่อน
    แล้วนั่งว่างรอ เวลารวมจึงเท่ากับเวลาของเครื่องช้า
    การแบ่งตามความเร็วทำให้ทั้งสองเครื่องเสร็จพร้อมกัน
    """
    plans = plan_split(n_machines=2, weights=[1, 2])

    assert all(p.of == 3 for p in plans), "น้ำหนักรวม 1+2 = 3 ช่อง"
    assert plans[0].shards == [0]
    assert plans[1].shards == [1, 2]


def test_weights_can_come_from_measured_speed():
    """
    รับความเร็วที่วัดได้จริง (งาน/ชม.) แล้วแปลงเป็นน้ำหนักให้เอง

    ตัวเลขจาก benchmark เป็นทศนิยม ต้องปัดเป็นจำนวน shard ที่เป็นจำนวนเต็ม
    โดยยังคงสัดส่วนไว้ให้ใกล้เคียงที่สุด
    """
    plans = plan_split(n_machines=2, jobs_per_hour=[94.0, 188.0])

    assert plans[0].shards == [0]
    assert plans[1].shards == [1, 2]


def test_similar_speeds_stay_an_even_split():
    """ความเร็วต่างกันเล็กน้อยไม่ควรทำให้การแบ่งซับซ้อนโดยไม่จำเป็น"""
    plans = plan_split(n_machines=2, jobs_per_hour=[94.0, 100.0])
    assert [p.shards for p in plans] == [[0], [1]]


# ===========================================================================
# 3. คุณสมบัติที่ห้ามพัง
# ===========================================================================

@pytest.mark.parametrize("weights", [[1, 1], [1, 2], [2, 3], [1, 1, 1], [1, 2, 4]])
def test_every_shard_is_assigned_exactly_once(weights):
    """
    ทุกช่องต้องมีเจ้าของพอดีหนึ่งเครื่อง

    ถ้ามีช่องตกหล่น งานบางส่วนจะไม่มีใครทำและไม่มีอะไรฟ้อง
    ถ้ามีช่องซ้ำ สองเครื่องจะ dock งานเดียวกัน เปลืองเวลาเครื่องฟรี
    """
    plans = plan_split(n_machines=len(weights), weights=weights)

    of = plans[0].of
    assigned = [s for p in plans for s in p.shards]
    assert sorted(assigned) == list(range(of))


def test_estimated_hours_use_each_machine_own_speed():
    """
    เวลาที่ประมาณต้องคิดจากความเร็วของเครื่องนั้นเอง ไม่ใช่ค่าเฉลี่ย

    ถ้าใช้ค่าเฉลี่ย เครื่องช้าจะดูเหมือนเสร็จเร็วกว่าความจริง
    แล้วผู้ใช้จะวางแผนเวลาผิด
    """
    plans = plan_split(n_machines=2, jobs_per_hour=[100.0, 100.0],
                       n_pending=1000)

    for p in plans:
        assert p.n_jobs == 500
        assert p.hours == pytest.approx(5.0)


def test_job_counts_add_up_to_the_total():
    """จำนวนงานที่แบ่งให้ทุกเครื่องรวมกันต้องเท่ากับงานทั้งหมด"""
    plans = plan_split(n_machines=2, weights=[1, 2], n_pending=1331)
    assert sum(p.n_jobs for p in plans) == 1331


# ===========================================================================
# 4. ปฏิเสธข้อมูลที่ใช้ไม่ได้
# ===========================================================================

@pytest.mark.parametrize("n", [0, -1])
def test_needs_at_least_one_machine(n):
    with pytest.raises(ValueError, match="เครื่อง"):
        plan_split(n_machines=n)


def test_weight_count_must_match_machine_count():
    """น้ำหนักไม่ครบทุกเครื่อง = ตั้งใจผิด ต้องบอกให้ชัด"""
    with pytest.raises(ValueError, match="น้ำหนัก"):
        plan_split(n_machines=3, weights=[1, 2])


@pytest.mark.parametrize("weights", [[0, 1], [-1, 2]])
def test_weights_must_be_positive(weights):
    """เครื่องที่ได้น้ำหนัก 0 จะไม่ได้งานเลย ซึ่งไม่ใช่การแบ่งงาน"""
    with pytest.raises(ValueError, match="น้ำหนัก"):
        plan_split(n_machines=2, weights=weights)


# ===========================================================================
# 5. คำสั่งวางแผนต้องไม่สร้างอะไรทิ้งไว้
# ===========================================================================

def test_planning_never_creates_a_database(tmp_path, base_config, monkeypatch, capsys):
    """
    คำสั่งที่แค่ "วางแผน" ต้องไม่สร้างไฟล์ฐานข้อมูลขึ้นมา

    Database.init_schema() สร้างไฟล์ให้เองถ้ายังไม่มี คำสั่งที่เปิดฐานข้อมูล
    เพียงเพื่อ "นับงานที่รออยู่" จึงทิ้งไฟล์เปล่าไว้เป็นผลข้างเคียง

    ทำไมเรื่องนี้ร้ายแรงกว่าที่เห็น
    ------------------------------------------------------------------
    ไฟล์เปล่าที่เกิดขึ้นเองจะถูก `git add -A` กวาดไปด้วย แล้วตอนอีกเครื่อง
    pull ไฟล์เปล่านั้นจะไป "ทับ" ฐานข้อมูลจริงที่มีผลการคำนวณหลายร้อยชั่วโมง

    เกิดขึ้นจริงแล้วเมื่อ 2026-11-24 — git ปฏิเสธ merge ไว้ทันจึงไม่เสียข้อมูล
    """
    import copy

    import yaml

    from src.split_work import main

    cfg = copy.deepcopy(base_config)
    db_path = tmp_path / "db" / "ysc.sqlite"
    cfg["paths"]["database"] = str(db_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    assert main(["--config", str(cfg_path), "--machines", "2"]) == 0
    capsys.readouterr()

    assert not db_path.exists(), "คำสั่งวางแผนต้องไม่สร้างไฟล์ฐานข้อมูล"


# ===========================================================================
# 6. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_split_work_step():
    from src.cli import STEPS
    assert "split-work" in {name for name, _module, _desc in STEPS}
