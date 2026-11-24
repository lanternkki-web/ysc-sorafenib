# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/benchmark.py

ใช้งานปลอมที่หน่วงเวลาตามที่กำหนด แทนการรัน vina จริง
ทำให้ตรวจตรรกะของการวัดและการเลือกคู่ที่ดีที่สุดได้โดยไม่ต้องรอหลายนาที
"""

from __future__ import annotations

import time

import pytest

from src.benchmark import (
    BenchmarkRow,
    RealDockingJob,
    best_usable,
    candidate_grid,
    cpu_topology,
    format_table,
    run_benchmark,
)


# 🔴 ฟังก์ชันงานต้องนิยามที่ระดับโมดูล ไม่ใช่ซ้อนในเทสต์
# เพราะ ProcessPoolExecutor ต้อง pickle ฟังก์ชันส่งไปยัง process ลูก
# ซึ่ง pickle ฟังก์ชันที่ซ้อนอยู่ข้างในฟังก์ชันอื่นไม่ได้
def _slow_job(job_id: int) -> float:
    time.sleep(0.15)
    return 0.15


def _long_job(job_id: int) -> float:
    """งานที่นานพอจะกลบต้นทุนการเปิด process บน Windows (spawn ~0.3 วินาที)"""
    time.sleep(1.0)
    return 1.0


def _instant_job(job_id: int) -> float:
    return 0.01


# ===========================================================================
# ตารางคู่ที่จะทดสอบ
# ===========================================================================

def test_grid_pairs_multiply_to_thread_count():
    """ทุกคู่ต้องคูณกันแล้วเท่ากับจำนวนเธรดของเครื่องพอดี ตามที่สเปกกำหนด"""
    for threads in [4, 8, 12, 16, 18]:
        for n_proc, n_thread in candidate_grid(threads):
            assert n_proc * n_thread == threads, (threads, n_proc, n_thread)


def test_grid_includes_single_thread_option():
    """
    ต้องมีคู่ที่เธรดต่องาน = 1 เสมอ เพราะเป็นคู่เดียวที่ใช้กับงานจริงได้

    ถ้าตารางไม่มีคู่นี้ เราจะไม่มีตัวเลือกที่ทำซ้ำได้เลย
    """
    for threads in [4, 8, 14, 18]:
        grid = candidate_grid(threads)
        assert any(t == 1 for _, t in grid)
        # และต้องมาก่อน เพราะเป็นคู่ที่เราสนใจจริง
        assert grid[0][1] == 1


def test_grid_for_eight_threads():
    """เครื่อง A มี 8 เธรด -> คู่ที่เป็นไปได้คือตัวหารของ 8"""
    grid = candidate_grid(8)
    assert set(grid) == {(8, 1), (4, 2), (2, 4), (1, 8)}


def test_topology_reports_sane_numbers():
    topo = cpu_topology()
    assert topo["physical_cores"] >= 1
    assert topo["logical_threads"] >= topo["physical_cores"]


# ===========================================================================
# การวัด
# ===========================================================================

def test_benchmark_measures_wall_time_for_each_combination():
    """
    ทุกคู่ที่ทดสอบต้องมีเวลาที่วัดได้จริง และจำนวนงานถูกต้อง

    ไม่ยืนยันว่าคู่ไหนเร็วกว่า เพราะ **นั่นคือสิ่งที่ benchmark มีไว้วัด**
    ไม่ใช่สิ่งที่เรารู้ล่วงหน้า คำตอบต่างกันตามเครื่องและตามความยาวของงาน
    """
    jobs = list(range(4))
    rows = run_benchmark(_slow_job, jobs, grid=[(1, 4), (4, 1)], logical_threads=4)

    assert len(rows) == 2
    for r in rows:
        assert r.wall_seconds > 0
        assert r.n_jobs == 4
        assert r.jobs_per_hour > 0


@pytest.mark.slow
def test_parallel_beats_serial_when_jobs_are_long_enough():
    """
    🔴 การขนานช่วยได้ก็ต่อเมื่องานแต่ละชิ้นนานกว่าต้นทุนการเปิด process

    เทสต์นี้เคยเขียนด้วยงานยาว 0.15 วินาที แล้วผ่านบน Linux แต่ **fail บน Windows**
    เพราะสองระบบสร้าง process คนละวิธี:
      - Linux ใช้ fork   ลูกได้หน่วยความจำแม่มาเลย เกือบฟรี
      - Windows ใช้ spawn ต้องเปิด Python ใหม่ทั้งตัว ~0.3 วินาทีต่อ process

    งาน 0.15 วินาทีจึงถูกต้นทุนการเปิด process กลบจนขนานแล้วช้ากว่าเดิม

    ผลต่อการใช้งานจริง: งาน docking ใช้เวลา 30-60 วินาที ต้นทุนนี้จึงไม่สำคัญ
    แต่ถ้า benchmark ด้วยงานสั้น ๆ จะได้คำแนะนำที่ผิด
    """
    jobs = list(range(4))
    rows = run_benchmark(_long_job, jobs, grid=[(1, 4), (4, 1)], logical_threads=4)

    serial = next(r for r in rows if r.n_processes == 1)
    parallel = next(r for r in rows if r.n_processes == 4)
    assert parallel.wall_seconds < serial.wall_seconds, (
        "งานยาว 1 วินาที x 4 ชิ้น: ขนาน {:.2f} วิ ควรเร็วกว่าเรียงลำดับ {:.2f} วิ"
        .format(parallel.wall_seconds, serial.wall_seconds))


def test_results_sorted_fastest_first():
    rows = run_benchmark(_instant_job, list(range(2)),
                         grid=[(1, 4), (2, 2), (4, 1)], logical_threads=4)
    throughputs = [r.jobs_per_hour for r in rows]
    assert throughputs == sorted(throughputs, reverse=True)


def test_every_row_records_job_count():
    jobs = list(range(5))
    rows = run_benchmark(_instant_job, jobs, grid=[(2, 2)], logical_threads=4)
    assert rows[0].n_jobs == 5
    assert rows[0].jobs_per_hour > 0


# ===========================================================================
# 🔴 การแยกแถวที่ใช้ได้จริงออกจากแถวที่ใช้ไม่ได้
# ===========================================================================

def test_only_single_thread_rows_are_usable():
    """
    🔴 เฉพาะคู่ที่เธรดภายใน vina = 1 เท่านั้นที่ใช้กับงานจริงได้

    เพราะ --cpu > 1 ทำให้เธรดภายใน vina แย่งกันทำงาน ลำดับการสุ่มเปลี่ยน
    ผลจึงไม่เท่ากันทุกครั้งแม้ seed เดียวกัน -> ทำซ้ำไม่ได้ และ cache ใช้ไม่ได้
    """
    rows = [
        BenchmarkRow(1, 8, 10, 10.0, 80.0),
        BenchmarkRow(8, 1, 10, 12.0, 90.0),
        BenchmarkRow(4, 2, 10, 11.0, 85.0),
    ]
    assert rows[0].reproducible is False
    assert rows[1].reproducible is True
    assert rows[2].reproducible is False


def test_recommendation_ignores_faster_but_unusable_rows():
    """
    ถ้าคู่ที่ใช้ไม่ได้เร็วกว่า ต้อง **ไม่** แนะนำคู่นั้น

    ความเร็วไม่ใช่เกณฑ์เดียว ถ้าแลกมาด้วยการทำซ้ำไม่ได้ก็ใช้ไม่ได้
    """
    fast_but_unusable = BenchmarkRow(1, 8, 10, 5.0, 40.0)    # เร็วที่สุด
    usable = BenchmarkRow(8, 1, 10, 10.0, 80.0)              # ช้ากว่าแต่ใช้ได้
    rows = [fast_but_unusable, usable]

    best = best_usable(rows)
    assert best is usable
    assert best.jobs_per_hour < fast_but_unusable.jobs_per_hour


def test_table_warns_about_faster_unusable_option():
    """
    ตารางต้องบอกตรง ๆ ว่ามีทางเลือกที่เร็วกว่าแต่ใช้ไม่ได้ และบอกเหตุผล

    เพื่อให้ผู้อ่านรายงานเห็นว่าเราพิจารณาทางเลือกนั้นแล้ว ไม่ใช่มองข้าม
    """
    rows = [BenchmarkRow(1, 8, 10, 5.0, 40.0), BenchmarkRow(8, 1, 10, 10.0, 80.0)]
    text = format_table(rows, {"physical_cores": 4, "logical_threads": 8})

    assert "ตั้งค่าที่แนะนำ" in text
    assert "8 process" in text
    assert "เร็วกว่า" in text
    assert "ทำซ้ำ" in text


def test_table_marks_each_row_usable_or_not():
    rows = [BenchmarkRow(8, 1, 10, 10.0, 80.0), BenchmarkRow(2, 4, 10, 9.0, 75.0)]
    text = format_table(rows, {"physical_cores": 4, "logical_threads": 8})
    assert "ใช่" in text
    assert "--cpu>1" in text


def test_no_usable_rows_returns_none():
    rows = [BenchmarkRow(1, 8, 10, 5.0, 40.0)]
    assert best_usable(rows) is None
    # ต้องไม่พังแม้ไม่มีคู่ที่ใช้ได้
    text = format_table(rows, {"physical_cores": 4, "logical_threads": 8})
    assert "process" in text


# ===========================================================================
# 🔴 ความเข้ากันได้กับ Windows
# ===========================================================================

def test_real_docking_job_is_picklable():
    """
    🔴 งาน docking ต้อง pickle ได้ ไม่งั้นจะพังบน Windows

    ProcessPoolExecutor ส่งฟังก์ชันข้ามไปยัง process ลูกด้วยการ pickle
    - Linux ใช้วิธี fork ลูกได้หน่วยความจำของแม่มาเลย closure จึงทำงานได้
    - **Windows ใช้วิธี spawn** ต้อง pickle ทุกอย่าง closure จึงพัง

    โครงงานนี้รันบน Windows เทสต์นี้จึงจับบั๊กที่จะไม่มีวันโผล่บนเครื่องที่
    พัฒนาโค้ด (ซึ่งเป็น Linux) แต่จะพังทันทีบนเครื่องผู้ใช้
    """
    import pickle

    job = RealDockingJob("config/config.yaml", n_threads=1)
    restored = pickle.loads(pickle.dumps(job))

    assert restored.config_path == "config/config.yaml"
    assert restored.n_threads == 1


def test_module_level_job_functions_are_picklable():
    """ฟังก์ชันงานที่ใช้ในเทสต์เองก็ต้อง pickle ได้ ไม่งั้นเทสต์จะพังบน Windows"""
    import pickle

    assert pickle.loads(pickle.dumps(_instant_job)) is _instant_job
    assert pickle.loads(pickle.dumps(_slow_job)) is _slow_job


def test_table_warns_when_jobs_too_short_to_measure():
    """
    ถ้างานสั้นเกินไป ต้องเตือนว่าผลอาจเพี้ยนเพราะต้นทุนการเปิด process

    เป็นบทเรียนจากการรันจริงบน Windows: งาน 0.15 วินาทีทำให้ขนานแล้วช้ากว่า
    ซึ่งไม่จริงกับงาน docking จริงที่ใช้ 30-60 วินาที
    ถ้าไม่เตือน ผู้ใช้อาจตั้งค่าตามผลที่ผิดแล้วรัน docking ช้ากว่าที่ควร
    """
    short_jobs = [BenchmarkRow(4, 1, 10, 2.0, 1.0),    # 0.2 วินาทีต่องาน
                  BenchmarkRow(1, 4, 10, 1.0, 1.0)]
    text = format_table(short_jobs, {"physical_cores": 4, "logical_threads": 4})
    assert "สั้นเกินกว่าจะวัดได้แม่น" in text
    assert "spawn" in text


def test_table_has_no_warning_for_realistic_job_lengths():
    """งานยาวระดับ docking จริงต้องไม่ขึ้นคำเตือน"""
    realistic = [BenchmarkRow(8, 1, 10, 450.0, 3500.0),   # 45 วินาทีต่องาน
                 BenchmarkRow(4, 2, 10, 500.0, 3600.0)]
    text = format_table(realistic, {"physical_cores": 8, "logical_threads": 16})
    assert "สั้นเกินกว่าจะวัดได้แม่น" not in text


# ===========================================================================
# คู่ที่วัดไม่ได้ ต้องถูกข้าม ไม่ใช่ทำให้ทั้งคำสั่งพัง
# ===========================================================================

def test_only_single_thread_pairs_are_measured():
    """
    วัดได้เฉพาะคู่ที่เธรดภายใน vina = 1 เท่านั้น

    สเปกขอให้ลองทุกคู่ (process x เธรด) ที่คูณกันเท่าจำนวนเธรดของเครื่อง
    แต่ dock.py บังคับว่า --cpu ต้องเป็น 1 เสมอ เพื่อให้ผลทำซ้ำได้
    คู่ที่เธรด > 1 จึงรันไม่ได้เลย ไม่ใช่แค่ "ไม่ควรใช้"

    ก่อนแก้: benchmark พยายามวัดคู่พวกนั้นแล้วพังทั้งคำสั่งกลางทาง
    ผู้ใช้เสียเวลาไปกับคู่แรกแล้วไม่ได้ผลอะไรเลย
    """
    from src.benchmark import candidate_grid, split_grid

    measurable, skipped = split_grid(candidate_grid(8))

    assert measurable, "ต้องมีคู่ที่วัดได้อย่างน้อยหนึ่งคู่"
    assert all(threads == 1 for _procs, threads in measurable)
    assert skipped, "เครื่อง 8 เธรดต้องมีคู่ที่ข้ามด้วย"
    assert all(threads != 1 for _procs, threads in skipped)


def test_no_pair_is_lost_between_the_two_groups():
    """ทุกคู่ต้องไปอยู่กลุ่มใดกลุ่มหนึ่ง ไม่หายไปเฉย ๆ"""
    from src.benchmark import candidate_grid, split_grid

    grid = candidate_grid(8)
    measurable, skipped = split_grid(grid)
    assert sorted(measurable + skipped) == sorted(grid)


def test_skipped_pairs_really_are_rejected_by_the_docking_code():
    """
    เหตุผลที่ข้ามต้องเป็นเหตุผลจริง ไม่ใช่ตัวเลขที่เขียนตายไว้เฉย ๆ

    ผูกการตัดสินใจของ benchmark เข้ากับกฎจริงใน dock.py
    ถ้าวันหนึ่งมีคนผ่อนกฎนั้น เทสต์นี้จะเตือนว่า benchmark ต้องแก้ตาม
    """
    import pytest

    from src.benchmark import candidate_grid, split_grid
    from src.dock import build_vina_command

    _measurable, skipped = split_grid(candidate_grid(8))

    for _procs, threads in skipped:
        with pytest.raises(ValueError, match="cpu"):
            build_vina_command(
                vina_exe="vina.exe", receptor_pdbqt="r.pdbqt", ligand_pdbqt="l.pdbqt",
                out_pdbqt="o.pdbqt", center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0),
                exhaustiveness=8, num_modes=9, energy_range=3.0,
                seed=42, cpu=threads)


# ===========================================================================
# จำนวน process ที่ควรลองจริง
# ===========================================================================

def test_process_ladder_covers_physical_and_logical():
    """
    ต้องลองทั้งจำนวนคอร์จริงและจำนวนเธรดทั้งหมด

    hyperthreading ให้เธรดเสมือนที่แรงไม่เท่าคอร์จริง บางงานจึงเร็วสุด
    ที่จำนวนคอร์จริง ไม่ใช่จำนวนเธรด การไม่ลองทั้งสองค่าคือการเดา
    """
    from src.benchmark import process_counts_to_try

    counts = process_counts_to_try(logical_threads=8, physical_cores=4)
    assert 4 in counts and 8 in counts


def test_process_ladder_has_something_to_compare():
    """
    ต้องมีอย่างน้อยสองค่าเสมอ ไม่งั้นตอบคำถาม "ควรใช้กี่ process" ไม่ได้

    คำสั่งนี้มีไว้เพื่อ *เลือก* ค่าที่ดีที่สุด ถ้าวัดค่าเดียวก็ไม่ได้เลือกอะไร
    (เป็นข้อบกพร่องจริงที่เจอตอนรันบนเครื่อง 18 เธรด — วัดได้คู่เดียว)
    """
    from src.benchmark import process_counts_to_try

    for logical, physical in [(8, 4), (18, 14), (4, 2), (8, 8), (2, 1)]:
        counts = process_counts_to_try(logical, physical)
        assert len(counts) >= 2, (logical, physical, counts)


@pytest.mark.parametrize("logical,physical", [(8, 4), (18, 14), (16, 8), (4, 4)])
def test_process_ladder_is_sorted_unique_and_in_range(logical, physical):
    """ค่าต้องเรียง ไม่ซ้ำ และไม่เกินจำนวนเธรดของเครื่อง"""
    from src.benchmark import process_counts_to_try

    counts = process_counts_to_try(logical, physical)
    assert counts == sorted(set(counts))
    assert all(1 <= c <= logical for c in counts)


def test_process_ladder_for_the_two_real_machines():
    """ตรึงค่าที่จะใช้จริงกับเครื่องสองเครื่องของโครงงานนี้"""
    from src.benchmark import process_counts_to_try

    assert process_counts_to_try(8, 4) == [2, 4, 8]      # เครื่อง i5
    assert process_counts_to_try(18, 14) == [7, 14, 18]  # เครื่อง Core Ultra
