# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/rank.py — แก่นอัลกอริทึมของโครงงาน

เทสต์ที่สำคัญที่สุดคือ test_two_pareto_implementations_always_agree
ซึ่งเทียบวิธีช้าที่เชื่อถือได้ (O(n²) เทียบทุกคู่) กับวิธีเร็ว (O(n log n) กวาดครั้งเดียว)
บนข้อมูลสุ่ม 1,000 ชุด รวมกรณีค่าซ้ำเยอะ ๆ ซึ่งเป็นจุดที่วิธีเร็วพลาดได้ง่ายที่สุด
"""

from __future__ import annotations

import math
import random

import pytest

from src.rank import (
    RankedMolecule,
    crowding_distance,
    dominates,
    hypervolume,
    non_dominated_sort,
    pareto_naive,
    pareto_sweep,
    passes_constraints,
    rank_molecules,
    rspi,
    select_top_k,
    spacing,
    to_percentile,
    to_percentiles,
)


# ===========================================================================
# ส่วนที่ 1 : percentile
# ===========================================================================

def test_more_negative_score_gives_higher_percentile():
    """
    🔴 ทิศทางที่ถ้าสลับแล้วทั้งโครงงานผิดหมด

    คะแนน Vina ยิ่งติดลบมากยิ่งจับแน่น จึงต้องได้ percentile สูงกว่า
    """
    ref = [-5.0, -6.0, -7.0, -8.0, -9.0]
    assert to_percentile(-10.0, ref) > to_percentile(-5.0, ref)
    assert to_percentile(-10.0, ref) == 100.0   # ดีกว่าทุกตัวในชุดอ้างอิง
    assert to_percentile(-4.0, ref) == 0.0      # แย่กว่าทุกตัว


def test_midrank_used_for_ties():
    """
    ค่าที่เท่ากันต้องได้ percentile เดียวกัน และเป็นค่ากลางของกลุ่ม

    ถ้าใช้อันดับแรกหรือท้าย ผลจะขึ้นกับลำดับการเรียงข้อมูล
    ซึ่งไม่ควรมีผลต่อผลทางวิทยาศาสตร์
    """
    ref = [-7.0, -7.0, -7.0, -7.0]
    # ตัวเราเท่ากับทุกตัว -> ควรอยู่กลางพอดี
    assert to_percentile(-7.0, ref) == 50.0

    ref2 = [-5.0, -7.0, -7.0, -9.0]
    # มี 1 ตัวแย่กว่า (-5), 2 ตัวเท่ากัน, 1 ตัวดีกว่า (-9)
    assert to_percentile(-7.0, ref2) == pytest.approx(100 * (1 + 0.5 * 2) / 4)


def test_batch_matches_single_value_version():
    """
    เวอร์ชันคำนวณทีละหลายตัวต้องให้ผลเท่ากับเวอร์ชันทีละตัวเป๊ะ

    เวอร์ชันเร็วใช้ binary search เพื่อลดเวลาจาก O(n*m) เหลือ O(n log m)
    ซึ่งจำเป็นเมื่อแปลงไลบรารี 4,009 ตัวเทียบชุดอ้างอิง 650 ตัว
    แต่ความเร็วจะไม่มีความหมายถ้าได้คำตอบต่างกัน
    """
    rng = random.Random(42)
    ref = [rng.uniform(-12, -4) for _ in range(200)]
    # ใส่ค่าซ้ำเข้าไปด้วย เพราะเป็นจุดที่ binary search พลาดได้ง่าย
    ref += [-7.5] * 20
    scores = [rng.uniform(-13, -3) for _ in range(100)] + [-7.5, -7.5]

    batch = to_percentiles(scores, ref)
    one_by_one = [to_percentile(s, ref) for s in scores]
    assert batch == pytest.approx(one_by_one)


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        to_percentile(-8.0, [])


# ===========================================================================
# ส่วนที่ 2 : RSPI และเงื่อนไขคัดกรอง
# ===========================================================================

def test_rspi_is_difference_of_percentiles():
    assert rspi(80.0, 20.0) == pytest.approx(60.0)
    assert rspi(50.0, 50.0) == pytest.approx(0.0)
    assert rspi(20.0, 80.0) == pytest.approx(-60.0)


@pytest.mark.parametrize("craf,vegfr2,expected", [
    (80.0, 20.0, True),    # ดีทั้งสองด้าน
    (50.0, 20.0, True),    # C-RAF เท่าซอราเฟนิบพอดี (>= ผ่าน)
    (49.9, 20.0, False),   # C-RAF แย่กว่าเล็กน้อย
    (80.0, 50.0, False),   # VEGFR2 เท่าเดิม (< เท่านั้นจึงผ่าน)
    (80.0, 50.1, False),   # VEGFR2 แย่ลง
])
def test_constraint_boundaries(craf, vegfr2, expected):
    """
    ขอบของเงื่อนไขต้องถูกต้องเป๊ะ

    C-RAF ใช้ >= (แค่ไม่แย่ลงก็พอ)
    VEGFR2 ใช้ < (ต้องลดลงจริง ไม่ใช่เท่าเดิม)
    ความต่างนี้มีเหตุผลทางวิทยาศาสตร์ ไม่ใช่ความบังเอิญ
    """
    assert passes_constraints(craf, vegfr2, 50.0, 50.0) is expected


# ===========================================================================
# ส่วนที่ 3 : 🔴 Pareto สองเวอร์ชันต้องตรงกัน
# ===========================================================================

def test_dominance_definition():
    """จุดที่เหมือนกันทุกประการต้องไม่เหนือกว่ากัน — ทั้งคู่อยู่บน front ได้"""
    assert dominates((2.0, 2.0), (1.0, 1.0)) is True
    assert dominates((2.0, 1.0), (1.0, 1.0)) is True    # ดีกว่าแกนเดียว เท่าอีกแกน
    assert dominates((1.0, 1.0), (1.0, 1.0)) is False   # เหมือนกันเป๊ะ
    assert dominates((2.0, 0.0), (1.0, 1.0)) is False   # ดีแกนหนึ่ง แย่อีกแกน


def test_two_pareto_implementations_always_agree():
    """
    🔴 เทสต์ที่สำคัญที่สุดของไฟล์นี้

    วิธีช้า O(n²) เทียบทุกคู่ตรง ๆ จึงเชื่อถือได้แน่นอน
    วิธีเร็ว O(n log n) กวาดครั้งเดียว ใช้จริงเพราะไลบรารีมีหลักหมื่น

    ทั้งสองต้องให้คำตอบเดียวกันเป๊ะบนข้อมูล 1,000 ชุด
    ถ้าต่างกันแม้ชุดเดียว แปลว่าวิธีเร็วมีบั๊ก และผลการคัดเลือกทั้งโครงงานผิด
    """
    rng = random.Random(20261111)

    for trial in range(1000):
        n = rng.randint(1, 60)
        style = trial % 4
        if style == 0:
            # ค่าต่อเนื่อง — กรณีทั่วไป
            pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
        elif style == 1:
            # ค่าจำนวนเต็มช่วงแคบ -> ค่าซ้ำเยอะมาก (จุดที่วิธีเร็วพลาดได้ง่ายสุด)
            pts = [(float(rng.randint(0, 4)), float(rng.randint(0, 4)))
                   for _ in range(n)]
        elif style == 2:
            # มีจุดซ้ำกันเป๊ะหลายตัว
            base = [(rng.uniform(0, 10), rng.uniform(0, 10))
                    for _ in range(max(1, n // 3))]
            pts = [base[rng.randrange(len(base))] for _ in range(n)]
        else:
            # จุดเรียงเป็นเส้นตรง — ทุกจุดมีแกนแรกเท่ากันหรือแกนสองเท่ากัน
            fixed = rng.uniform(0, 50)
            pts = [((fixed if rng.random() < 0.5 else rng.uniform(0, 50)),
                    (fixed if rng.random() < 0.5 else rng.uniform(0, 50)))
                   for _ in range(n)]

        slow = pareto_naive(pts)
        fast = pareto_sweep(pts)
        assert slow == fast, (
            "ไม่ตรงกันที่รอบ {} (แบบ {}, n={})\n  จุด: {}\n  ช้า: {}\n  เร็ว: {}"
            .format(trial, style, n, pts, slow, fast))


def test_identical_points_all_stay_on_front():
    """
    จุดที่เหมือนกันเป๊ะต้องอยู่บน front ทั้งหมด ไม่ใช่เหลือตัวเดียว

    เป็นกรณีที่วิธีกวาดพลาดง่ายถ้าไล่ทีละจุดโดยไม่รวบกลุ่มที่แกนแรกเท่ากัน
    """
    pts = [(50.0, 20.0)] * 4
    assert pareto_naive(pts) == [0, 1, 2, 3]
    assert pareto_sweep(pts) == [0, 1, 2, 3]


def test_front_respects_objective_directions():
    """
    C-RAF ยิ่งสูงยิ่งดี / VEGFR2 ยิ่งต่ำยิ่งดี

    จุด (90, 10) ต้องเหนือกว่า (50, 50) เพราะดีกว่าทั้งสองด้าน
    """
    pts = [
        (90.0, 10.0),   # ดีที่สุด
        (50.0, 50.0),   # ถูกเหนือกว่า
        (95.0, 60.0),   # C-RAF ดีกว่า แต่ VEGFR2 แย่กว่า -> อยู่บน front
        (40.0, 5.0),    # VEGFR2 ดีกว่า แต่ C-RAF แย่กว่า -> อยู่บน front
    ]
    front = pareto_sweep(pts)
    assert 0 in front and 2 in front and 3 in front
    assert 1 not in front, "(50,50) ถูก (90,10) เหนือกว่าทั้งสองด้าน"


def test_single_point_is_its_own_front():
    assert pareto_naive([(1.0, 2.0)]) == [0]
    assert pareto_sweep([(1.0, 2.0)]) == [0]


def test_empty_input():
    assert pareto_naive([]) == []
    assert pareto_sweep([]) == []


# ===========================================================================
# ส่วนที่ 4 : การจัดชั้นและ crowding distance
# ===========================================================================

def test_non_dominated_sort_produces_layers():
    """ชั้นที่ 2 ต้องเป็น front ที่เหลือหลังเอาชั้นที่ 1 ออก"""
    pts = [
        (90.0, 10.0),   # ชั้น 1
        (50.0, 5.0),    # ชั้น 1 (VEGFR2 ดีกว่า)
        (70.0, 30.0),   # ชั้น 2
        (30.0, 40.0),   # ชั้น 3
    ]
    fronts = non_dominated_sort(pts)
    assert len(fronts) >= 2
    assert 0 in fronts[0] and 1 in fronts[0]
    assert sum(len(f) for f in fronts) == len(pts)
    # ทุกจุดต้องอยู่ชั้นใดชั้นหนึ่งเท่านั้น
    flat = [i for f in fronts for i in f]
    assert sorted(flat) == list(range(len(pts)))


def test_crowding_distance_favours_isolated_points():
    """
    จุดที่อยู่โดดเดี่ยวต้องได้คะแนนสูงกว่าจุดที่อยู่กระจุก

    ใช้เลือกว่าเมื่ออยู่ชั้นเดียวกันควรเอาตัวไหนก่อน
    เป้าหมายคือให้ชุดที่เลือกกระจายทั่ว front ไม่กระจุกมุมเดียว
    """
    pts = [
        (0.0, 0.0),     # ปลายสุด -> อนันต์
        (10.0, 10.0),   # กระจุก
        (11.0, 11.0),   # กระจุก
        (50.0, 50.0),   # โดดเดี่ยว
        (100.0, 100.0),  # ปลายสุด -> อนันต์
    ]
    idx = list(range(len(pts)))
    dist = crowding_distance(pts, idx)

    assert math.isinf(dist[0]) and math.isinf(dist[4])
    assert dist[3] > dist[1], "จุดโดดเดี่ยวควรได้คะแนนสูงกว่าจุดที่กระจุก"


def test_crowding_small_front_all_infinite():
    """front ที่มี 2 จุดหรือน้อยกว่า ทุกจุดคือสุดขอบ ต้องไม่ถูกตัดทิ้ง"""
    pts = [(1.0, 2.0), (3.0, 4.0)]
    dist = crowding_distance(pts, [0, 1])
    assert all(math.isinf(d) for d in dist.values())


# ===========================================================================
# ส่วนที่ 5 : hypervolume
# ===========================================================================

def test_hypervolume_single_point_is_rectangle():
    """
    จุดเดียวเทียบจุดอ้างอิง = พื้นที่สี่เหลี่ยม คำนวณมือได้

    โมเลกุล (C-RAF 80, VEGFR2 20) เทียบซอราเฟนิบ (50, 50)
    ดีกว่า 30 หน่วยทั้งสองด้าน -> พื้นที่ 30 x 30 = 900
    """
    assert hypervolume([(80.0, 20.0)], (50.0, 50.0)) == pytest.approx(900.0)


def test_hypervolume_two_points_no_double_counting():
    """
    สองจุดที่พื้นที่ซ้อนกัน ต้องไม่นับซ้ำ

    คำนวณมือ: สี่เหลี่ยม 30x30=900 กับ 10x40=400 ซ้อนกัน 10x30=300
    รวม = 900 + 400 - 300 = 1000
    """
    pts = [(80.0, 20.0), (60.0, 10.0)]
    assert hypervolume(pts, (50.0, 50.0)) == pytest.approx(1000.0)


def test_hypervolume_ignores_points_worse_than_reference():
    """โมเลกุลที่แย่กว่าซอราเฟนิบไม่ควรเพิ่มพื้นที่"""
    good = [(80.0, 20.0)]
    with_bad = good + [(40.0, 60.0), (30.0, 90.0)]
    assert hypervolume(with_bad, (50.0, 50.0)) == pytest.approx(
        hypervolume(good, (50.0, 50.0)))


def test_hypervolume_zero_when_nothing_beats_reference():
    assert hypervolume([(40.0, 60.0)], (50.0, 50.0)) == 0.0
    assert hypervolume([], (50.0, 50.0)) == 0.0


def test_hypervolume_grows_when_front_improves():
    """
    เพิ่มโมเลกุลที่ดีขึ้นต้องทำให้ hypervolume โตขึ้นเสมอ

    คุณสมบัตินี้คือเหตุผลที่ใช้ hypervolume เป็นตัววัดหลักของ active learning
    ถ้าค่าไม่โตขึ้นเมื่อ front ดีขึ้น ก็ใช้วัดความคืบหน้าไม่ได้
    """
    base = [(70.0, 30.0)]
    better = base + [(90.0, 10.0)]
    assert hypervolume(better, (50.0, 50.0)) > hypervolume(base, (50.0, 50.0))


def test_spacing_lower_when_evenly_spread():
    """front ที่กระจายสม่ำเสมอต้องได้ค่า spacing ต่ำกว่า front ที่กระจุก"""
    even = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0), (40.0, 40.0)]
    clumped = [(10.0, 10.0), (11.0, 11.0), (12.0, 12.0), (90.0, 90.0)]
    idx = [0, 1, 2, 3]
    assert spacing(even, idx) < spacing(clumped, idx)


# ===========================================================================
# ส่วนที่ 6 : การจัดอันดับครบวงจร
# ===========================================================================

def test_rank_molecules_applies_constraints_then_sorts():
    craf = [90.0, 80.0, 40.0, 60.0]
    vegfr2 = [10.0, 20.0, 10.0, 80.0]

    ranked = rank_molecules(craf, vegfr2, reference_craf=50.0, reference_vegfr2=50.0)

    assert ranked[0].passes is True
    assert ranked[2].passes is False, "C-RAF 40 < 50 ต้องไม่ผ่าน"
    assert ranked[3].passes is False, "VEGFR2 80 > 50 ต้องไม่ผ่าน"
    # เฉพาะตัวที่ผ่านเท่านั้นที่ได้รับการจัดชั้น
    assert ranked[0].front_rank > 0
    assert ranked[2].front_rank == 0


def test_rspi_recorded_for_every_molecule():
    ranked = rank_molecules([90.0, 40.0], [10.0, 80.0], 50.0, 50.0)
    assert ranked[0].rspi == pytest.approx(80.0)
    assert ranked[1].rspi == pytest.approx(-40.0)


def test_select_top_k_prefers_first_front():
    """
    ต้องเอาจาก front ชั้น 1 ให้หมดก่อน แล้วค่อยลงชั้นถัดไป

    ข้อมูลออกแบบให้ชั้น 1 มี 2 ตัวที่แลกกันคนละแบบ:
      (95, 30) C-RAF เด่น   /  (80, 5) VEGFR2 เด่น
    ไม่มีตัวไหนเหนือกว่าอีกตัว ทั้งคู่จึงอยู่ชั้น 1
    ส่วนที่เหลือถูกเหนือกว่าทั้งหมด
    """
    craf = [95.0, 80.0, 85.0, 70.0, 60.0]
    vegfr2 = [30.0, 5.0, 35.0, 40.0, 45.0]
    ranked = rank_molecules(craf, vegfr2, 50.0, 50.0)

    ranks = {m.index: m.front_rank for m in ranked}
    front1 = [i for i, r in ranks.items() if r == 1]
    assert sorted(front1) == [0, 1], "ชั้น 1 ควรมี 2 ตัวที่แลกกันคนละแบบ"

    top2 = select_top_k(ranked, 2)
    assert sorted(top2) == [0, 1], "K=2 ต้องได้ชั้น 1 ทั้งสองตัว"

    # ขอมากกว่าชั้น 1 มี -> ต้องไล่ลงชั้นถัดไป
    top3 = select_top_k(ranked, 3)
    assert len(top3) == 3
    assert set(front1) <= set(top3), "ชั้น 1 ต้องถูกเลือกครบก่อน"
    assert ranks[top3[2]] > 1


def test_select_more_than_available_returns_all_ranked():
    ranked = rank_molecules([90.0, 80.0], [10.0, 20.0], 50.0, 50.0)
    assert len(select_top_k(ranked, 100)) == 2


def test_ranking_without_constraints_uses_whole_pool():
    """
    โหมดไม่ใช้เงื่อนไข จำเป็นตอนเทียบกับวิธีพื้นฐาน

    ทุกวิธีต้องเลือกจากกลุ่มโมเลกุลเดียวกัน ไม่งั้นวิธีเราชนะโดยอัตโนมัติ
    เพราะเริ่มจากกลุ่มที่ผ่านเงื่อนไขอยู่แล้ว
    """
    craf = [90.0, 40.0]
    vegfr2 = [10.0, 80.0]
    with_c = rank_molecules(craf, vegfr2, 50.0, 50.0, apply_constraints=True)
    without_c = rank_molecules(craf, vegfr2, 50.0, 50.0, apply_constraints=False)

    assert sum(1 for m in with_c if m.front_rank > 0) == 1
    assert sum(1 for m in without_c if m.front_rank > 0) == 2


# ===========================================================================
# ส่วนที่ 7 : ข้อมูลสำหรับวัดความซับซ้อน
# ===========================================================================

def test_worst_case_data_really_puts_every_point_on_the_front():
    """
    ข้อมูล "กรณีแย่ที่สุด" ต้องทำให้ทุกจุดอยู่บน front จริง

    เคยเขียนผิดเป็น (i, n-i) ซึ่งภายใต้เป้าหมาย "C-RAF สูง + VEGFR2 ต่ำ"
    กลายเป็นว่าจุดสุดท้ายเหนือกว่าทุกจุด ได้ front ขนาด 1 แทนที่จะเป็น n
    ทำให้กราฟความซับซ้อนที่รายงานไม่ได้วัดสิ่งที่อ้างว่าวัด

    ที่ถูกคือ (i, i) เพราะจุดที่ C-RAF สูงกว่าต้องมี VEGFR2 สูงกว่า (แย่กว่า) ด้วย
    จึงจะแลกกันจริงและไม่มีใครเหนือกว่าใคร
    """
    from src.rank import make_points

    for n in [10, 50, 200]:
        pts = make_points(n, "worst_case")
        assert len(pareto_sweep(pts)) == n, (
            "กรณีแย่ที่สุดต้องมีทุกจุดบน front ได้ {} จาก {}".format(
                len(pareto_sweep(pts)), n))
        assert pareto_sweep(pts) == pareto_naive(pts)


def test_random_data_has_small_front():
    """ข้อมูลสุ่มควรมี front เล็ก — เป็นกรณีที่ใกล้เคียงข้อมูลจริงของเรา"""
    from src.rank import make_points

    pts = make_points(1000, "random", seed=42)
    front = pareto_sweep(pts)
    assert 1 <= len(front) < 50, "ข้อมูลสุ่ม 1,000 จุดควรมี front ไม่กี่สิบจุด"
    assert front == pareto_naive(pts)


def test_complexity_benchmark_verifies_both_methods_agree():
    """
    สคริปต์วัดเวลาต้องตรวจด้วยว่าสองวิธีให้ผลตรงกัน ไม่ใช่วัดเวลาอย่างเดียว

    ถ้าวัดแต่เวลาโดยไม่ตรวจความถูกต้อง เราอาจรายงานว่า "เร็วกว่า 100 เท่า"
    ทั้งที่วิธีเร็วให้คำตอบผิด
    """
    from src.rank import complexity_benchmark

    rows = complexity_benchmark(sizes=(50, 100), distribution="worst_case")
    assert len(rows) == 2
    for r in rows:
        assert r["naive_seconds"] is not None
        assert r["sweep_seconds"] > 0
        assert r["front_size"] == r["n"]


# ===========================================================================
# ตัวตัดสินเสมอของ RSPI
# ===========================================================================

def test_rspi_itself_is_unchanged():
    """
    🔴 ค่าที่รายงานต้องยังเป็นผลต่างเปอร์เซ็นไทล์ล้วน ๆ

    ถ้าเอาตัวตัดสินเสมอไปบวกในค่าที่รายงานด้วย ตัวเลขในตารางจะมีเศษ
    ที่อธิบายทางเคมีไม่ได้ และคนอ่านจะถามว่า 17.91 กับ 17.9100179
    ต่างกันตรงไหน ทั้งที่ความต่างนั้นไม่มีความหมายทางเคมีเลย
    """
    from src.rank import rspi

    assert rspi(90.0, 40.0) == pytest.approx(50.0)
    assert rspi(60.0, 10.0) == pytest.approx(50.0)


def test_tie_break_prefers_the_more_potent_of_two_equally_selective():
    """
    (90, 40) กับ (60, 10) มี RSPI เท่ากันเป๊ะ คือ 50

    ตัวตัดสินเสมอเลือกตัวที่เปอร์เซ็นไทล์สูงกว่า ซึ่งคือตัวที่จับ C-RAF
    ได้แน่นกว่า เป็นเหตุผลเดียวกับที่นักเคมียาเลือกสารที่แรงกว่า
    เมื่อความจำเพาะเท่ากัน
    """
    from src.rank import rspi_ordered

    assert rspi_ordered(90.0, 40.0) > rspi_ordered(60.0, 10.0)


def test_tie_break_never_crosses_a_real_difference():
    """
    🔴 ตัวตัดสินเสมอต้องเล็กกว่าความต่างจริงที่เล็กที่สุดเสมอ

    ถ้ามันใหญ่เกินไป โมเลกุลที่ RSPI ต่ำกว่าจริงจะแซงขึ้นมาได้
    ซึ่งเปลี่ยนความหมายของดัชนีไปเลย โดยไม่มีอะไรฟ้อง

    ข้อมูลจริงมีช่องว่างเล็กสุด 0.01 ส่วนตัวแก้ไขใหญ่สุด 0.0001
    ห่างกัน 100 เท่า เทสต์นี้ยึดที่ 0.001 ซึ่งเข้มกว่าข้อมูลจริงสิบเท่า
    """
    from src.rank import rspi, rspi_ordered

    worst = max(abs(rspi_ordered(c, v) - rspi(c, v))
                for c in (0.0, 50.0, 99.99, 100.0)
                for v in (0.0, 50.0, 99.99, 100.0))
    assert worst < 0.001


def test_tie_break_keeps_the_order_of_different_rspi_values():
    from src.rank import rspi_ordered

    assert rspi_ordered(90.0, 40.0) > rspi_ordered(90.0, 40.01)
    assert rspi_ordered(10.0, 90.0) < rspi_ordered(11.0, 90.0)


def test_tie_break_direction_flips_below_zero():
    """
    ฝั่งลบใช้ทิศตรงข้าม ตามสูตรที่เสนอ

    เมื่อ RSPI ติดลบเท่ากัน แปลว่าจับ VEGFR2 แน่นกว่าเท่ากัน
    ตัวที่เปอร์เซ็นไทล์สูงกว่าคือตัวที่จับ VEGFR2 แน่นกว่าในเชิงสัมบูรณ์
    จึงควรอยู่ท้ายกว่า
    """
    from src.rank import rspi_ordered

    assert rspi_ordered(40.0, 90.0) < rspi_ordered(10.0, 60.0)


def test_equal_percentiles_are_still_broken():
    """
    🔴 ที่ craf เท่ากับ vegfr2 พอดี sign() คืน 0 แล้วเสมอต่อไป

    สูตรแบบ Iverson bracket ให้ +1 ตรงจุดนี้ จึงตัดสินได้ครบทุกกรณี
    ข้อมูลชุดปัจจุบันไม่มีกรณีนี้เลย แต่ชุดถัดไปอาจมี
    """
    from src.rank import rspi_ordered

    assert rspi_ordered(50.0, 50.0) > rspi_ordered(20.0, 20.0)


def test_the_tie_break_is_used_wherever_rspi_decides_order():
    """
    🔴 ถ้าใช้ตัวตัดสินเสมอแค่บางที่ ลำดับจะขัดกันเองระหว่างขั้นตอน

    ตารางอันดับบอกอย่าง select_top_k บอกอีกอย่าง แล้วไม่มีใครรู้ว่าอันไหนถูก
    """
    import inspect

    from src import baselines, rank, rank_results

    for mod in (rank, rank_results, baselines):
        src = inspect.getsource(mod)
        assert ("sort_key" in src or "rspi_sort_key" in src), (
            "{} ยังเรียงด้วยค่า rspi ดิบ ไม่ได้ใช้คีย์ที่มีตัวตัดสินเสมอ"
            .format(mod.__name__))


def test_select_top_k_uses_the_tie_break():
    from src.rank import RankedMolecule, select_top_k

    # สองตัวอยู่ชั้นเดียวกัน crowding เท่ากัน RSPI เท่ากันเป๊ะ
    a = RankedMolecule(index=0, percentile_craf=60.0, percentile_vegfr2=10.0,
                       rspi=50.0, rspi_pw=32.4, passes=True,
                       front_rank=1, crowding=1.0)
    b = RankedMolecule(index=1, percentile_craf=90.0, percentile_vegfr2=40.0,
                       rspi=50.0, rspi_pw=48.6, passes=True,
                       front_rank=1, crowding=1.0)

    assert select_top_k([a, b], 1) == [1], "ไม่ได้เลือกตัวที่จับ C-RAF แน่นกว่า"
    assert select_top_k([b, a], 1) == [1], "ผลขึ้นกับลำดับที่ใส่เข้ามา"


# ===========================================================================
# สูตรหลักใหม่ — potency-weighted RSPI  (ธ.ค. 2569)
# ===========================================================================

def test_potency_weighted_rspi_matches_the_formula():
    """PW-RSPI = (C/100)² · (100 − V) ตรงตามสูตรที่ประกาศไว้"""
    from src.rank import rspi_potency_weighted

    assert rspi_potency_weighted(100.0, 0.0) == pytest.approx(100.0)
    assert rspi_potency_weighted(0.0, 0.0) == pytest.approx(0.0)
    assert rspi_potency_weighted(100.0, 100.0) == pytest.approx(0.0)
    assert rspi_potency_weighted(90.0, 80.0) == pytest.approx(16.2)
    assert rspi_potency_weighted(50.0, 50.0) == pytest.approx(12.5)


def test_potency_weighted_rspi_separates_what_the_difference_merged():
    """
    🔴 เหตุผลทั้งหมดที่เปลี่ยนสูตร — อาจารย์ทักไว้ 30 พ.ย. 2569

    สูตรเดิมให้ (90, 80) กับ (30, 20) ค่าเท่ากันเป๊ะ ทั้งที่ตัวแรก
    จับ C-RAF แน่นกว่ามาก สูตรใหม่ต้องแยกสองตัวนี้ออก และต้องเลือกตัวแรก
    """
    from src.rank import rspi, rspi_potency_weighted

    assert rspi(90.0, 80.0) == rspi(30.0, 20.0)
    assert rspi_potency_weighted(90.0, 80.0) > rspi_potency_weighted(30.0, 20.0)


def test_potency_weighted_rspi_keeps_the_pareto_direction():
    """
    เพิ่มตาม C และลดตาม V เหมือนสูตรเดิม จึงไม่ทำให้ชั้น Pareto เปลี่ยน

    ข้อนี้คือเหตุผลที่บอกได้ว่าการเปลี่ยนสูตร "ไม่ได้เปลี่ยนว่าใครถูก
    ครอบงำ" เปลี่ยนแค่การเรียงภายในชั้นเดียวกัน
    """
    from src.rank import rspi_potency_weighted as pw

    for c in (10.0, 50.0, 99.0):
        for v in (10.0, 50.0, 99.0):
            assert pw(c + 1.0, v) > pw(c, v)
            assert pw(c, v + 1.0) < pw(c, v)


def test_pw_tie_break_never_swaps_values_that_really_differ():
    """
    🔴 เทสต์ที่กันบั๊กซึ่งมองไม่เห็นจากไฟล์ผล

    ถ้าทำตัวตัดสินเสมอแบบ "บวกตัวแก้ไขจิ๋ว ๆ" เหมือนสูตรเดิม ตัวแก้ไข
    (ใหญ่สุด 1e-4) จะใหญ่กว่าช่องว่างจริงที่เล็กที่สุดของ PW-RSPI
    (วัดบนข้อมูลจริงได้ 2.13e-7) แล้วสลับอันดับของตัวที่ค่าต่างกันจริง
    คีย์สองชั้นต้องไม่มีปัญหานั้น
    """
    from src.rank import rspi_potency_weighted as pw
    from src.rank import rspi_pw_sort_key as key

    # คู่ที่ค่าต่างกันนิดเดียว — ตัวที่ค่าสูงกว่าต้องมาก่อนเสมอ
    a, b = (40.0, 10.0), (40.001, 10.0)
    assert pw(*b) > pw(*a)
    assert key(*b) < key(*a)          # คีย์น้อยกว่า = อันดับดีกว่า

    # ค่าเท่ากันเป๊ะ -> ตัดสินด้วยเปอร์เซ็นไทล์ C-RAF ที่สูงกว่า
    lo, hi = (50.0, 50.0), (100.0, 87.5)
    assert pw(*lo) == pytest.approx(pw(*hi))
    assert key(*hi) < key(*lo)


def test_rspi_variant_is_chosen_by_config_and_unknown_names_fail_loudly():
    from src.rank import DEFAULT_RSPI_VARIANT, rspi_variant, rspi_variant_from_config

    # สูตรที่ลงทะเบียนไว้ล่วงหน้าเป็นค่าเริ่มต้น ตามที่ตัดสินใจ 10 ธ.ค. 2569
    assert DEFAULT_RSPI_VARIANT == "difference"
    assert rspi_variant("difference")[0](90.0, 80.0) == pytest.approx(10.0)
    assert rspi_variant("potency_weighted")[0](90.0, 80.0) == pytest.approx(16.2)

    cfg = {"analysis": {"rspi": {"variant": "potency_weighted"}}}
    assert rspi_variant_from_config(cfg)[0](90.0, 80.0) == pytest.approx(16.2)
    # ไม่มีคีย์เลย -> ใช้สูตรที่ลงทะเบียนไว้
    assert rspi_variant_from_config({})[0](90.0, 80.0) == pytest.approx(10.0)

    with pytest.raises(ValueError):
        rspi_variant("pw")            # พิมพ์ผิดต้องฟ้อง ไม่ใช่เงียบ


def test_both_formulas_are_always_computed():
    """สูตรเดิมถูกลงทะเบียนไว้ล่วงหน้า จึงต้องมีในผลลัพธ์เสมอ"""
    from src.rank import rank_molecules

    mols = rank_molecules([90.0, 30.0], [80.0, 20.0], 50.0, 50.0,
                          apply_constraints=False)
    assert [m.rspi for m in mols] == [10.0, 10.0]
    assert mols[0].rspi_pw > mols[1].rspi_pw
