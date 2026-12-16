# -*- coding: utf-8 -*-
"""
ขั้นตอน 3.1 — ตรวจคุณสมบัติทางคณิตศาสตร์ของ M1/M2/M3

ใช้กรณีทดสอบหน้า 4 ของ FixSORA_RSPI_Chapter3.pdf (16 ธ.ค. 2026) ตรวจก่อนนำไปใช้
กับข้อมูลจริง ตามที่เอกสารหน้า 5 ข้อ 3.1 สั่งไว้สองข้อคือ

    ก. ทุกคู่ที่ D ต่างกันยังคงลำดับเดิมใน M3
    ข. ทุกคู่ที่ D เท่ากันแต่ C ต่างกัน เรียงตาม C ได้ถูกต้อง

ตัวเลขทั้งหมดในไฟล์นี้เป็นข้อมูลสมมติสำหรับตรวจการทำงานของอัลกอริทึม
ตามที่เอกสารหน้า 4 กำกับไว้ ไม่ใช่ผลการทดลอง
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import pytest

from src.rank_methods import (
    ALPHA,
    key_m1,
    key_m2,
    key_m3,
    overlap_at_k,
    percentile_exact,
    rank_by,
    rank_inversion_rate,
    tie_rate,
    tie_resolution_rate,
)


def mk(name, C, V):
    """สร้างระเบียนทดสอบ — ใช้ชื่อสารเป็นทั้ง molecule_id และ InChIKey"""
    return {"molecule_id": name, "inchikey": name, "C": C, "V": V}


# ===========================================================================
# ส่วนที่ 1 : กรณีที่ 1 หน้า 4 — ผลต่างเท่ากัน
# ===========================================================================

CASE1 = [mk("A", 90, 80), mk("B", 70, 60), mk("C", 50, 40), mk("D", 30, 20)]


def test_case1_m1_scores_all_equal():
    """M1 ให้คะแนนทุกสารเท่ากัน — ตารางหน้า 4 คอลัมน์ M1 เป็น 10 ทั้งสี่แถว"""
    assert [key_m1(r["C"], r["V"]) for r in CASE1] == [(Fraction(10),)] * 4


def test_case1_m2_scores_match_document():
    """M2 ของ A,B,C,D ต้องเป็น 22, 18, 14, 10 พอดี ไม่ใช่ 22.000000000000004"""
    got = [key_m2(r["C"], r["V"])[0] for r in CASE1]
    assert got == [Fraction(22), Fraction(18), Fraction(14), Fraction(10)]
    assert all(v.denominator == 1 for v in got)


def test_case1_m3_keys_match_document():
    """M3 ต้องได้คู่ลำดับ (10, 90) (10, 70) (10, 50) (10, 30)"""
    assert [key_m3(r["C"], r["V"]) for r in CASE1] == [
        (Fraction(10), Fraction(90)),
        (Fraction(10), Fraction(70)),
        (Fraction(10), Fraction(50)),
        (Fraction(10), Fraction(30)),
    ]


def test_case1_m2_and_m3_both_order_A_B_C_D():
    """เอกสาร: M2 และ M3 จัดอันดับ A > B > C > D ตามค่า C ที่ลดลง"""
    for method in ("M2", "M3"):
        order = [r["molecule_id"] for r in rank_by(CASE1, method)]
        assert order == ["A", "B", "C", "D"], method


def test_case1_m1_falls_back_to_inchikey():
    """
    M1 แยกคู่นี้ไม่ได้เลย ลำดับที่ออกมาจึงมาจาก InChIKey ล้วน ๆ

    นี่คือปัญหาที่ผู้เชี่ยวชาญทักมา (หน้า 1) — ไม่ใช่ว่า M1 เรียงผิด
    แต่ M1 ไม่มีข้อมูลพอจะเรียง ผลจึงไปตกอยู่กับชื่อย่อของสาร
    """
    ranked = rank_by(CASE1, "M1")
    assert len({r["_key"] for r in ranked}) == 1
    shuffled = list(reversed(CASE1))
    assert [r["molecule_id"] for r in rank_by(shuffled, "M1")] == \
           [r["molecule_id"] for r in ranked]


# ===========================================================================
# ส่วนที่ 2 : กรณีที่ 2 หน้า 4 — ผลต่างต่างกัน
# ===========================================================================

CASE2 = [mk("A", 90, 80), mk("B", 65, 50), mk("C", 80, 55)]


def test_case2_scores_match_document():
    """D = 10, 15, 25 และ S = 22, 19, 26"""
    assert [key_m1(r["C"], r["V"])[0] for r in CASE2] == [Fraction(10), Fraction(15), Fraction(25)]
    assert [key_m2(r["C"], r["V"])[0] for r in CASE2] == [Fraction(22), Fraction(19), Fraction(26)]


def test_case2_m1_and_m3_order_C_B_A():
    """เอกสาร: M1 และ M3 เรียง C > B > A"""
    for method in ("M1", "M3"):
        assert [r["molecule_id"] for r in rank_by(CASE2, method)] == ["C", "B", "A"], method


def test_case2_m2_orders_C_A_B():
    """
    เอกสาร: M2 เรียง C > A > B เพราะน้ำหนักของ C มีผลกับทุกคู่
    แม้ D ของ A จะต่ำกว่า B อยู่ 5 จุด

    นี่คือข้อแตกต่างเชิงคุณสมบัติที่สำคัญที่สุดระหว่าง M2 กับ M3
    M3 แตะเฉพาะคู่ที่เสมอ ส่วน M2 เปลี่ยนลำดับคู่ที่ไม่ได้เสมอด้วย
    """
    assert [r["molecule_id"] for r in rank_by(CASE2, "M2")] == ["C", "A", "B"]


def test_case2_m2_inverts_a_pair_but_m3_does_not():
    """ข้อ ก. ของ 3.1 — M3 ต้องไม่สลับคู่ที่ D ต่างกัน ส่วน M2 สลับ"""
    assert rank_inversion_rate(CASE2, "M3")["pairs_inverted"] == 0
    assert rank_inversion_rate(CASE2, "M2")["pairs_inverted"] == 1


# ===========================================================================
# ส่วนที่ 3 : กรณีตรวจสอบเพิ่มเติม หน้า 4
# ===========================================================================

def test_extra_equal_C_first_pair_has_higher_D():
    """(80, 40) และ (80, 50) — ค่า C เท่ากัน คู่แรกได้ D สูงกว่า"""
    a, b = mk("a", 80, 40), mk("b", 80, 50)
    assert key_m3(a["C"], a["V"])[0] > key_m3(b["C"], b["V"])[0]
    assert key_m3(a["C"], a["V"])[1] == key_m3(b["C"], b["V"])[1]
    assert [r["molecule_id"] for r in rank_by([b, a], "M3")] == ["a", "b"]


def test_extra_equal_D_negative_region_first_pair_wins():
    """(60, 80) และ (50, 70) — D เท่ากับ −20 ทั้งคู่ คู่แรกอยู่ก่อน"""
    a, b = mk("a", 60, 80), mk("b", 50, 70)
    assert key_m1(a["C"], a["V"]) == key_m1(b["C"], b["V"]) == (Fraction(-20),)
    assert [r["molecule_id"] for r in rank_by([b, a], "M3")] == ["a", "b"]


def test_extra_identical_pair_is_a_genuine_tie():
    """(50, 50) และ (50, 50) — เสมอทั้งสองเกณฑ์ ถือว่าเสมอทางวิทยาศาสตร์"""
    a, b = mk("a", 50, 50), mk("b", 50, 50)
    assert key_m3(a["C"], a["V"]) == key_m3(b["C"], b["V"])
    assert tie_rate([a, b], "M3") == 100.0
    ranked = rank_by([a, b], "M3", average_ties=True)
    assert {r["rank_s"] for r in ranked} == {Fraction(3, 2)}


def test_extra_extreme_endpoints():
    """(100, 0) และ (0, 100) — D เท่ากับ 100 และ −100 ตามลำดับ"""
    a, b = mk("a", 100, 0), mk("b", 0, 100)
    assert key_m1(a["C"], a["V"]) == (Fraction(100),)
    assert key_m1(b["C"], b["V"]) == (Fraction(-100),)
    assert [r["molecule_id"] for r in rank_by([b, a], "M3")] == ["a", "b"]


def test_m2_range_is_minus_40_to_60():
    """เอกสารหน้า 3 ระบุว่า S อยู่ในช่วง −40 ถึง 60 — ตรวจที่ปลายทั้งสอง"""
    assert key_m2(100, 0)[0] == Fraction(60)
    assert key_m2(0, 100)[0] == Fraction(-40)


# ===========================================================================
# ส่วนที่ 4 : เสมอจริง เทียบกับ เสมอเพราะปัดเศษ (เอกสารหน้า 4 บรรทัดสุดท้าย)
# ===========================================================================

def test_rounding_can_fake_a_tie_and_exact_values_must_be_used():
    """
    สองสารที่ D ต่างกันจริงแต่ดูเหมือนเสมอเมื่อปัดเหลือ 2 ตำแหน่ง

    C อยู่บนกริดขั้นละ 100/1300 และ V บนกริดขั้นละ 100/1296 ผลต่างของ D สองตัวจึงเป็น

        100 × (1296·Δk − 1300·Δj) / (1300 × 1296)

    เมื่อ gcd(1296, 1300) = 4 ค่า 1296·Δk − 1300·Δj จึงเป็นพหุคูณของ 4 เสมอ
    ช่องว่างที่เล็กที่สุดที่ไม่เป็นศูนย์คือ 400/1684800 = 0.000237 จุด
    ซึ่งได้จาก Δk = 324 และ Δj = 323 (จาก 324·Δk ≡ 1 mod 325)

    ช่องว่างนี้เล็กกว่าครึ่งหนึ่งของขั้นการปัด 0.01 มาก ค่าที่รายงานจึงเท่ากัน
    ทั้งที่อันดับจริงต่างกัน — เป็นเหตุผลที่เอกสารหน้า 2 สั่งให้ใช้ค่าก่อนปัดเศษ
    """
    a = mk("a", Fraction(100 * 724, 1300), Fraction(100 * 723, 1296))
    b = mk("b", Fraction(100 * 400, 1300), Fraction(100 * 400, 1296))

    # ค่าจริงต่างกัน
    assert key_m1(a["C"], a["V"]) != key_m1(b["C"], b["V"])
    assert tie_rate([a, b], "M1") == 0.0

    # แต่ถ้าปัดเหลือ 2 ตำแหน่งก่อนเทียบ จะกลายเป็นเสมอ
    da, db = key_m1(a["C"], a["V"])[0], key_m1(b["C"], b["V"])[0]
    assert abs(da - db) == Fraction(400, 1684800)
    assert round(float(da), 2) == round(float(db), 2), \
        "คู่นี้ต้องดูเหมือนเสมอหลังปัด มิฉะนั้นเทสต์นี้ไม่ได้ทดสอบอะไร"

    # และ M3 ต้องเรียงตามค่าจริง ไม่ใช่ตามค่าที่แสดง
    assert [r["molecule_id"] for r in rank_by([b, a], "M3")] == ["a", "b"]


def test_percentile_exact_round_trips_the_grid():
    """percentile_exact() ต้องย้อนค่าที่ปัดแล้วกลับเป็นค่าจริงได้ครบทุกจุดบนกริด"""
    for n in (648, 650):
        for k in range(0, 2 * n + 1):
            true = Fraction(100 * k, 2 * n)
            reported = round(float(true), 2)
            assert percentile_exact(reported, n) == true, (n, k)


def test_percentile_exact_refuses_when_grid_is_finer_than_rounding():
    """Nref ใหญ่เกินจนกริดแคบกว่า 0.01 ต้องปฏิเสธ ไม่ใช่เดาค่า"""
    with pytest.raises(ValueError, match="กริดแคบกว่า"):
        percentile_exact(50.0, 5000)


# ===========================================================================
# ส่วนที่ 5 : คุณสมบัติที่ต้องจริงเสมอ ไม่ใช่แค่กับกรณีทดสอบ
# ===========================================================================

GRID = [Fraction(x) for x in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)]
ALL_PAIRS = [mk("m%03d" % i, c, v)
             for i, (c, v) in enumerate(itertools.product(GRID, GRID))]


def test_m3_never_inverts_a_pair_with_differing_D():
    """ข้อ ก. ของ 3.1 บนทุกคู่ของกริด 11×11 = 121 สาร (7,260 คู่)"""
    res = rank_inversion_rate(ALL_PAIRS, "M3")
    assert res["pairs_inverted"] == 0
    assert res["pairs_that_became_tied"] == 0
    assert res["rir_pct"] == 0.0
    assert res["pairs_with_differing_baseline"] > 0


def test_m3_resolves_every_tied_pair_whose_C_differs_and_in_the_right_direction():
    """ข้อ ข. ของ 3.1 — ต้องแยกได้ครบ 100% และเรียง C สูงกว่าก่อนถูกทุกคู่"""
    res = tie_resolution_rate(ALL_PAIRS, "M3")
    assert res["restricted_pairs_C_differs"] > 0
    assert res["restricted_pct"] == 100.0
    assert res["pairs_separated"] == res["restricted_pairs_C_differs"]


def test_m3_leaves_only_pairs_where_both_criteria_are_equal():
    """
    ส่วนที่ M3 แยกไม่ได้ต้องเป็นคู่ที่ทั้ง C และ V เท่ากันเท่านั้น
    ซึ่งไม่มีฟังก์ชันใดของสองค่านี้แยกออกได้ จึงเป็นขีดสูงสุดที่ทำได้
    """
    ranked = rank_by(ALL_PAIRS, "M3")
    for a, b in itertools.combinations(ranked, 2):
        if a["_key"] == b["_key"]:
            assert (a["C"], a["V"]) == (b["C"], b["V"])


def test_m2_does_invert_pairs_so_it_is_not_order_preserving():
    """ตรงข้ามกับ M3 — M2 สลับลำดับคู่ที่ D ต่างกัน จึงไม่ใช่วิธีที่รักษาลำดับเดิม"""
    assert rank_inversion_rate(ALL_PAIRS, "M2")["pairs_inverted"] > 0


def test_m1_and_m3_agree_when_no_tied_pair_has_differing_C():
    """
    เอกสารหน้า 3 — หากไม่มีคู่ที่ D เท่ากันและ C ต่างกัน M1 และ M3 ให้ผลเหมือนกัน

    สร้างชุดที่ D ไม่ซ้ำกันเลย แล้วตรวจว่ารายชื่อตรงกันทุกตำแหน่ง
    """
    recs = [mk("m%02d" % i, Fraction(i), Fraction(0)) for i in range(20)]
    assert [r["molecule_id"] for r in rank_by(recs, "M1")] == \
           [r["molecule_id"] for r in rank_by(recs, "M3")]
    assert tie_resolution_rate(recs, "M3")["tied_pairs_in_baseline"] == 0


# ===========================================================================
# ส่วนที่ 6 : ตัวชี้วัดหน้า 6
# ===========================================================================

def test_tie_rate_counts_ordered_pairs_per_the_formula():
    """TR = 100 × Σ ng(ng−1) / [N(N−1)] — สองสารเสมอกันในสามสารได้ 2/6"""
    recs = [mk("a", 50, 40), mk("b", 60, 50), mk("c", 90, 10)]
    assert tie_rate(recs, "M1") == pytest.approx(100.0 * 2 / 6)


def test_tie_rate_is_none_when_denominator_is_zero():
    """ตัวหารเป็นศูนย์ให้ระบุ N/A พร้อมเหตุผล — ที่นี่คืน None"""
    assert tie_rate([mk("a", 1, 2)], "M1") is None


def test_overlap_at_k_and_straddle_detection():
    """Overlap@K และการตรวจว่ากลุ่มเสมอคร่อมตำแหน่ง K (เอกสารหน้า 5 ข้อ 3.3)"""
    a = rank_by(CASE1, "M1")
    b = rank_by(CASE1, "M3")
    res = overlap_at_k(a, b, 2)
    assert res["overlap_pct"] == 100.0        # สมาชิกเหมือนกันเพราะ A,B มาก่อนทั้งคู่
    assert res["tie_group_straddles_k_in_a"] is True   # M1 เสมอหมด จึงคร่อม
    assert res["tie_group_straddles_k_in_b"] is False  # M3 แยกได้ จึงไม่คร่อม


def test_rank_s_uses_average_only_for_full_ties():
    """
    Rank(S) ของ M3 ต้องเฉลี่ยอันดับเฉพาะเมื่อ D และ C เท่ากันทั้งคู่

    ในกรณีที่ 1 หน้า 4 M3 แยกได้ทั้งสี่สาร จึงต้องไม่มีอันดับเฉลี่ยเลย
    ส่วน M1 เสมอทั้งสี่ จึงต้องได้อันดับเฉลี่ยเท่ากันหมดคือ (1+2+3+4)/4 = 2.5
    """
    m3 = rank_by(CASE1, "M3", average_ties=True)
    assert sorted(r["rank_s"] for r in m3) == [Fraction(1), Fraction(2), Fraction(3), Fraction(4)]
    m1 = rank_by(CASE1, "M1", average_ties=True)
    assert {r["rank_s"] for r in m1} == {Fraction(5, 2)}


def test_rank_s_direction_higher_score_gets_higher_rank_number():
    """เอกสารหน้า 7 ข้อ 2 — กำหนดทิศทางให้ค่ามากได้เลขอันดับมากทั้งสองฝั่ง"""
    recs = [mk("low", 10, 90), mk("high", 90, 10)]
    ranked = {r["molecule_id"]: r["rank_s"] for r in rank_by(recs, "M3")}
    assert ranked["high"] > ranked["low"]


def test_ordinalised_keys_preserve_every_pairwise_comparison():
    """
    _pairs_by_key() แปลงกุญแจเป็นจำนวนเต็มเพื่อความเร็ว — ต้องพิสูจน์ว่าไม่เปลี่ยนผล

    เทียบผลการเปรียบเทียบทุกคู่ระหว่างกุญแจ Fraction ดั้งเดิมกับกุญแจที่แปลงแล้ว
    บนข้อมูลสุ่ม 200 ชุดที่จงใจให้ค่าซ้ำเยอะ ซึ่งเป็นจุดที่การแปลงพลาดได้ง่ายที่สุด
    """
    import random
    from src.rank_methods import METHOD_KEYS, _pairs_by_key

    rng = random.Random(42)
    for _ in range(200):
        recs = [mk("m%03d" % i,
                   Fraction(rng.randrange(0, 2601), 26),
                   Fraction(rng.randrange(0, 2601), 26))
                for i in range(12)]
        for method in ("M1", "M2", "M3"):
            raw = [METHOD_KEYS[method](r["C"], r["V"]) for r in recs]
            ordi = _pairs_by_key(recs, method, "C", "V")
            for i, j in itertools.combinations(range(len(recs)), 2):
                assert (raw[i] == raw[j]) == (ordi[i] == ordi[j])
                assert (raw[i] > raw[j]) == (ordi[i] > ordi[j])


def test_alpha_is_three_fifths_exactly():
    """α = 0.60 ต้องเป็น 3/5 พอดี ไม่ใช่ทศนิยมฐานสอง"""
    assert ALPHA == Fraction(3, 5)
    assert float(ALPHA) == 0.6
