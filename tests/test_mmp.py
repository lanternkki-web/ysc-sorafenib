# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/mmp.py (ตอนที่ 11)

ตอนนี้เสี่ยงต่อการ "เจอรูปแบบที่ไม่มีอยู่จริง" มากที่สุดในโครงงาน
เพราะดูการแทนที่หลายหมื่นแบบแล้วรายงานแบบที่สุดโต่งที่สุด
ซึ่งจะได้ตัวเลขที่ดูน่าตื่นเต้นเสมอแม้ข้อมูลจะไม่มีสัญญาณอะไรเลย
"""

from __future__ import annotations

import copy
import math

import pytest

from src.db import load_config
from src.errors import SetupError
from src.mmp import (
    MmpReport,
    Pair,
    benjamini_hochberg,
    empirical_p,
    find_pairs,
    fragment_molecule,
    heavy_atoms,
    null_medians,
    read_ranking,
    summarize,
)

CONFIG = load_config("config/config.yaml")


def cfg(**overrides):
    c = copy.deepcopy(CONFIG)
    c["mmp"].update(overrides)
    return c


# ===========================================================================
# 🔴 ทิศของการแทนที่
# ===========================================================================

def _pairs_from(members, props, config):
    return find_pairs({"CORE[*:1]": members}, props, config)[0]


def test_each_pair_is_counted_once_in_a_fixed_direction():
    """
    🔴 คู่หนึ่งคู่ให้ได้ทั้ง A->B และ B->A ซึ่งเครื่องหมายตรงข้ามกันพอดี

    ถ้าไม่กำหนดทิศตายตัว ค่าเฉลี่ยของทุกการแทนที่จะเป็นศูนย์เสมอ
    แล้วจะสรุปผิดว่า "ไม่มีการแทนที่ไหนมีผลอะไรเลย"
    """
    members = [("m1", "F[*:1]"), ("m2", "Cl[*:1]")]
    props = {"m1": {"rspi": 10.0, "percentile_craf": 50.0,
                    "percentile_vegfr2": 40.0},
             "m2": {"rspi": 30.0, "percentile_craf": 70.0,
                    "percentile_vegfr2": 40.0}}
    pairs = _pairs_from(members, props, cfg())
    assert len(pairs) == 1
    # Cl เรียงก่อน F จึงเป็นต้นทาง
    assert (pairs[0].from_r, pairs[0].to_r) == ("Cl[*:1]", "F[*:1]")
    assert pairs[0].delta_rspi == pytest.approx(10.0 - 30.0)


def test_direction_does_not_depend_on_input_order():
    props = {"m1": {"rspi": 10.0, "percentile_craf": 0.0,
                    "percentile_vegfr2": 0.0},
             "m2": {"rspi": 30.0, "percentile_craf": 0.0,
                    "percentile_vegfr2": 0.0}}
    a = _pairs_from([("m1", "F[*:1]"), ("m2", "Cl[*:1]")], props, cfg())
    b = _pairs_from([("m2", "Cl[*:1]"), ("m1", "F[*:1]")], props, cfg())
    assert (a[0].from_r, a[0].to_r) == (b[0].from_r, b[0].to_r)
    assert a[0].delta_rspi == b[0].delta_rspi


def test_identical_r_groups_make_no_pair():
    props = {"m1": {"rspi": 1.0, "percentile_craf": 0.0, "percentile_vegfr2": 0.0},
             "m2": {"rspi": 2.0, "percentile_craf": 0.0, "percentile_vegfr2": 0.0}}
    assert _pairs_from([("m1", "F[*:1]"), ("m2", "F[*:1]")], props, cfg()) == []


# ===========================================================================
# 🔴 ขนาดของส่วนที่เปลี่ยน
# ===========================================================================

def test_heavy_atoms_ignores_the_attachment_point():
    assert heavy_atoms("C[*:1]") == 1
    assert heavy_atoms("CC[*:1]") == 2


def test_huge_variable_part_is_rejected():
    """
    🔴 การตัดครึ่งโมเลกุลไม่ใช่ "การแทนที่หมู่"

    ถ้าไม่จำกัด จะได้คู่ที่ไม่มีความหมายทางเคมีจำนวนมหาศาล
    และเป็นต้นเหตุให้จำนวนคู่ระเบิดจนคำนวณไม่ไหว
    """
    smiles = "c1ccc(Oc2ccccc2)cc1"
    loose = fragment_molecule(smiles, max_variable_fraction=1.0)
    strict = fragment_molecule(smiles, max_variable_fraction=0.2)
    assert len(strict) < len(loose)


def test_unparseable_smiles_gives_no_fragments():
    assert fragment_molecule("ไม่ใช่ SMILES", 0.4) == []


# ===========================================================================
# 🔴 การจำกัดขนาดกลุ่ม
# ===========================================================================

def test_large_group_is_truncated_deterministically():
    """
    กลุ่มใหญ่ถูกตัดทอน แต่ต้องตัดแบบเดิมทุกครั้ง ไม่งั้นรันสองครั้งได้คนละผล
    """
    members = [("m{:03d}".format(i), "R{}[*:1]".format(i)) for i in range(20)]
    props = {m: {"rspi": float(i), "percentile_craf": 0.0,
                 "percentile_vegfr2": 0.0}
             for i, (m, _r) in enumerate(members)}
    c = cfg(max_group_size=5)
    a, trunc = find_pairs({"CORE": members}, props, c)
    b, _ = find_pairs({"CORE": list(reversed(members))}, props, c)
    assert trunc == 1
    assert len(a) == 5 * 4 // 2
    assert {(p.from_id, p.to_id) for p in a} == {(p.from_id, p.to_id) for p in b}


def test_small_group_is_not_truncated():
    members = [("m1", "A[*:1]"), ("m2", "B[*:1]")]
    props = {m: {"rspi": 0.0, "percentile_craf": 0.0, "percentile_vegfr2": 0.0}
             for m, _ in members}
    _pairs, trunc = find_pairs({"CORE": members}, props, cfg(max_group_size=5))
    assert trunc == 0


# ===========================================================================
# 🔴 สถิติ
# ===========================================================================

def test_benjamini_hochberg_matches_hand_calculation():
    q = benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.042])
    assert q[0] == pytest.approx(0.005)
    assert q[4] == pytest.approx(0.042)


def test_benjamini_hochberg_never_decreases_with_rank():
    p = [0.001, 0.02, 0.03, 0.5, 0.9]
    q = benjamini_hochberg(p)
    assert all(q[i] <= q[i + 1] for i in range(len(q) - 1))


def test_benjamini_hochberg_of_empty_list():
    assert benjamini_hochberg([]) == []


def test_empirical_p_is_never_zero():
    """
    🔴 p = 0 เป็นไปไม่ได้จากการสุ่มจำนวนจำกัด
    ถ้ารายงาน p = 0 จะเกินจริงเสมอ และทำให้ q ต่ำผิด
    """
    null = [0.0] * 100
    assert empirical_p(999.0, null) > 0.0
    assert empirical_p(999.0, null) == pytest.approx(1 / 101)


def test_empirical_p_of_a_typical_value_is_large():
    null = [float(i) for i in range(-50, 51)]
    assert empirical_p(0.0, null) > 0.9


def test_null_medians_is_computed_once_per_size():
    nulls = null_medians([1.0, 2.0, 3.0, 4.0], sizes=[3, 3, 5], rounds=50, seed=1)
    assert set(nulls) == {3, 5}
    assert len(nulls[3]) == 50


# ===========================================================================
# 🔴 ข้อมูลที่ไม่มีสัญญาณ ต้องไม่ให้ผลที่มีนัยสำคัญ
# ===========================================================================

def _random_pairs(n=400, seed=0):
    import random as _r
    rng = _r.Random(seed)
    groups = ["R{}[*:1]".format(i) for i in range(12)]
    out = []
    for i in range(n):
        a, b = sorted(rng.sample(groups, 2))
        out.append(Pair(constant="C{}".format(i % 40), from_r=a, to_r=b,
                        from_id="x{}".format(i), to_id="y{}".format(i),
                        delta_rspi=rng.gauss(0, 20),
                        delta_craf=0.0, delta_vegfr2=0.0))
    return out


def test_random_pairs_produce_no_significant_transformation():
    """🔴 ข้อมูลสุ่มต้องไม่ให้การแทนที่ที่ 'มีนัยสำคัญ' สักแบบ"""
    out, _n = summarize(_random_pairs(), min_pairs=5, rounds=2000, seed=7)
    assert out, "ควรมีรูปแบบให้ดู ไม่งั้นเทสต์ไม่ได้ทดสอบอะไร"
    assert not any(t.significant for t in out)


def test_a_real_effect_is_detected():
    """
    ตรงข้ามกัน: ถ้าการแทนที่หนึ่งทำให้ดีขึ้นจริงทุกคู่ ต้องตรวจจับได้
    เพื่อยืนยันว่าเทสต์ข้างบนไม่ได้ผ่านเพราะโค้ดไม่เคยบอกว่ามีนัยสำคัญเลย
    """
    pairs = _random_pairs(n=300, seed=3)
    for i in range(40):
        pairs.append(Pair(constant="SPECIAL{}".format(i),
                          from_r="AA[*:1]", to_r="BB[*:1]",
                          from_id="p{}".format(i), to_id="q{}".format(i),
                          delta_rspi=60.0, delta_craf=0.0, delta_vegfr2=0.0))
    out, _n = summarize(pairs, min_pairs=5, rounds=2000, seed=11)
    special = next(t for t in out if t.label == "AA[*:1] >> BB[*:1]")
    assert special.significant, "q = {}".format(special.q_value)


def test_transformation_below_min_pairs_is_not_reported():
    pairs = [Pair("C", "A", "B", "x", "y", 10.0, 0.0, 0.0) for _ in range(3)]
    out, n_total = summarize(pairs, min_pairs=5)
    assert out == [] and n_total == 1


# ===========================================================================
# 🔴 เพดานความละเอียดของการสุ่ม
# ===========================================================================

def test_report_knows_when_permutation_rounds_are_too_few():
    """
    🔴 ถ้ารอบน้อยเกินไป จะไม่มีทางได้ q < 0.05 ไม่ว่าข้อมูลจะเป็นอย่างไร
    แล้วผลจะดูเหมือน "ไม่มีอะไรมีนัยสำคัญ" ทั้งที่เป็นข้อจำกัดของการคำนวณ
    """
    r = MmpReport(n_reported=555, permutation_rounds=2000)
    assert r.resolution_floor > 0.05

    enough = MmpReport(n_reported=555, permutation_rounds=20000)
    assert enough.resolution_floor < 0.05


def test_report_warns_about_insufficient_rounds():
    from src.mmp import Transformation, format_report

    r = MmpReport(n_reported=100, permutation_rounds=100, n_transformations=100)
    r.transformations = [Transformation("A", "B", 5, 1.0, 1.0, 0.0, 0.0,
                                        0.5, 5, 0.01, 0.9)]
    text = format_report(r)
    assert "จำนวนรอบสุ่มไม่พอ" in text
    assert "ไม่ใช่ข้อสรุปเกี่ยวกับข้อมูล" in text


def test_report_does_not_warn_when_rounds_are_enough():
    from src.mmp import Transformation, format_report

    r = MmpReport(n_reported=10, permutation_rounds=20000, n_transformations=10)
    r.transformations = [Transformation("A", "B", 5, 1.0, 1.0, 0.0, 0.0,
                                        0.5, 5, 0.01, 0.01)]
    assert "จำนวนรอบสุ่มไม่พอ" not in format_report(r)


# ===========================================================================
# การอ่านไฟล์
# ===========================================================================

def test_missing_ranking_file_names_the_command(tmp_path):
    with pytest.raises(SetupError, match="rank"):
        read_ranking(tmp_path / "ไม่มี.csv")


def test_cli_knows_the_mmp_step():
    from src.cli import STEPS
    assert "mmp" in {name for name, _m, _d in STEPS}
