"""
เทสต์ของดัชนีความจำเพาะที่อ้างอิงได้ — ไม่มีการต่อเน็ตหรือฐานข้อมูลจริง

จุดที่ต้องคุมให้แน่น (เป็นหัวใจของสิ่งที่จะเขียนลงเล่ม):
  - ΔΔG, log Kd, Pmax ให้ "ลำดับเดียวกัน" เสมอ → Spearman เท่ากันเป๊ะ
  - selectivity entropy บอกทิศทางไม่ได้ (สลับคู่ได้ค่าเท่าเดิม)
  - Pmax ตรงกับสูตร Cheng et al. 2010
"""

import math
import random

import pytest

from src import selectivity_indices as si


# ---------------------------------------------------------------------------
# 🔴 สามดัชนีให้ลำดับเดียวกันเสมอ — นี่คือเหตุผลที่ ρ เท่ากันเป๊ะในเล่ม
# ---------------------------------------------------------------------------

def test_the_three_directed_indices_give_identical_spearman():
    from src.evaluate import spearman

    rng = random.Random(7)
    rows = [{"affinity_craf": rng.uniform(-13, -5),
             "affinity_vegfr2": rng.uniform(-13, -5),
             "y": rng.uniform(-2, 2)} for _ in range(40)]

    rhos = []
    for name in ("delta_delta_g", "log_kd_ratio", "partition_index_pmax"):
        fn = si.DIRECTED_INDICES[name]
        pairs = [(fn(r["affinity_craf"], r["affinity_vegfr2"]), r["y"])
                 for r in rows]
        rhos.append(spearman(pairs))

    assert rhos[0] == pytest.approx(rhos[1])
    assert rhos[1] == pytest.approx(rhos[2])


def test_pmax_and_ddg_order_molecules_the_same_way():
    """ถ้าสองดัชนีจัดลำดับโมเลกุลต่างกันแม้คู่เดียว ข้ออ้าง 'ρ เท่ากัน' พัง"""
    rng = random.Random(11)
    mols = [(rng.uniform(-13, -5), rng.uniform(-13, -5)) for _ in range(50)]
    by_ddg = sorted(mols, key=lambda m: si.delta_delta_g(*m))
    by_pmax = sorted(mols, key=lambda m: si.partition_index(*m))
    assert by_ddg == by_pmax


# ---------------------------------------------------------------------------
# 🔴 selectivity entropy บอกทิศทางไม่ได้
# ---------------------------------------------------------------------------

def test_selectivity_entropy_is_blind_to_direction():
    # จำเพาะ C-RAF มาก กับจำเพาะ VEGFR2 มาก (สลับคู่กัน) ต้องได้ค่าเท่ากัน
    a = si.selectivity_entropy(-11.0, -8.0)
    b = si.selectivity_entropy(-8.0, -11.0)
    assert a == pytest.approx(b)


def test_entropy_demo_first_two_rows_are_equal_third_is_maximal():
    demo = si.entropy_direction_demo()
    assert demo[0]["entropy"] == pytest.approx(demo[1]["entropy"])
    # ไม่เลือกข้าง = เอนโทรปีสูงสุด = ln 2
    assert demo[2]["entropy"] == pytest.approx(math.log(2.0))
    # และแถวที่เลือกข้างต้องเอนโทรปีต่ำกว่าแถวที่ไม่เลือกข้างชัดเจน
    assert demo[0]["entropy"] < demo[2]["entropy"]


def test_entropy_reproduces_the_number_in_the_review():
    # ค่าที่เอกสารรีวิวรายงานไว้สำหรับ (−11, −8) คือ ~0.0381
    h = si.selectivity_entropy(-11.0, -8.0)
    assert h == pytest.approx(0.0381, abs=5e-4)


# ---------------------------------------------------------------------------
# Pmax ตรงกับสูตร Cheng et al. 2010
# ---------------------------------------------------------------------------

def test_pmax_is_half_when_both_targets_bind_equally():
    assert si.partition_index(-9.5, -9.5) == pytest.approx(0.5)


def test_pmax_approaches_one_when_craf_binds_much_tighter():
    # C-RAF ติดลบมากกว่ามาก = จับแน่นกว่ามาก = เลือก C-RAF ⇒ Pmax → 1
    assert si.partition_index(-15.0, -5.0) > 0.99
    assert si.partition_index(-5.0, -15.0) < 0.01


def test_pmax_matches_the_explicit_ka_formula():
    a_craf, a_vegfr2 = -10.3, -8.1
    ka_c = math.exp(-a_craf / si.RT_KCAL)
    ka_v = math.exp(-a_vegfr2 / si.RT_KCAL)
    expected = ka_c / (ka_c + ka_v)
    assert si.partition_index(a_craf, a_vegfr2) == pytest.approx(expected)


def test_pmax_does_not_overflow_on_large_gaps():
    # ช่องว่างใหญ่มากเคยทำให้ exp(−ΔG/RT) ระเบิด ต้องไม่ล้ม
    assert 0.0 < si.partition_index(-40.0, -1.0) <= 1.0
    assert 0.0 <= si.partition_index(-1.0, -40.0) < 1.0


# ---------------------------------------------------------------------------
# compare_indices — รวมทุกดัชนีเป็นตารางเดียว
# ---------------------------------------------------------------------------

def _config():
    return {"analysis": {"bootstrap_rounds": 200, "random_seed": 1}}


def _scored(n=30, seed=3):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ac = rng.uniform(-13, -5)
        av = rng.uniform(-13, -5)
        out.append({
            "affinity_craf": ac,
            "affinity_vegfr2": av,
            "percentile_craf": rng.uniform(0, 100),
            "percentile_vegfr2": rng.uniform(0, 100),
            "rspi": rng.uniform(-100, 100),
            "delta_pIC50": rng.uniform(-2, 2),
            "strict": i % 3 != 0,       # ~2/3 เป็นชุดเข้ม
        })
    return out


def test_compare_indices_reports_every_index_on_both_subsets():
    table = si.compare_indices(_scored(), _config())
    for name in si.REPORT_ORDER:
        assert name in table["indices"]
        assert "strict" in table["indices"][name]
        assert "all" in table["indices"][name]
    assert table["n_all"] == 30
    assert table["n_strict"] == sum(1 for r in _scored() if r["strict"])


def test_rspi_row_uses_the_same_number_as_hypothesis_3_1():
    """ตาราง indices ต้องไม่คิด RSPI ใหม่เอง — ต้องตรงกับ evaluate_hypothesis"""
    from src.evaluate import evaluate_hypothesis

    scored = _scored()
    cfg = _config()
    rspi_iv, _craf_iv, _n, _pw = evaluate_hypothesis(scored, cfg,
                                                     strict_only=True)
    table = si.compare_indices(scored, cfg)
    assert table["indices"]["rspi"]["strict"].value == pytest.approx(rspi_iv.value)


def test_directed_indices_tie_inside_the_real_comparison():
    """ภายใน compare_indices จริง ΔΔG/logKd/Pmax ต้องได้ ρ เท่ากันทั้ง strict/all"""
    table = si.compare_indices(_scored(), _config())
    ddg = table["indices"]["delta_delta_g"]
    lkd = table["indices"]["log_kd_ratio"]
    pmax = table["indices"]["partition_index_pmax"]
    for scope in ("strict", "all"):
        assert ddg[scope].value == pytest.approx(lkd[scope].value)
        assert lkd[scope].value == pytest.approx(pmax[scope].value)
