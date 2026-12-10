# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/evaluate.py (ตอนที่ 10)

ตอนนี้คือตัวตัดสินของทั้งโครงงาน ถ้าคำนวณผิด ข้อสรุปจะผิดทั้งหมด
และเป็นความผิดพลาดที่มองไม่เห็น เพราะผลยังออกมาเป็นตัวเลขที่ดูสมเหตุสมผล
"""

from __future__ import annotations

import csv
import math

import pytest

from src.db import load_config
from src.errors import SetupError
from src.evaluate import (
    Interval,
    borda_count,
    bootstrap_ci,
    consistent_ranking_rate,
    kuncheva_index,
    rank_biased_overlap,
    rank_methods_by,
    read_validation_csv,
    recall_at_k,
    spearman,
    true_selective,
)

CONFIG = load_config("config/config.yaml")


# ===========================================================================
# 🔴 Recall@K — ตัวหารต้องถูก
# ===========================================================================

def test_recall_divides_by_the_number_of_true_actives():
    """
    🔴 หารด้วยจำนวนสารที่ดีจริง ไม่ใช่หารด้วย K

    ถ้าหารด้วย K วิธีที่เลือกน้อยจะได้เปรียบโดยอัตโนมัติ
    แล้วการเทียบข้ามวิธีที่ K ต่างกันจะไม่มีความหมาย
    """
    ranked = ["a", "b", "c", "d"]
    truth = ["a", "b", "x", "y"]          # ดีจริง 4 ตัว เจอใน 3 อันดับแรก 2 ตัว
    assert recall_at_k(ranked, truth, 3) == pytest.approx(0.5)


def test_recall_is_one_when_everything_is_found():
    assert recall_at_k(["a", "b", "c"], ["a", "b"], 3) == pytest.approx(1.0)


def test_recall_is_zero_when_nothing_is_found():
    assert recall_at_k(["x", "y"], ["a", "b"], 2) == 0.0


def test_recall_without_truth_is_nan():
    assert math.isnan(recall_at_k(["a"], [], 1))


def test_recall_only_counts_the_first_k():
    """สารที่ดีจริงแต่อยู่อันดับ K+1 ต้องไม่ถูกนับ"""
    assert recall_at_k(["x", "a"], ["a"], 1) == 0.0
    assert recall_at_k(["x", "a"], ["a"], 2) == pytest.approx(1.0)


# ===========================================================================
# 🔴 "สารที่ดีจริง" ต้องมาจากฤทธิ์ที่วัดจริงเท่านั้น
# ===========================================================================

def test_true_actives_come_from_measured_delta_only():
    """
    🔴 ห้ามใช้คะแนน docking มานิยามว่าตัวไหนดีจริง

    ถ้าใช้ เกณฑ์จะกลายเป็นสิ่งที่วิธีของเราสร้างขึ้นเอง และการประเมิน
    จะไม่มีความหมาย — เป็นข้อผิดพลาดเดียวกับที่ตอนที่ 9 เตือนไว้
    """
    rows = [{"inchikey": "A", "delta_pIC50": 1.0, "rspi": 99.0},
            {"inchikey": "B", "delta_pIC50": 3.0, "rspi": -99.0},
            {"inchikey": "C", "delta_pIC50": 2.0, "rspi": 0.0}]
    assert true_selective(rows, 2) == ["B", "C"]


def test_true_actives_tie_is_broken_deterministically():
    rows = [{"inchikey": "Z", "delta_pIC50": 1.0},
            {"inchikey": "A", "delta_pIC50": 1.0}]
    assert true_selective(rows, 1) == ["A"]


# ===========================================================================
# 🔴 bootstrap ต้องสุ่มทั้งแถว
# ===========================================================================

def test_bootstrap_keeps_pairs_together():
    """
    🔴 ถ้าสุ่มสองคอลัมน์แยกกัน ความสัมพันธ์จะถูกทำลาย
    แล้วช่วงที่ได้จะกว้างเกินจริงมาก (กลายเป็นการทดสอบสมมติฐานว่าง)

    ข้อมูลที่สัมพันธ์กันสมบูรณ์ ต้องได้ช่วงที่แคบและอยู่ใกล้ 1
    """
    pairs = [(float(i), float(i)) for i in range(30)]
    iv = bootstrap_ci(pairs, spearman, rounds=200, seed=42)
    assert iv.value == pytest.approx(1.0)
    assert iv.lo > 0.9


def test_bootstrap_is_reproducible_with_the_same_seed():
    pairs = [(float(i), float((i * 7) % 30)) for i in range(30)]
    a = bootstrap_ci(pairs, spearman, rounds=100, seed=1)
    b = bootstrap_ci(pairs, spearman, rounds=100, seed=1)
    assert (a.value, a.lo, a.hi) == (b.value, b.lo, b.hi)


def test_bootstrap_interval_contains_the_point_estimate():
    pairs = [(float(i), float((i * 3) % 20)) for i in range(20)]
    iv = bootstrap_ci(pairs, spearman, rounds=200, seed=7)
    assert iv.lo <= iv.value <= iv.hi


def test_bootstrap_on_tiny_sample_returns_nan_bounds():
    """กลุ่มเล็กเกินกว่าจะหาช่วงได้ ต้องบอกตรง ๆ ไม่ใช่เดาตัวเลขออกมา"""
    iv = bootstrap_ci([(1.0, 2.0)], spearman, rounds=100, seed=1)
    assert math.isnan(iv.lo) and math.isnan(iv.hi)


def test_interval_knows_whether_it_excludes_zero():
    assert Interval(0.5, 0.2, 0.8, 30).excludes_zero
    assert Interval(-0.5, -0.8, -0.2, 30).excludes_zero
    assert not Interval(0.1, -0.2, 0.4, 30).excludes_zero


def test_spearman_detects_a_negative_relationship():
    pairs = [(float(i), float(-i)) for i in range(20)]
    assert spearman(pairs) == pytest.approx(-1.0)


def test_spearman_of_too_few_points_is_nan():
    assert math.isnan(spearman([(1.0, 2.0)]))


# ===========================================================================
# CRR
# ===========================================================================

def test_crr_is_one_when_the_top_k_is_unchanged():
    a = {"m1": 1, "m2": 2, "m3": 3}
    b = {"m1": 2, "m2": 1, "m3": 3}        # สลับกันภายใน top-2
    assert consistent_ranking_rate(a, b, 2) == pytest.approx(1.0)


def test_crr_drops_when_the_top_k_changes():
    a = {"m1": 1, "m2": 2, "m3": 3}
    b = {"m3": 1, "m1": 2, "m2": 3}
    assert consistent_ranking_rate(a, b, 2) == pytest.approx(0.5)


def test_crr_is_zero_when_nothing_survives():
    a = {"m1": 1, "m2": 2}
    b = {"m3": 1, "m4": 2, "m1": 3, "m2": 4}
    assert consistent_ranking_rate(a, b, 2) == 0.0


def test_crr_of_empty_ranking_is_nan():
    assert math.isnan(consistent_ranking_rate({}, {"a": 1}, 5))


# ===========================================================================
# Borda count
# ===========================================================================

def test_borda_puts_the_consistently_best_method_first():
    result = borda_count({
        "recall@10": ["rspi_only", "craf_only", "random"],
        "recall@20": ["rspi_only", "random", "craf_only"],
    })
    assert result[0][0] == "rspi_only"


def test_borda_handles_disagreement_between_criteria():
    """เกณฑ์ขัดกัน = ผลต้องสูสี ไม่ใช่ให้เกณฑ์ใดเกณฑ์หนึ่งชนะขาด"""
    result = borda_count({
        "a": ["x", "y"],
        "b": ["y", "x"],
    })
    assert dict(result)["x"] == dict(result)["y"]


def test_borda_does_not_drop_a_method_missing_from_one_criterion():
    """
    บางเกณฑ์ใช้กับบางวิธีไม่ได้ วิธีนั้นต้องได้ 0 คะแนนจากเกณฑ์นั้น
    ไม่ใช่หายไปจากผลทั้งหมด
    """
    result = dict(borda_count({"a": ["x", "y"], "b": ["x"]}))
    assert "y" in result and result["x"] > result["y"]


def test_borda_tie_is_broken_by_name():
    result = borda_count({"a": ["b", "a"], "b": ["a", "b"]})
    assert [name for name, _s in result] == ["a", "b"]


def test_rank_methods_orders_by_recall_then_name():
    recall = {
        "beta": {10: Interval(0.5, 0.4, 0.6, 20)},
        "alpha": {10: Interval(0.5, 0.4, 0.6, 20)},
        "gamma": {10: Interval(0.9, 0.8, 1.0, 20)},
    }
    assert rank_methods_by(recall, 10) == ["gamma", "alpha", "beta"]


# ===========================================================================
# การอ่านไฟล์
# ===========================================================================

def write_validation(path, rows):
    fields = ["ligand_id", "inchikey", "smiles", "molecule_chembl_id",
              "pIC50_craf", "pIC50_vegfr2", "delta_pIC50", "strict",
              "input_smiles"]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return path


def test_reads_validation_csv(tmp_path):
    p = write_validation(tmp_path / "v.csv", [
        {"ligand_id": "VAL_A", "inchikey": "K1", "pIC50_craf": 8.0,
         "pIC50_vegfr2": 6.0, "delta_pIC50": 2.0, "strict": "True"},
    ])
    rows = read_validation_csv(p)
    assert len(rows) == 1
    assert rows[0]["delta_pIC50"] == 2.0 and rows[0]["strict"] is True


def test_missing_validation_file_names_the_command(tmp_path):
    with pytest.raises(SetupError, match="validation-set"):
        read_validation_csv(tmp_path / "ไม่มี.csv")


def test_rows_with_unreadable_numbers_are_skipped(tmp_path):
    p = write_validation(tmp_path / "v.csv", [
        {"ligand_id": "A", "inchikey": "K1", "pIC50_craf": 8.0,
         "pIC50_vegfr2": 6.0, "delta_pIC50": 2.0, "strict": "True"},
        {"ligand_id": "B", "inchikey": "K2", "pIC50_craf": "ไม่ใช่เลข",
         "pIC50_vegfr2": 6.0, "delta_pIC50": 1.0, "strict": "True"},
    ])
    assert len(read_validation_csv(p)) == 1


def test_cli_knows_the_evaluate_step():
    from src.cli import STEPS
    assert "evaluate" in {name for name, _m, _d in STEPS}


# ===========================================================================
# 🔴 ข้อมูลที่ไม่มีสัญญาณ ต้องไม่ให้ผลที่ดูเหมือนมีสัญญาณ
#
# เป็นการตรวจที่สำคัญที่สุดของไฟล์นี้ ถ้าโค้ดคำนวณผิดในทางที่เอนเข้าข้าง
# วิธีใดวิธีหนึ่ง เราจะเห็นผลสวย ๆ แม้ป้อนข้อมูลที่เป็นแค่ความบังเอิญ
# แล้วจะเข้าใจผิดว่าวิธีนั้นได้ผลจริง
# ===========================================================================

def _random_scored(n=60, seed=0):
    """สารที่คะแนน docking ไม่เกี่ยวกับฤทธิ์จริงเลย"""
    import random as _r
    rng = _r.Random(seed)
    rows = []
    for i in range(n):
        craf = rng.uniform(0, 100)
        vegfr2 = rng.uniform(0, 100)
        rows.append({
            "inchikey": "K{:04d}".format(i),
            "percentile_craf": craf,
            "percentile_vegfr2": vegfr2,
            "rspi": craf - vegfr2,
            "delta_pIC50": rng.uniform(-3, 3),     # ไม่เกี่ยวกับคะแนนเลย
            "strict": True,
        })
    return rows


def test_random_scores_give_no_correlation():
    """🔴 คะแนนที่ไม่เกี่ยวกับฤทธิ์จริง ต้องได้ช่วงความเชื่อมั่นที่คร่อมศูนย์"""
    from src.evaluate import evaluate_hypothesis

    rspi_iv, _craf_iv, n, _pw = evaluate_hypothesis(_random_scored(), CONFIG)
    assert n == 60
    assert not rspi_iv.excludes_zero, (
        "ข้อมูลสุ่มไม่ควรให้สหสัมพันธ์ที่มีนัยสำคัญ "
        "(rho={:.3f} [{:.3f}, {:.3f}])".format(
            rspi_iv.value, rspi_iv.lo, rspi_iv.hi))


def test_random_scores_give_recall_near_the_random_baseline():
    """
    🔴 ถ้าคะแนนเป็นแค่ความบังเอิญ ทุกวิธีต้องได้ recall ใกล้เส้นฐานสุ่ม

    ถ้าวิธีไหนได้สูงกว่าเส้นฐานอย่างชัดเจนจากข้อมูลสุ่ม แปลว่าโค้ดรั่ว
    ข้อมูลเฉลยเข้าไปในการจัดอันดับโดยไม่ตั้งใจ
    """
    from src.evaluate import evaluate_recall

    recall = evaluate_recall(_random_scored(), CONFIG)
    assert "random" in recall
    for k, baseline in recall["random"].items():
        for name, ks in recall.items():
            if name == "random" or k not in ks:
                continue
            assert ks[k].value < baseline.value + 0.35, (
                "วิธี {} ที่ K={} ได้ {:.2f} สูงกว่าเส้นฐานสุ่ม {:.2f} มากเกินไป "
                "จากข้อมูลที่ไม่มีสัญญาณ".format(
                    name, k, ks[k].value, baseline.value))


def test_perfect_predictor_is_detected():
    """
    ตรงข้ามกัน: ถ้า RSPI ทำนายได้สมบูรณ์แบบ ต้องตรวจจับได้
    เพื่อยืนยันว่าเทสต์ข้างบนไม่ได้ผ่านเพราะโค้ดคืนค่าว่างเสมอ
    """
    from src.evaluate import evaluate_hypothesis

    rows = []
    for i in range(40):
        rows.append({
            "inchikey": "K{:04d}".format(i),
            "percentile_craf": float(i), "percentile_vegfr2": 0.0,
            "rspi": float(i), "delta_pIC50": float(i), "strict": True,
        })
    rspi_iv, _c, _n, _pw = evaluate_hypothesis(rows, CONFIG)
    assert rspi_iv.value == pytest.approx(1.0)
    assert rspi_iv.excludes_zero


# ===========================================================================
# ดัชนีความคงเส้นคงวาแบบ Kuncheva
# ===========================================================================

def test_identical_top_k_scores_one():
    from src.evaluate import kuncheva_index

    assert kuncheva_index(10, k=10, n=1000) == pytest.approx(1.0)


def test_random_pairs_score_about_zero():
    """
    🔴 หัวใจของดัชนีนี้ — สองชุดที่สุ่มล้วน ๆ ต้องได้ประมาณศูนย์

    สูตรเดิม |A ∩ B| / K ไม่หักค่าที่บังเอิญซ้ำกันออก สองชุดที่สุ่มล้วน ๆ
    จึงได้คะแนนบวกเสมอ แล้วดูเหมือนมีความคงเส้นคงวาทั้งที่ไม่มีเลย

    ยิ่งกลุ่มเล็กยิ่งหลอก ถ้าเลือก 50 จาก 177 ตัว ค่าบังเอิญสูงถึง 28%
    """
    from src.evaluate import kuncheva_index

    n, k = 1000, 50
    expected_overlap = k * k / n            # ค่าที่คาดว่าจะซ้ำกันโดยบังเอิญ
    assert kuncheva_index(expected_overlap, k=k, n=n) == pytest.approx(0.0, abs=1e-9)


def test_disjoint_top_k_scores_below_zero():
    from src.evaluate import kuncheva_index

    assert kuncheva_index(0, k=10, n=1000) < 0


def test_small_pool_makes_the_raw_rate_misleading():
    """
    ตัวเลขจริงจากโครงงาน: เลือก 50 จากกลุ่มที่ผ่านเงื่อนไข 177 ตัว
    ซ้ำกัน 10 ตัว = 20% แบบดิบ ซึ่งฟังดูดี แต่ค่าบังเอิญคือ 28%
    ดัชนีที่หักค่าบังเอิญแล้วจึงต้องติดลบ
    """
    from src.evaluate import kuncheva_index

    raw = 10 / 50
    corrected = kuncheva_index(10, k=50, n=177)
    assert raw > 0
    assert corrected < 0, "ต่ำกว่าระดับบังเอิญแล้วต้องติดลบ"


def test_index_is_undefined_when_k_equals_the_pool():
    """
    🔴 ถ้าเลือกทั้งกลุ่ม สองชุดจะเหมือนกันเสมอ ดัชนีจึงไม่มีความหมาย

    ต้องล้ม ไม่ใช่คืน 1.0 ซึ่งจะอ่านเหมือนว่าคงเส้นคงวาสมบูรณ์แบบ
    """
    from src.errors import SetupError
    from src.evaluate import kuncheva_index

    with pytest.raises(SetupError):
        kuncheva_index(10, k=10, n=10)


def test_overlap_larger_than_k_is_refused():
    from src.errors import SetupError
    from src.evaluate import kuncheva_index

    with pytest.raises(SetupError):
        kuncheva_index(11, k=10, n=100)


# ===========================================================================
# 🔴 Recall ต้องไม่เกิน 100%
# ===========================================================================

def test_recall_never_exceeds_one_when_ids_repeat():
    """
    🔴 เคสจริง 2 ธ.ค. 2569: ช่วงความเชื่อมั่นของ Recall@10 ขึ้นเป็น [12%, 120%]

    bootstrap สุ่มแบบคืนที่ แถวเดียวกันจึงโผล่ซ้ำได้ในกลุ่มที่สุ่มมา
    ตัว "สารที่ดีจริง" ถูกยุบตัวซ้ำด้วย set() แต่ตัวนับที่หยิบติดไม่ได้ยุบ
    สารตัวเดียวที่โผล่สามครั้งจึงถูกนับเป็นสามตัว แล้วหารด้วยจำนวนที่น้อยกว่า

    ค่าที่เกิน 100% เป็นไปไม่ได้ในนิยามของ recall ถ้าปล่อยไว้ ช่วงความเชื่อมั่น
    ในเล่มจะมีตัวเลขที่กรรมการเห็นปุ๊บก็รู้ทันทีว่าคำนวณผิด
    """
    from src.evaluate import recall_at_k

    ranked = ["A", "A", "A", "B"]          # A โผล่สามครั้ง
    truth = ["A", "A", "C"]                # ยุบแล้วเหลือ A, C
    got = recall_at_k(ranked, truth, k=3)

    assert got <= 1.0, "recall ได้ {:.0%} ซึ่งเกิน 100%".format(got)
    assert got == pytest.approx(0.5), "ควรนับ A เป็นตัวเดียว จาก 2 ตัวที่ดีจริง"


def test_recall_counts_distinct_molecules():
    from src.evaluate import recall_at_k

    assert recall_at_k(["A", "B", "C"], ["A", "B"], k=3) == pytest.approx(1.0)
    assert recall_at_k(["X", "Y"], ["A", "B"], k=2) == pytest.approx(0.0)


# ===========================================================================
# 🔴 การประเมินด้วยเกณฑ์ภายนอก ต้องรวมวิธีของเราด้วย
# ===========================================================================

def _val_rows(n: int = 40):
    """ชุดตรวจปลอม ที่คะแนน docking กับฤทธิ์จริงสัมพันธ์กันบางส่วน"""
    import numpy as np
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        craf = float(rng.uniform(0, 100))
        vegfr2 = float(rng.uniform(0, 100))
        out.append({
            "inchikey": "KEY{:03d}".format(i),
            "smiles": "c1ccc(NC(=O)Nc2ccccc2)cc1" if i % 2 else "c1ccccc1",
            "percentile_craf": craf,
            "percentile_vegfr2": vegfr2,
            "rspi": craf - vegfr2,
            "delta_pIC50": 0.03 * (craf - vegfr2) + float(rng.normal(0, 1)),
            "strict": True,
        })
    return out


def test_recall_covers_our_method_and_all_five_baselines():
    """
    🔴 เกณฑ์ภายนอกคือที่เดียวที่ตัดสินได้ว่าวิธีไหนดีกว่า

    ตอนที่ 9 ใช้เกณฑ์ที่วิธีเรานิยามเอง จึงตัดสินไม่ได้
    ถ้าตอนที่ 10 ไม่มีวิธีเราอยู่ในตาราง ก็แปลว่าทั้งโครงงานไม่เคยวัด
    วิธีของตัวเองด้วยเกณฑ์ที่เป็นกลางเลยสักครั้ง

    เคสจริง 2 ธ.ค. 2569: ตาราง Recall@K มีแต่ rspi_only, craf_only,
    vegfr2_only และ weighted_sum — ขาดทั้ง pareto, tanimoto และ
    constraint_only ซึ่งข้อเสนอกำหนดไว้
    """
    from src.db import load_config
    from src.evaluate import evaluate_recall

    config = load_config("config/config.yaml")
    got = evaluate_recall(_val_rows(), config, strict_only=True,
                          sora_craf=50.0, sora_vegfr2=50.0)

    for need in ("pareto", "tanimoto", "constraint_only",
                 "rspi_only", "craf_only", "random"):
        assert need in got, "ตาราง Recall@K ขาดวิธี {}".format(need)


def test_every_recall_value_is_a_valid_proportion():
    """ค่าและขอบของช่วงต้องอยู่ระหว่าง 0 ถึง 1 ทุกตัว"""
    from src.db import load_config
    from src.evaluate import evaluate_recall

    config = load_config("config/config.yaml")
    got = evaluate_recall(_val_rows(), config, strict_only=True,
                          sora_craf=50.0, sora_vegfr2=50.0)

    for method, by_k in got.items():
        for k, iv in by_k.items():
            for name, v in (("value", iv.value), ("lo", iv.lo), ("hi", iv.hi)):
                assert 0.0 <= v <= 1.0, (
                    "{} K={} {} = {:.3f} ออกนอกช่วง 0 ถึง 1"
                    .format(method, k, name, v))


# ===========================================================================
# 🔴 Rank-Biased Overlap — ต้อง "เห็นตำแหน่ง" ที่ CRR/Kuncheva มองไม่เห็น
# ===========================================================================

def test_rbo_is_one_for_identical_rankings():
    r = list(range(50))
    assert rank_biased_overlap(r, r, p=0.9) == pytest.approx(1.0)


def test_rbo_is_zero_for_disjoint_rankings():
    a = list(range(50))
    b = list(range(100, 150))
    assert rank_biased_overlap(a, b, p=0.9) == pytest.approx(0.0)


def test_rbo_sees_order_where_crr_and_kuncheva_cannot():
    """
    หัวใจของการเพิ่ม RBO: สองรายชื่อที่เป็นสมาชิกชุดเดียวกันเป๊ะ แต่สลับ
    ตำแหน่งกันหมด — CRR และ Kuncheva ได้ค่าเต็ม (เพราะดูแค่เซต) แต่ RBO ต้องต่ำ
    """
    a = list(range(50))
    b = list(reversed(a))              # เซตเดียวกันเป๊ะ แต่อันดับกลับหัว
    rank_a = {m: i + 1 for i, m in enumerate(a)}
    rank_b = {m: i + 1 for i, m in enumerate(b)}

    # CRR และ Kuncheva มองว่าเหมือนกันทุกประการ
    assert consistent_ranking_rate(rank_a, rank_b, k=50) == pytest.approx(1.0)
    assert kuncheva_index(50, 50, 3323) == pytest.approx(1.0)
    # RBO เห็นว่าอันดับคนละเรื่อง
    assert rank_biased_overlap(a, b, p=0.9) < 0.5


def test_rbo_rewards_agreement_at_the_top_more_than_at_the_bottom():
    base = list(range(50))
    swap_top = [1, 0] + list(range(2, 50))          # สลับอันดับ 1–2
    swap_bottom = list(range(48)) + [49, 48]        # สลับอันดับ 49–50
    # ความไม่ตรงกันที่หัวตารางต้องทำให้ RBO ตกมากกว่าที่ท้ายตาราง
    assert rank_biased_overlap(base, swap_top, p=0.9) < \
        rank_biased_overlap(base, swap_bottom, p=0.9)


def test_rbo_rejects_p_outside_the_open_unit_interval():
    with pytest.raises(SetupError):
        rank_biased_overlap([1, 2], [1, 2], p=1.0)
    with pytest.raises(SetupError):
        rank_biased_overlap([1, 2], [1, 2], p=0.0)


def test_rbo_on_empty_rankings_is_nan():
    assert math.isnan(rank_biased_overlap([], [], p=0.9))


# ===========================================================================
# CRR — ตัววัดหลักเป็นดัชนี Kuncheva (2007) ไม่ใช่สัดส่วนซ้ำดิบ
# ===========================================================================

def test_kuncheva_is_zero_at_chance_and_one_when_identical():
    """
    เหตุผลที่เปลี่ยนตัววัดหลัก: สัดส่วนซ้ำดิบให้คะแนนบวกกับการสุ่มล้วน ๆ

    เลือก 50 จากกลุ่ม 177 ตัว สองชุดที่สุ่มล้วน ๆ ซ้ำกันเองราว 28%
    ซึ่งสูตรเดิมรายงานเป็น "CRR = 0.28" เหมือนมีความคงเส้นคงวา
    ดัชนี Kuncheva ที่จุดเดียวกันได้ 0 พอดี
    """
    from src.evaluate import chance_overlap, kuncheva_index

    k, n = 50, 177
    assert chance_overlap(k, n) == pytest.approx(k / n)
    at_chance = k * chance_overlap(k, n)       # จำนวนที่ซ้ำกันโดยบังเอิญ
    assert kuncheva_index(at_chance, k, n) == pytest.approx(0.0, abs=1e-12)
    assert kuncheva_index(k, k, n) == pytest.approx(1.0)
    assert kuncheva_index(0, k, n) < 0.0        # ซ้ำน้อยกว่าการสุ่ม


def test_crr_result_reports_three_measures_side_by_side():
    """
    รายงานต้องมีครบสามตัว ตัววัดหลัก + สูตรที่ลงทะเบียนไว้ + RBO

    🔴 ห้ามเปลี่ยนตัววัดแล้วรายงานเฉพาะตัวใหม่ เพราะสูตรเดิมประกาศไว้ก่อน
    """
    from src.evaluate import EvaluationReport, Interval, format_report

    rep = EvaluationReport(n_validation=48, n_strict=43)
    rep.crr = {"VEGFR2@20": Interval(0.228, 0.228, 0.228, 177)}
    rep.crr_raw = {"VEGFR2@20": Interval(0.240, 0.240, 0.240, 177)}
    rep.crr_rbo = {"VEGFR2@20": Interval(0.067, 0.067, 0.067, 177)}
    rep.crr_chance = {"VEGFR2@20": 20 / 177}

    cfg = {"analysis": {"hypothesis_3_3": {"min_spearman": 0.60,
                                           "min_overlap": 0.50,
                                           "overlap_k": 20}}}
    text = format_report(rep, cfg)
    assert "Kuncheva" in text
    assert "RBO" in text
    assert "0.228" in text and "0.067" in text


def test_rbo_sees_position_where_the_set_measures_cannot():
    """
    สองรายชื่อที่มีสมาชิกชุดเดียวกันเป๊ะแต่สลับตำแหน่งกันหมด
    CRR และ Kuncheva ให้คะแนนเต็มทั้งคู่ RBO ต้องไม่ให้
    """
    from src.evaluate import kuncheva_index, rank_biased_overlap

    a = list(range(10))
    b = list(reversed(a))
    assert kuncheva_index(len(a), len(a), 100) == pytest.approx(1.0)
    assert rank_biased_overlap(a, b) < 0.75
    assert rank_biased_overlap(a, a) == pytest.approx(1.0, abs=1e-9)
