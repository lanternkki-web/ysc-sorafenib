# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/seed_variance.py — ความสม่ำเสมอเมื่อเปลี่ยน random seed

ข้อเสนอ 6.3 ข้อ 8 กำหนด

    ทำการจำลองซ้ำโดยกำหนดจำนวน seed ไว้ที่ 5 ค่า และเพิ่มได้ไม่เกิน 10 ค่า
    เฉพาะกับโมเลกุลที่ได้รับการคัดเลือกจากแต่ละวิธีเปรียบเทียบ
    โดยใช้โมเลกุล 20 อันดับแรก

🔴 "จำลองซ้ำ" คือ dock ใหม่ด้วย seed อื่น ไม่ใช่คำนวณจากผลเดิม
"""

from __future__ import annotations

import pytest

from src.errors import SetupError


# ===========================================================================
# 1. จำนวน seed ต้องอยู่ในขอบที่ประกาศไว้
# ===========================================================================

def test_seed_list_starts_from_the_docking_seed():
    """
    seed แรกต้องเป็น seed เดิมที่ dock ไปแล้ว ไม่งั้นต้อง dock ใหม่ทั้งหมด
    ทั้งที่มีผลอยู่แล้วหนึ่งชุด
    """
    from src.seed_variance import seeds_for

    assert seeds_for(42, 5) == [42, 43, 44, 45, 46]


def test_too_many_seeds_is_refused():
    """
    🔴 ข้อเสนอกำหนดขอบบนไว้ที่ 10 ค่า

    config เคยตั้งไว้ที่ 20 ซึ่งเกินเท่าตัว ถ้ารันตามนั้นจะกลายเป็น
    ทำเกินที่ลงทะเบียนไว้ล่วงหน้า ซึ่งเป็นสิ่งที่การประกาศขอบเขตมีไว้ป้องกัน
    """
    from src.seed_variance import MAX_SEEDS, seeds_for

    assert MAX_SEEDS == 10
    with pytest.raises(SetupError) as exc:
        seeds_for(42, 20)
    assert "10" in str(exc.value)


def test_too_few_seeds_is_refused():
    from src.seed_variance import seeds_for

    with pytest.raises(SetupError):
        seeds_for(42, 1)


def test_the_config_follows_the_proposal():
    """ค่าใน config ต้องไม่เกินขอบที่ข้อเสนอกำหนด"""
    from src.db import load_config
    from src.seed_variance import MAX_SEEDS, MIN_SEEDS

    n = int(load_config("config/config.yaml")["analysis"]["seed_variance_n_seeds"])
    assert MIN_SEEDS <= n <= MAX_SEEDS, (
        "config ตั้ง seed_variance_n_seeds = {} ซึ่งอยู่นอกช่วง {} ถึง {} "
        "ที่ข้อเสนอ 6.3 ข้อ 8 กำหนด".format(n, MIN_SEEDS, MAX_SEEDS))


# ===========================================================================
# 2. เลือกโมเลกุลให้ตรงกับที่ข้อเสนอกำหนด
# ===========================================================================

def _baselines(k=20):
    return {"selections": [
        {"method": "pareto", "k": k, "molecule_ids": [1, 2, 3]},
        {"method": "random", "k": k, "molecule_ids": [3, 4]},
        {"method": "weighted_sum", "k": k, "molecule_ids": [90, 91]},
        {"method": "pareto", "k": 10, "molecule_ids": [1]},
    ]}


def test_only_the_methods_the_proposal_named_are_included():
    """
    🔴 weighted_sum ไม่ได้อยู่ในข้อเสนอ เราเพิ่มเข้ามาเอง

    ถ้ารวมเข้าไปด้วย จำนวนโมเลกุลที่ต้อง dock ซ้ำจะโตจาก 98 เป็น 130 ตัว
    คิดเป็นเวลาเครื่องที่เพิ่มขึ้นราว 8 CPU-hours โดยไม่มีข้อเสนอรองรับ
    """
    from src.seed_variance import molecules_for_variance

    got = molecules_for_variance(_baselines(), k=20)
    assert got == {1, 2, 3, 4}, "ต้องไม่มี 90, 91 ของ weighted_sum"


def test_only_the_requested_k_is_used():
    from src.seed_variance import molecules_for_variance

    assert molecules_for_variance(_baselines(), k=10) == {1}


def test_no_molecules_is_refused():
    from src.seed_variance import molecules_for_variance

    with pytest.raises(SetupError) as exc:
        molecules_for_variance({"selections": []}, k=20)
    assert "baselines" in str(exc.value)


# ===========================================================================
# 3. การสรุปผล
# ===========================================================================

def _scores():
    """affinity ของสามโมเลกุล ข้าม 4 seed"""
    return {
        10: {42: -11.0, 43: -11.1, 44: -10.9, 45: -11.0},
        11: {42: -9.0, 43: -9.0, 44: -9.0, 45: -9.0},     # นิ่งสนิท
        12: {42: -10.0, 43: -8.0, 44: -12.0, 45: -9.5},   # แกว่งมาก
    }


def test_spread_is_measured_per_molecule():
    from src.seed_variance import molecule_spread

    got = {m: molecule_spread(v) for m, v in _scores().items()}

    assert got[11].sd == pytest.approx(0.0)
    assert got[11].range == pytest.approx(0.0)
    assert got[12].range == pytest.approx(4.0)
    assert got[12].sd > got[10].sd


def test_a_molecule_missing_a_seed_is_reported_not_guessed():
    """
    🔴 ห้ามเติมค่าที่หายไปด้วยค่าเฉลี่ย

    โมเลกุลที่ dock ไม่สำเร็จบาง seed ต้องถูกรายงานว่าข้อมูลไม่ครบ
    การเติมค่าจะทำให้ดูเหมือนนิ่งกว่าความจริง ซึ่งเข้าข้างข้อสรุปของเรา
    """
    from src.seed_variance import molecule_spread

    partial = molecule_spread({42: -10.0, 43: -10.2})
    assert partial.n == 2


def test_ranking_stability_uses_spearman():
    """
    วัดว่าลำดับภายในกลุ่มที่เลือกมาเปลี่ยนไปแค่ไหนเมื่อเปลี่ยน seed

    ใช้ affinity ดิบ ไม่ใช่เปอร์เซ็นไทล์ เพราะเปอร์เซ็นไทล์ต้องใช้ชุดสาร
    อ้างอิงที่ dock ด้วย seed เดียวกัน ซึ่งจะเพิ่มงานอีกหลายพันงาน
    """
    from src.seed_variance import order_stability

    same = order_stability({10: {42: -11.0, 43: -11.0},
                            11: {42: -9.0, 43: -9.0},
                            12: {42: -10.0, 43: -10.0}}, base_seed=42)
    assert same[43] == pytest.approx(1.0)

    flipped = order_stability({10: {42: -11.0, 43: -9.0},
                               11: {42: -9.0, 43: -11.0},
                               12: {42: -10.0, 43: -10.0}}, base_seed=42)
    assert flipped[43] == pytest.approx(-1.0)


def test_cli_knows_the_step():
    from src.cli import STEPS

    assert any(name == "seed-variance" for name, _m, _d in STEPS)


# ===========================================================================
# 4. 🔴 ขอบเขตของ receptor และการปฏิเสธผลที่ยังไม่มีข้อมูล
# ===========================================================================

def test_braf_is_not_part_of_seed_variance():
    """
    🔴 B-RAF เป็นตัวชี้วัดเสริม ไม่ได้อยู่ในการจัดอันดับ

    ข้อเสนอ 6.3 ข้อ 8 ให้ตรวจความสม่ำเสมอของ "โมเลกุลที่ได้รับการคัดเลือก"
    ซึ่งคัดเลือกด้วย C-RAF กับ VEGFR2 เท่านั้น

    เคสจริง 5 ธ.ค. 2569: รอบแรกเข้าคิวไป 3 receptor เพราะ braf_1uwh
    ก็เป็นชุดที่ 1 เหมือนกัน ทำให้งานโตจาก ~820 เป็น 1,232 งาน
    คิดเป็นเวลาเครื่องที่เสียไปราว 13 CPU-hours กับตัวเลขที่ไม่ได้ใช้
    """
    from src.seed_variance import RANKING_TARGETS, receptors_for_variance

    config = {"receptors": {
        "craf_model": {"target": "CRAF", "set": 1, "center": [0, 0, 0]},
        "vegfr2_4asd": {"target": "VEGFR2", "set": 1, "center": [0, 0, 0]},
        "braf_1uwh": {"target": "BRAF", "set": 1, "center": [0, 0, 0]},
        "vegfr2_3wzd": {"target": "VEGFR2", "set": 2, "center": [0, 0, 0]},
    }}

    assert RANKING_TARGETS == frozenset({"CRAF", "VEGFR2"})
    assert receptors_for_variance(config) == ["craf_model", "vegfr2_4asd"]


def test_a_receptor_without_a_box_is_skipped():
    from src.seed_variance import receptors_for_variance

    config = {"receptors": {
        "craf_model": {"target": "CRAF", "set": 1, "center": None},
        "vegfr2_4asd": {"target": "VEGFR2", "set": 1, "center": [0, 0, 0]},
    }}
    assert receptors_for_variance(config) == ["vegfr2_4asd"]


def test_a_report_with_no_complete_molecule_is_refused():
    """
    🔴 "ครบทุก seed 0 จาก 98" ไม่ใช่ผล มันคือยังไม่ได้รัน

    เคสจริง: รายงานพิมพ์ตารางออกมาสวยงามพร้อมเขียนไฟล์ผล ทั้งที่ยังไม่มี
    คะแนนของ seed ไหนนอกจาก seed เดิมเลย ถ้าปล่อยไว้จะมีไฟล์ผลที่ดู
    เหมือนทำแล้วแต่ว่างเปล่า แล้วเอาไปอ้างในเล่มไม่ได้
    """
    from src.seed_variance import ReceptorVariance, guard_has_data

    with pytest.raises(SetupError) as exc:
        guard_has_data([ReceptorVariance(receptor="craf_model",
                                         n_molecules=98, n_complete=0)])
    assert "dock" in str(exc.value)


def test_a_report_with_some_complete_molecules_passes():
    from src.seed_variance import ReceptorVariance, guard_has_data

    guard_has_data([ReceptorVariance(receptor="craf_model",
                                     n_molecules=98, n_complete=12)])


# ===========================================================================
# 5. ความละเอียดของอันดับ — ตัวเลขที่ทำให้ค่า sd มีความหมาย
# ===========================================================================

def test_rank_resolution_counts_how_far_apart_two_molecules_must_be():
    """
    🔴 ค่า sd เดี่ยว ๆ แปลความไม่ได้ ต้องเทียบกับความต่างระหว่างโมเลกุล

    ส่วนเบี่ยงเบน 0.264 kcal/mol จะมากหรือน้อย ขึ้นกับว่าโมเลกุลที่เรา
    จัดอันดับต่างกันแค่ไหน ถ้าโมเลกุลที่อยู่ติดกันในอันดับต่างกันแค่
    0.020 kcal/mol แปลว่าอันดับนั้นแยกกันไม่ได้เลย

    ฟังก์ชันนี้ตอบว่า "ต้องห่างกันกี่อันดับ ค่าถึงจะต่างกันจริง"
    ซึ่งเป็นตัวเลขที่เอาไปเขียนในเล่มได้ตรง ๆ
    """
    from src.seed_variance import rank_resolution

    # ค่าห่างกันทีละ 1.0 ส่วน noise เล็กมาก -> ห่างกันอันดับเดียวก็พอ
    assert rank_resolution([float(i) for i in range(20)], noise_sd=0.01) == 1

    # ค่าห่างกันทีละ 0.01 ส่วน noise ใหญ่ -> ต้องห่างกันหลายอันดับ
    far = rank_resolution([0.01 * i for i in range(100)], noise_sd=0.25)
    assert far > 20


def test_rank_resolution_returns_none_when_nothing_is_separable():
    """
    ถ้าไม่มีคู่ไหนต่างกันเกิน noise เลย ต้องบอกว่าแยกไม่ได้
    ไม่ใช่คืนตัวเลขที่ดูเหมือนตอบได้
    """
    from src.seed_variance import rank_resolution

    assert rank_resolution([1.0, 1.0, 1.0, 1.0], noise_sd=0.5) is None


def test_rank_resolution_needs_enough_molecules():
    from src.seed_variance import rank_resolution

    assert rank_resolution([1.0], noise_sd=0.1) is None


def test_the_report_says_the_top_k_cannot_be_separated():
    """
    🔴 ถ้าต้องห่างกันมากกว่า K อันดับ แปลว่าทั้ง K อันดับแรกแยกกันไม่ได้

    ผลจริง 5 ธ.ค. 2569: ต้องห่างกัน 27 อันดับ ส่วน K = 20
    แปลว่าใน 20 อันดับแรก ไม่มีคู่ไหนที่บอกได้ว่าตัวไหนดีกว่าตัวไหน
    การนำเสนอว่า "อันดับ 1 ดีกว่าอันดับ 2" จึงไม่มีหลักฐานรองรับ
    """
    from src.seed_variance import ReceptorVariance, format_report

    rep = ReceptorVariance(receptor="craf_model", n_molecules=98,
                           n_complete=98, mean_sd=0.264, max_range=2.861,
                           worst_molecule=1016, rank_resolution=27)
    text = format_report([rep], seeds=[42, 43, 44, 45, 46], k=20)

    assert "27" in text
    assert "แยกกันไม่ได้" in text


def test_report_computes_the_numbers_that_make_the_sd_readable():
    """
    🔴 "ส่วนเบี่ยงเบน 0.264 kcal/mol" ตอบไม่ได้ว่ามากหรือน้อย

    ต้องมีตัวหาร: โมเลกุลที่เราจัดอันดับต่างกันแค่ไหน (between_sd)
    และโมเลกุลที่อยู่ติดกันในอันดับต่างกันแค่ไหน (median_gap)
    สองค่านี้เคยคิดด้วยมือแล้วเขียนลงเอกสารผลและอภิปรายคลาดจากค่าจริง
    จึงต้องคำนวณไว้ในรายงาน ไม่ใช่ให้ใครคิดเอง
    """
    from src.seed_variance import summarise

    # ค่าเฉลี่ยต่อโมเลกุลคือ -10, -9, -8 -> sd ระหว่างโมเลกุล = 1.0
    # ช่องว่างของอันดับที่ติดกันคือ 1.0 กับ 1.0 -> มัธยฐาน 1.0
    scores = {
        1: {42: -10.0, 43: -10.0},
        2: {42: -9.0, 43: -9.0},
        3: {42: -8.0, 43: -8.0},
    }
    rep = summarise("craf_model", scores, seeds=[42, 43], base_seed=42)

    assert rep.n_complete == 3
    assert rep.between_sd == pytest.approx(1.0)
    assert rep.median_gap == pytest.approx(1.0)


def test_those_numbers_appear_in_the_printed_report():
    """ถ้าคำนวณแล้วไม่พิมพ์ออกมา ก็ไม่มีใครได้ใช้"""
    from src.seed_variance import summarise, format_report

    scores = {
        1: {42: -10.0, 43: -10.2},
        2: {42: -9.0, 43: -9.1},
        3: {42: -8.0, 43: -8.3},
    }
    rep = summarise("craf_model", scores, seeds=[42, 43], base_seed=42)
    text = format_report([rep], seeds=[42, 43], k=20)

    assert "ส่วนเบี่ยงเบนระหว่างโมเลกุล" in text
    assert "มัธยฐานผลต่างของอันดับที่ติดกัน" in text
    assert "ความผันผวนคิดเป็นสัดส่วนเท่าไร" in text
