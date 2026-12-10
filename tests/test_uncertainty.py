# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/uncertainty.py — งบประมาณความไม่แน่นอน

โมดูลนี้ตอบคำถามว่า "ไม่สัมพันธ์จริง หรือวัดไม่แม่นพอ" ถ้าคำนวณผิด
คำตอบจะกลับทิศโดยที่ตัวเลขยังดูสมเหตุสมผล จึงต้องมีเทสต์ที่ตรึงทิศไว้
"""

from __future__ import annotations

import json
import math

import pytest

from src.errors import SetupError
from src.uncertainty import (
    ScoreSet,
    attenuate,
    build_budget,
    detectable_rho,
    disattenuate,
    noise_from_reliability,
    power_at,
    read_seed_sigma,
    read_surrogate_rmse,
    reliability_from_noise,
    required_n,
    rspi_from_affinities,
    simulate_rspi_reliability,
    structure_shared_variance,
)


# ===========================================================================
# reliability
# ===========================================================================

def test_no_noise_means_perfect_reliability():
    assert reliability_from_noise(1.0, 0.0) == 1.0


def test_noise_as_large_as_the_signal_leaves_no_reliability():
    """noise เท่ากับความแปรปรวนที่สังเกตได้ทั้งหมด -> ไม่มีสัญญาณเหลือ"""
    assert reliability_from_noise(1.0, 1.0) == 0.0


def test_reliability_never_goes_negative():
    """
    🔴 noise ที่ประมาณได้อาจใหญ่กว่าความแปรปรวนที่สังเกตได้ เพราะมาจาก
    ชุดข้อมูลอื่น ถ้าปล่อยให้ติดลบ √R จะกลายเป็นจำนวนจินตภาพแล้วพัง
    """
    assert reliability_from_noise(1.0, 5.0) == 0.0


def test_reliability_is_half_when_noise_variance_equals_signal_variance():
    r = reliability_from_noise(math.sqrt(2.0), 1.0)
    assert r == pytest.approx(0.5)


def test_observed_sd_must_be_positive():
    with pytest.raises(ValueError):
        reliability_from_noise(0.0, 0.1)


def test_noise_from_reliability_is_the_inverse():
    sd, r = 1.3, 0.42
    noise = noise_from_reliability(sd, r)
    assert reliability_from_noise(sd, noise) == pytest.approx(r)


def test_perfect_reliability_implies_no_noise():
    assert noise_from_reliability(2.0, 1.0) == pytest.approx(0.0)


def test_reliability_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        noise_from_reliability(1.0, 0.0)
    with pytest.raises(ValueError):
        noise_from_reliability(1.0, 1.5)


# ===========================================================================
# การกดของสหสัมพันธ์
# ===========================================================================

def test_disattenuation_raises_the_correlation():
    """ρ ที่แก้การกดแล้ว ต้องใหญ่กว่าหรือเท่ากับ ρ ที่สังเกตได้เสมอ"""
    assert disattenuate(0.2, 0.5, 0.5) > 0.2


def test_disattenuate_and_attenuate_are_inverses():
    rho, rx, ry = 0.196, 0.436, 0.552
    assert attenuate(disattenuate(rho, rx, ry), rx, ry) == pytest.approx(rho)


def test_perfect_reliability_changes_nothing():
    assert disattenuate(0.31, 1.0, 1.0) == pytest.approx(0.31)


def test_disattenuation_keeps_the_sign():
    """🔴 ห้ามเปลี่ยนทิศ ถ้า ρ ติดลบ ค่าที่แก้แล้วต้องยังติดลบ"""
    assert disattenuate(-0.25, 0.5, 0.5) < 0


def test_zero_reliability_is_not_a_division_by_zero():
    assert math.isnan(disattenuate(0.2, 0.0, 0.5))


# ===========================================================================
# กำลังการทดสอบ
# ===========================================================================

def test_smaller_effects_need_more_compounds():
    assert required_n(0.1) > required_n(0.3) > required_n(0.6)


def test_required_n_matches_the_textbook_value():
    """ρ = 0.3 ที่กำลัง 80% ต้องได้ราว 85 สาร (ค่าในตำราคือ 84-85)"""
    assert required_n(0.3) == pytest.approx(85.0, abs=1.5)


def test_an_effect_of_exactly_zero_can_never_be_detected():
    assert required_n(0.0) == float("inf")


def test_power_rises_with_n():
    assert power_at(0.2, 20) < power_at(0.2, 100) < power_at(0.2, 500)


def test_power_at_the_detectable_boundary_is_about_half():
    """
    ที่ขนาดผลเท่ากับขอบนัยสำคัญพอดี กำลังต้องอยู่ราว 50%
    เพราะค่าที่วัดได้มีโอกาสตกสองฝั่งของขอบเท่า ๆ กัน
    """
    n = 43
    assert power_at(detectable_rho(n), n) == pytest.approx(0.5, abs=0.02)


def test_detectable_rho_falls_as_n_grows():
    assert detectable_rho(20) > detectable_rho(43) > detectable_rho(200)


def test_the_projects_own_numbers_are_underpowered():
    """
    🔴 ตรึงข้อสรุปหลักไว้ — ที่ n = 43 และ ρ = 0.196 กำลังต้องต่ำกว่า 30%
    ถ้าเทสต์นี้พัง แปลว่าสูตรกำลังเปลี่ยน แล้วข้อสรุปของบทอภิปรายจะผิด
    """
    assert power_at(0.196, 43) < 0.30
    assert required_n(0.196) > 150


# ===========================================================================
# ท่อเปอร์เซ็นไทล์ -> RSPI
# ===========================================================================

def _toy() -> ScoreSet:
    """ชุดเล็ก ๆ ที่คำนวณด้วยมือได้"""
    return ScoreSet(
        affinity_craf=[-10.0, -9.0, -8.0, -7.0],
        affinity_vegfr2=[-7.0, -8.0, -9.0, -10.0],
        reference_craf=[-10.0, -9.0, -8.0, -7.0],
        reference_vegfr2=[-10.0, -9.0, -8.0, -7.0],
        delta_pIC50=[2.0, 1.0, -1.0, -2.0],
    )


def test_rspi_is_positive_when_craf_binds_better_than_vegfr2():
    """
    🔴 ทิศของ RSPI — คะแนน C-RAF ที่ติดลบมากกว่า (จับดีกว่า) ต้องให้
    เปอร์เซ็นไทล์สูง และ RSPI ต้องเป็นบวกเมื่อเลือกจำเพาะต่อ C-RAF
    ถ้าทิศกลับ ข้อสรุปของทั้งโครงงานจะกลับด้าน
    """
    rspi = rspi_from_affinities(_toy())
    assert rspi[0] > 0        # จับ C-RAF ดีสุด จับ VEGFR2 แย่สุด
    assert rspi[-1] < 0       # กลับกัน
    assert rspi == sorted(rspi, reverse=True)


def test_no_noise_gives_reliability_one_without_simulating():
    assert simulate_rspi_reliability(_toy(), 0.0, 0.0, rounds=5, seed=1) == 1.0


def test_more_noise_lowers_reliability():
    s = ScoreSet(
        affinity_craf=[-11.0 + 0.3 * i for i in range(30)],
        affinity_vegfr2=[-11.0 + 0.3 * ((i * 7) % 30) for i in range(30)],
        reference_craf=[-11.0 + 0.2 * i for i in range(40)],
        reference_vegfr2=[-11.0 + 0.2 * i for i in range(40)],
        delta_pIC50=[float(i % 5) for i in range(30)],
    )
    low = simulate_rspi_reliability(s, 0.1, 0.1, rounds=60, seed=7)
    high = simulate_rspi_reliability(s, 1.5, 1.5, rounds=60, seed=7)
    assert low > high


def test_reliability_stays_inside_zero_and_one():
    s = _toy()
    r = simulate_rspi_reliability(s, 3.0, 3.0, rounds=40, seed=3)
    assert 0.0 <= r <= 1.0


# ===========================================================================
# การอ่านขนาด noise จากไฟล์ผล
# ===========================================================================

def test_seed_sigma_is_read_per_receptor(tmp_path):
    p = tmp_path / "sv.json"
    p.write_text(json.dumps({"receptors": [
        {"receptor": "craf_model", "mean_sd": 0.264},
        {"receptor": "vegfr2_4asd", "mean_sd": 0.248}]}), encoding="utf-8")
    assert read_seed_sigma(p) == {"craf_model": 0.264, "vegfr2_4asd": 0.248}


def test_missing_seed_variance_says_what_to_run(tmp_path):
    with pytest.raises(SetupError) as exc:
        read_seed_sigma(tmp_path / "nope.json")
    assert "seed-variance" in str(exc.value)


def test_a_seed_variance_file_without_results_is_an_error(tmp_path):
    p = tmp_path / "sv.json"
    p.write_text(json.dumps({"receptors": []}), encoding="utf-8")
    with pytest.raises(SetupError):
        read_seed_sigma(p)


def test_surrogate_rmse_takes_the_best_model(tmp_path):
    p = tmp_path / "ml.json"
    p.write_text(json.dumps({"results": [
        {"metrics": {"rmse": {"value": 0.71}}},
        {"metrics": {"rmse": {"value": 0.59}}}]}), encoding="utf-8")
    assert read_surrogate_rmse(p) == 0.59


def test_a_missing_ml_benchmark_is_not_fatal(tmp_path):
    """surrogate อยู่นอกงบประมาณ ขาดได้โดยไม่ล้มทั้งคำสั่ง"""
    assert read_surrogate_rmse(tmp_path / "nope.json") is None


# ===========================================================================
# ความแปรปรวนร่วมระหว่างสองโครงสร้าง
# ===========================================================================

def test_identical_structures_share_all_their_variance():
    a = {str(i): float(i) for i in range(30)}
    r, sd, n = structure_shared_variance(a, dict(a))
    assert r == pytest.approx(1.0)
    assert n == 30


def test_only_molecules_docked_in_both_structures_are_used():
    a = {str(i): float(i) for i in range(30)}
    b = {str(i): float(i) for i in range(10, 30)}
    _r, _sd, n = structure_shared_variance(a, b)
    assert n == 20


def test_too_few_shared_molecules_is_an_error():
    """🔴 r จาก 5 โมเลกุลไม่มีความหมาย ต้องฟ้อง ไม่ใช่คืนเลขสวย ๆ"""
    a = {str(i): float(i) for i in range(5)}
    with pytest.raises(SetupError):
        structure_shared_variance(a, dict(a))


# ===========================================================================
# งบประมาณทั้งก้อน
# ===========================================================================

def _budget_inputs():
    from src.uncertainty import NoiseSource
    rows = 40
    s = ScoreSet(
        affinity_craf=[-11.0 + 0.1 * i for i in range(rows)],
        affinity_vegfr2=[-11.0 + 0.1 * ((i * 13) % rows) for i in range(rows)],
        reference_craf=[-11.5 + 0.1 * i for i in range(50)],
        reference_vegfr2=[-11.5 + 0.1 * i for i in range(50)],
        delta_pIC50=[1.4 * math.sin(i) for i in range(rows)],
    )
    sources = [
        NoiseSource("seed", "ความสุ่มของ docking", 0.26, 0.25, "ทดสอบ"),
        NoiseSource("struct", "โครงสร้างโปรตีน", 0.73, 0.73, "ทดสอบ"),
        NoiseSource("surrogate", "โมเดลทำนาย", 0.59, 0.59, "ทดสอบ",
                    in_budget=False),
    ]
    return s, sources


def test_variance_shares_cover_exactly_the_sources_in_the_budget():
    """
    🔴 สัดส่วนต้องรวมได้ 1 โดยนับเฉพาะแหล่งที่อยู่ในงบ
    ถ้า surrogate หลุดเข้ามา จะนับซ้ำกับคะแนนที่จัดอันดับจริง
    """
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    shares = [x.variance_share for x in b.sources
              if x.variance_share is not None]
    assert len(shares) == 2
    assert sum(shares) == pytest.approx(1.0)
    out = {x.name: x.variance_share for x in b.sources}
    assert out["surrogate"] is None


def test_the_structure_source_dominates_the_budget():
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    share = {x.name: x.variance_share for x in b.sources}
    assert share["struct"] > share["seed"] * 5


def test_every_source_gets_a_reliability_including_ones_outside_the_budget():
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    assert all(x.reliability_rspi is not None for x in b.sources)


def test_removing_noise_always_needs_fewer_compounds():
    """
    🔴 ตรึงทิศของตารางสถานการณ์ — ยิ่งตัด noise ออก n ที่ต้องมียิ่งน้อย
    ถ้าทิศกลับ ข้อเสนอแนะเชิงวิศวกรรมในบทอภิปรายจะชี้ผิดทาง
    """
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    first = b.scenarios[0]["required_n"]
    last = b.scenarios[-1]["required_n"]
    assert last < first
    assert b.scenarios[-1]["name"].startswith("ถ้าวัดได้แม่นสมบูรณ์")


def test_the_perfect_scenario_reproduces_the_disattenuated_rho():
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    assert b.scenarios[-1]["rho"] == pytest.approx(b.rho_true)


def test_the_observed_scenario_reproduces_the_measured_rho():
    """
    🔴 สถานการณ์แรกต้องได้ ρ เท่าที่วัดมาจริง ไม่งั้นแปลว่าการแก้การกด
    กับการกดกลับ ไม่ได้ใช้ reliability ชุดเดียวกัน
    """
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    assert b.scenarios[0]["rho"] == pytest.approx(0.196, abs=1e-9)


def test_activity_reliability_uses_root_two_for_a_difference():
    """
    🔴 ΔpIC50 เป็นผลต่างของสองการวัด noise จึงเป็น σ·√2 ไม่ใช่ σ
    ถ้าลืม √2 จะประเมิน reliability ของฝั่งฤทธิ์สูงเกินจริง
    """
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    expected = reliability_from_noise(b.sd_delta_pIC50, 0.68 * math.sqrt(2))
    assert b.reliability_activity == pytest.approx(expected)


def test_the_confidence_interval_is_carried_through_the_correction():
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    assert b.rho_true_lo < b.rho_true < b.rho_true_hi
    assert b.rho_true_lo < 0 < b.rho_true_hi, "ยังต้องคร่อมศูนย์อยู่"


def test_the_required_reliability_is_higher_than_what_we_have():
    """ข้อสรุปหลักของโมดูล — ความแม่นที่ต้องมี สูงกว่าที่มีอยู่"""
    s, sources = _budget_inputs()
    b = build_budget(s, sources, 0.196, (-0.10, 0.46), 0.68, rounds=30, seed=1)
    have = b.reliability_score * b.reliability_activity
    assert b.reliability_needed > have


# ===========================================================================
# เพดานของข้อมูลสาธารณะ
# ===========================================================================

def _ic50_file(path, keys):
    path.write_text(
        "inchikey,pIC50\n" + "".join("{},7.0\n".format(k) for k in keys),
        encoding="utf-8")
    return path


def test_the_ceiling_counts_only_compounds_measured_on_every_target(tmp_path):
    """
    🔴 เพดานคือ "ครบทุกเป้าหมาย" ไม่ใช่ผลรวม สารที่มีข้อมูลเป้าหมายเดียว
    ใช้ตรวจความจำเพาะไม่ได้ ถ้านับรวมจะได้เพดานสูงเกินจริงหลายสิบเท่า
    """
    from src.uncertainty import public_data_ceiling

    a = _ic50_file(tmp_path / "a.csv", ["K1", "K2", "K3", "K4"])
    b = _ic50_file(tmp_path / "b.csv", ["K3", "K4", "K5"])
    shared, per_target = public_data_ceiling([a, b])
    assert shared == 2
    assert per_target == [4, 3]


def test_the_ceiling_can_be_zero_without_crashing(tmp_path):
    from src.uncertainty import public_data_ceiling

    a = _ic50_file(tmp_path / "a.csv", ["K1"])
    b = _ic50_file(tmp_path / "b.csv", ["K2"])
    assert public_data_ceiling([a, b])[0] == 0


def test_a_missing_ic50_file_says_which_step_to_run(tmp_path):
    from src.uncertainty import public_data_ceiling

    with pytest.raises(SetupError) as exc:
        public_data_ceiling([tmp_path / "nope.csv"])
    assert "etl-chembl" in str(exc.value)


def test_the_projects_real_ceiling_is_far_below_what_the_test_needs():
    """
    🔴 ตรึงข้อเท็จจริงที่เป็นแกนของบทอภิปราย — ข้อมูลสาธารณะที่มีครบ
    ทั้งสองเป้าหมาย น้อยกว่า n ที่ต้องใช้จับ ρ ที่วัดได้ (202 สาร) มาก
    ถ้า ChEMBL รุ่นใหม่ทำให้เทสต์นี้พัง แปลว่าต้องเขียนบทอภิปรายใหม่
    """
    from src.uncertainty import public_data_ceiling

    shared, _per = public_data_ceiling([
        "data/processed/chembl/RAF1_ic50.csv",
        "data/processed/chembl/KDR_ic50.csv"])
    assert shared < required_n(0.196)


# ===========================================================================
# ตัวกวน — ขนาดโมเลกุล
# ===========================================================================

def test_residualising_on_itself_leaves_nothing():
    """🔴 ถอดตัวแปรออกจากตัวมันเอง ต้องเหลือศูนย์ ไม่ใช่เหลือค่าเดิม"""
    from src.uncertainty import residualise

    x = [1.0, 4.0, 9.0, 16.0, 25.0]
    assert all(abs(v) < 1e-9 for v in residualise(x, x))


def test_residualising_on_an_unrelated_variable_keeps_the_spread():
    from src.uncertainty import residualise
    import statistics

    y = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    x = [1.0] * len(y)                       # ไม่มีความแปรปรวนเลย
    out = residualise(y, x)
    assert statistics.stdev(out) == pytest.approx(statistics.stdev(y))


def test_residualising_removes_a_perfect_linear_trend():
    from src.uncertainty import residualise

    x = [float(i) for i in range(10)]
    y = [2.5 * v + 7.0 for v in x]
    assert all(abs(v) < 1e-9 for v in residualise(y, x))


def test_residualise_rejects_mismatched_lengths():
    from src.uncertainty import residualise

    with pytest.raises(ValueError):
        residualise([1.0, 2.0, 3.0], [1.0, 2.0])


def _confounder_inputs(n=40):
    """
    สร้างข้อมูลที่ "ขนาด" เป็นตัวกวนโดยตั้งใจ

    คะแนนทั้งสองเป้าหมายขึ้นกับขนาดเป็นหลัก ส่วนฤทธิ์จริงไม่ขึ้นกับขนาด
    ของจริงจึงต้องเห็นสหสัมพันธ์ข้ามเป้าหมายก่อนถอดขนาด และหายไปหลังถอด
    """
    size = [20.0 + 0.5 * i for i in range(n)]
    # คะแนนเป็นขนาดล้วน ๆ บวกการกวนเล็กน้อย
    pc = [s * 2.0 + 0.2 * (i % 3) for i, s in enumerate(size)]
    pv = [s * 2.0 + 0.2 * (i % 5) for i, s in enumerate(size)]
    # ฤทธิ์จริงก็ขึ้นกับขนาดด้วย บวกส่วนเฉพาะเป้าหมาย
    a = [0.1 * s + 0.3 * ((i * 7) % 11) for i, s in enumerate(size)]
    b = [0.1 * s + 0.3 * ((i * 5) % 13) for i, s in enumerate(size)]
    return pc, pv, a, b, size


def test_the_cross_talk_row_collapses_once_size_is_removed():
    """
    🔴 ข้อสรุปหลักของหัวข้อ 4.4.2 — ถ้าคะแนนเป็นขนาดล้วน ๆ
    สหสัมพันธ์ข้ามเป้าหมายต้องหายไปเมื่อถอดขนาดออก
    """
    from src.uncertainty import analyse_size_confounder

    pc, pv, a, b, size = _confounder_inputs()
    rows = {r.name: r for r in analyse_size_confounder(
        pc, pv, a, b, size, rounds=50, seed=1)}
    cross = rows["craf_cross_talk"]
    assert abs(cross.rho_size_corrected) < abs(cross.rho)


def test_every_pair_is_reported_before_and_after():
    from src.uncertainty import analyse_size_confounder

    pc, pv, a, b, size = _confounder_inputs()
    rows = analyse_size_confounder(pc, pv, a, b, size, rounds=50, seed=1)
    assert {r.name for r in rows} == {
        "craf_on_target", "vegfr2_on_target", "craf_cross_talk",
        "vegfr2_cross_talk", "rspi_vs_delta"}
    assert all(r.rho == r.rho for r in rows)


def test_excludes_zero_reads_the_raw_interval_not_the_corrected_one():
    """
    🔴 ธง * ในรายงานต้องอ้างช่วงของค่าที่วัดได้จริง ไม่ใช่ค่าที่แก้แล้ว
    เพราะค่าที่แก้แล้วเป็น post-hoc ถ้าติดธงจะอ่านเหมือนผลหลัก
    """
    from src.uncertainty import ConfounderRow

    row = ConfounderRow("x", "x", 0.5, 0.2, 0.7, 0.1, -0.3, 0.4)
    assert row.excludes_zero is True
    row2 = ConfounderRow("x", "x", 0.1, -0.2, 0.4, 0.9, 0.8, 0.95)
    assert row2.excludes_zero is False
