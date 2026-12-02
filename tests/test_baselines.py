# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/baselines.py (ตอนที่ 9)

จุดที่เทสต์เหล่านี้ตั้งใจจับ คือความผิดพลาดที่ทำให้ "การเปรียบเทียบ"
ไม่ยุติธรรม ซึ่งอันตรายกว่าบั๊กธรรมดา เพราะผลลัพธ์ยังออกมาเป็นตัวเลข
ที่ดูสมเหตุสมผลทุกอย่าง แต่ข้อสรุปที่ได้จะผิดทั้งหมด
"""

from __future__ import annotations

import json

import pytest

from src.baselines import (
    METHOD_ORDER,
    BaselineReport,
    Selection,
    add_tanimoto,
    count_passing,
    format_report,
    run_baselines,
    select_random,
    select_top,
    validate_fairness,
    weighted_score,
    write_report,
)
from src.db import load_config
from src.errors import SetupError

CONFIG = load_config("config/config.yaml")

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
OTHER = "c1ccc(NC(=O)Nc2ccccc2)cc1"


def make_rows(n: int = 60) -> list[dict]:
    """
    กลุ่มผู้สมัครปลอมที่คุมค่าได้ทุกตัว

    ออกแบบให้แต่ละวิธีเลือกคนละชุดจริง ๆ ไม่งั้นเทสต์จะผ่านโดยบังเอิญ
      - percentile_craf   ไล่ขึ้นเป็นระเบียบ
      - percentile_vegfr2 กระจายแบบคงที่ ไม่ขึ้นกับ craf
      - จึงมีทั้งตัวที่ดีทั้งคู่ ตัวที่ต้องแลกกัน และตัวที่แย่ทั้งคู่
        ซึ่งเป็นหัวใจของปัญหาหลายวัตถุประสงค์
    """
    rows = []
    for i in range(n):
        craf = 100.0 * i / (n - 1)
        # กระจาย VEGFR2 แบบคงที่ (ไม่สุ่ม) ให้เกิดทั้งตัวที่ดีทั้งคู่
        # ตัวที่แลกกัน และตัวที่แย่ทั้งคู่ เหมือนข้อมูลจริงที่เป็นกลุ่มเมฆ
        # ถ้าให้ craf กับ vegfr2 ไล่ขึ้นพร้อมกันเป๊ะ จะไม่มีตัวไหนผ่านเกณฑ์เลย
        # แล้วเทสต์ที่นับตัวผ่านเกณฑ์จะผ่านโดยไม่ได้ทดสอบอะไร
        vegfr2 = 100.0 * ((i * 37) % n) / (n - 1)
        rows.append({
            "molecule_id": i + 1,
            "smiles": SORAFENIB if i % 2 == 0 else OTHER,
            "percentile_craf": round(craf, 2),
            "percentile_vegfr2": round(vegfr2, 2),
            "rspi": round(craf - vegfr2, 2),
            "passes": int(craf >= 50.0 and vegfr2 < 50.0),
            "front_rank": 1 if i < 10 else 2,
            "crowding": 0.0,
        })
    return rows


# ===========================================================================
# 🔴 กติกาที่ห้ามละเมิด: กลุ่มเดียวกัน จำนวนเท่ากัน
# ===========================================================================

def test_every_method_picks_the_same_number():
    """
    🔴 ถ้าวิธีหนึ่งเลือก 10 ตัวแต่อีกวิธีเลือก 7 ตัว การเทียบไม่ยุติธรรม
    และ Recall@K ในตอนที่ 10 จะเอนเข้าข้างวิธีที่เลือกมากกว่าโดยอัตโนมัติ
    """
    report = run_baselines(make_rows(), CONFIG)
    for k in report.k_values:
        # constraint_only เลือกได้เฉพาะจากตัวที่ผ่านเงื่อนไข ถ้ามีน้อยกว่า K
        # มันเลือกครบไม่ได้จริง ๆ ซึ่งเป็นข้อจำกัดของวิธี ไม่ใช่บั๊ก
        sizes = {len(s.molecule_ids) for s in report.selections
                 if s.k == k and s.method != "constraint_only"}
        assert sizes == {k}, "K={} ได้จำนวนไม่เท่ากัน: {}".format(k, sizes)

        for s in report.selections:
            if s.k == k and s.method == "constraint_only":
                assert len(s.molecule_ids) == min(k, int(s.detail["n_pool"]))


def test_every_method_picks_from_the_same_pool():
    """🔴 ทุกวิธีต้องหยิบจากกลุ่มเดียวกัน ห้ามมีใครไปหยิบจากที่อื่น"""
    rows = make_rows()
    pool = {r["molecule_id"] for r in rows}
    report = run_baselines(rows, CONFIG)
    for s in report.selections:
        assert set(s.molecule_ids) <= pool, "วิธี {} หยิบสารนอกกลุ่ม".format(s.method)


def test_no_method_picks_the_same_molecule_twice():
    report = run_baselines(make_rows(), CONFIG)
    for s in report.selections:
        assert len(set(s.molecule_ids)) == len(s.molecule_ids)


def test_all_five_baselines_plus_our_method_are_present():
    report = run_baselines(make_rows(), CONFIG)
    got = {s.method for s in report.selections}
    assert got == set(METHOD_ORDER), "ขาดวิธี: {}".format(set(METHOD_ORDER) - got)


def test_validate_fairness_rejects_mismatched_sizes():
    """ตัวตรวจต้องจับได้จริง ไม่ใช่มีไว้เฉย ๆ"""
    report = BaselineReport(pool_size=10, k_values=[5])
    report.selections.append(Selection("pareto", 5, [1, 2, 3, 4, 5]))
    report.selections.append(Selection("random", 5, [1, 2, 3]))      # ขาดไป 2
    with pytest.raises(SetupError, match="ไม่เท่ากับ K"):
        validate_fairness(report)


def test_validate_fairness_rejects_duplicates():
    report = BaselineReport(pool_size=10, k_values=[3])
    report.selections.append(Selection("pareto", 3, [1, 1, 2]))
    with pytest.raises(SetupError, match="ซ้ำ"):
        validate_fairness(report)


def test_k_larger_than_pool_is_clamped_for_everyone():
    """
    ถ้ากลุ่มเล็กกว่า K ทุกวิธีต้องถูกลดเท่ากัน ไม่ใช่บางวิธีลดบางวิธีไม่ลด
    """
    report = run_baselines(make_rows(n=8), CONFIG)
    for s in report.selections:
        assert s.k == 8
        if s.method == "constraint_only":
            assert len(s.molecule_ids) == min(8, int(s.detail["n_pool"]))
        else:
            assert len(s.molecule_ids) == 8
    validate_fairness(report)


# ===========================================================================
# 🔴 ทิศของสองเป้าหมาย
# ===========================================================================

def test_weighted_score_flips_vegfr2_direction():
    """
    🔴 C-RAF ยิ่งสูงยิ่งดี แต่ VEGFR2 ยิ่งต่ำยิ่งดี

    ถ้าบวกตรง ๆ โดยไม่กลับทิศ จะกลายเป็นให้รางวัลตัวที่จับ VEGFR2 แน่น
    ซึ่งตรงข้ามกับเป้าหมายของโครงงาน และจะไม่มีอะไรฟ้องเลย
    เพราะคะแนนยังออกมาเป็นตัวเลขปกติ
    """
    good = {"percentile_craf": 90.0, "percentile_vegfr2": 10.0}   # ที่เราต้องการ
    bad = {"percentile_craf": 90.0, "percentile_vegfr2": 90.0}    # จับทั้งคู่แน่น
    assert weighted_score(good, 0.5) > weighted_score(bad, 0.5)


def test_weight_one_is_craf_only():
    """w=1 ต้องสนใจแค่ C-RAF — ใช้ตรวจว่าสูตรไม่เพี้ยนที่ขอบ"""
    a = {"percentile_craf": 80.0, "percentile_vegfr2": 99.0}
    b = {"percentile_craf": 70.0, "percentile_vegfr2": 1.0}
    assert weighted_score(a, 1.0) > weighted_score(b, 1.0)


def test_weight_zero_is_vegfr2_only():
    a = {"percentile_craf": 99.0, "percentile_vegfr2": 80.0}
    b = {"percentile_craf": 1.0, "percentile_vegfr2": 70.0}
    assert weighted_score(b, 0.0) > weighted_score(a, 0.0)


def test_weighted_sweep_covers_every_weight_in_config():
    report = run_baselines(make_rows(), CONFIG)
    k = report.k_values[0]
    got = {s.detail["weight"] for s in report.selections
           if s.method == "weighted_sum" and s.k == k}
    assert got == set(CONFIG["analysis"]["weighted_sum_weights"])


def test_different_weights_give_different_sets():
    """
    ถ้าทุกน้ำหนักได้ชุดเดียวกัน แปลว่าการกวาดไม่มีความหมาย
    และข้อสรุปที่ว่า 'กวาดครบแล้วยังสู้ Pareto ไม่ได้' จะไม่มีน้ำหนัก
    """
    report = run_baselines(make_rows(), CONFIG)
    k = report.k_values[0]
    sets = {tuple(s.molecule_ids) for s in report.selections
            if s.method == "weighted_sum" and s.k == k}
    assert len(sets) > 1


# ===========================================================================
# การเลือกต้องทำซ้ำได้
# ===========================================================================

def test_selection_is_deterministic_across_runs():
    rows = make_rows()
    a = run_baselines(rows, CONFIG)
    b = run_baselines(rows, CONFIG)
    assert [s.molecule_ids for s in a.selections] == \
           [s.molecule_ids for s in b.selections]


def test_ties_are_broken_by_molecule_id_not_input_order():
    """
    🔴 เปอร์เซ็นไทล์ที่ปัดทศนิยมแล้วเท่ากันเกิดบ่อยมาก
    ถ้าไม่กำหนดกติกาตัดสิน ลำดับจะขึ้นกับลำดับที่ข้อมูลเข้ามา
    รันสองครั้งจากคนละแหล่งจะได้คนละชุด แล้วตัวเลขในรายงานทำซ้ำไม่ได้
    """
    tied = [{"molecule_id": i, "percentile_craf": 50.0} for i in (7, 3, 9, 1)]
    got = select_top(tied, lambda r: r["percentile_craf"], k=2)
    assert got == [1, 3]

    reordered = list(reversed(tied))
    assert select_top(reordered, lambda r: r["percentile_craf"], k=2) == [1, 3]


def test_random_is_reproducible_with_the_same_seed():
    import random as _r
    rows = make_rows()
    a = select_random(rows, 10, _r.Random(42))
    b = select_random(rows, 10, _r.Random(42))
    assert a == b


def test_random_repeats_are_not_all_identical():
    """
    ถ้าสุ่ม 100 ครั้งได้ชุดเดิมหมด แปลว่า seed ถูกตั้งใหม่ทุกครั้ง
    แล้วการกระจายที่ตอนที่ 10 จะใช้ก็จะไม่มีอยู่จริง
    """
    report = run_baselines(make_rows(), CONFIG)
    k = str(report.k_values[0])
    repeats = report.random_repeats[k]
    assert len(repeats) == CONFIG["analysis"]["random_baseline_repeats"]
    assert len({tuple(r) for r in repeats}) > 1


# ===========================================================================
# แต่ละวิธีต้องทำในสิ่งที่ชื่อบอก
# ===========================================================================

def test_craf_only_picks_the_highest_craf():
    rows = make_rows()
    report = run_baselines(rows, CONFIG)
    k = report.k_values[0]
    sel = next(s for s in report.selections
               if s.method == "craf_only" and s.k == k)
    best = sorted(rows, key=lambda r: -r["percentile_craf"])[:k]
    assert set(sel.molecule_ids) == {r["molecule_id"] for r in best}


def test_rspi_only_picks_the_highest_rspi():
    """
    เรียงด้วย rspi_ordered เหมือนวิธีเรา ไม่ใช่ rspi ดิบ

    ถ้า baseline เรียงด้วยค่าดิบแล้วตัวที่ชนกันเป๊ะไปเรียงตามลำดับที่
    บังเอิญใส่เข้ามา ส่วนวิธีเรามีตัวตัดสินเสมอ การเทียบจะไม่ยุติธรรม
    เพราะวิธีเราได้เปรียบจากกติกาที่ baseline ไม่ได้ใช้
    """
    from src.rank import rspi_ordered

    rows = make_rows()
    report = run_baselines(rows, CONFIG)
    k = report.k_values[0]
    sel = next(s for s in report.selections
               if s.method == "rspi_only" and s.k == k)
    best = sorted(rows, key=lambda r: (
        -rspi_ordered(r["percentile_craf"], r["percentile_vegfr2"]),
        r["molecule_id"]))[:k]
    assert sel.molecule_ids == [r["molecule_id"] for r in best]


def test_pareto_follows_the_order_it_was_given():
    """วิธีของเราต้องใช้ลำดับจากตอนที่ 8 ตรง ๆ ไม่จัดเรียงใหม่เอง"""
    rows = make_rows()
    report = run_baselines(rows, CONFIG)
    k = report.k_values[0]
    sel = next(s for s in report.selections if s.method == "pareto" and s.k == k)
    assert sel.molecule_ids == [r["molecule_id"] for r in rows[:k]]


def test_tanimoto_prefers_molecules_similar_to_sorafenib():
    rows = make_rows()
    report = run_baselines(rows, CONFIG)
    k = report.k_values[0]
    sel = next(s for s in report.selections
               if s.method == "tanimoto" and s.k == k)
    # ในข้อมูลทดสอบ ตัวที่ index คู่คือซอราเฟนิบเอง (ความคล้าย = 1.0)
    enriched = {r["molecule_id"]: r for r in add_tanimoto(rows, CONFIG)}
    assert all(enriched[i]["tanimoto"] == pytest.approx(1.0)
               for i in sel.molecule_ids)


def test_tanimoto_of_sorafenib_against_itself_is_one():
    rows = [{"molecule_id": 1, "smiles": SORAFENIB}]
    assert add_tanimoto(rows, CONFIG)[0]["tanimoto"] == pytest.approx(1.0)


def test_unparseable_smiles_gets_zero_similarity_not_a_crash():
    rows = [{"molecule_id": 1, "smiles": "ไม่ใช่ SMILES"},
            {"molecule_id": 2, "smiles": ""}]
    out = add_tanimoto(rows, CONFIG)
    assert [r["tanimoto"] for r in out] == [0.0, 0.0]


# ===========================================================================
# การนับและไฟล์ผลลัพธ์
# ===========================================================================

def test_count_passing_counts_only_selected():
    rows = make_rows()
    passing = [r["molecule_id"] for r in rows if r["passes"]]
    assert count_passing(rows, passing[:3]) == 3
    not_passing = [r["molecule_id"] for r in rows if not r["passes"]]
    assert count_passing(rows, not_passing[:3]) == 0


def test_report_json_round_trips(tmp_path):
    report = run_baselines(make_rows(), CONFIG)
    p = write_report(report, tmp_path / "b.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["pool_size"] == report.pool_size
    assert len(data["selections"]) == len(report.selections)
    assert set(data["random_repeats"]) == set(report.random_repeats)


def test_report_text_lists_every_method():
    report = run_baselines(make_rows(), CONFIG)
    text = format_report(report)
    for method in METHOD_ORDER:
        from src.baselines import METHOD_LABELS
        assert METHOD_LABELS[method][:20] in text


def test_report_says_where_the_verdict_comes_from():
    """
    รายงานต้องไม่ทำให้เข้าใจว่า 'ผ่านเกณฑ์' คือคำตัดสิน
    การตัดสินอยู่ที่ตอนที่ 10 ซึ่งมี bootstrap และช่วงความเชื่อมั่น
    """
    text = format_report(run_baselines(make_rows(), CONFIG))
    assert "ตอนที่ 10" in text


def test_report_warns_that_the_metric_favours_our_method():
    """
    🔴 วิธีของเราเรียงตัวที่ผ่านเกณฑ์ขึ้นก่อนอยู่แล้ว การได้ 100% จึงเป็นผล
    ของนิยาม ไม่ใช่หลักฐานว่าดีกว่า

    ถ้ารายงานไม่บอกเรื่องนี้ ผู้ใช้จะหยิบตัวเลขไปเขียนว่าชนะ แล้วถูกแย้งทันที
    ในวันนำเสนอ — ซึ่งแก้ไม่ทันแล้ว
    """
    text = format_report(run_baselines(make_rows(), CONFIG))
    assert "เข้าข้างวิธีของเรา" in text
    assert "ไม่ใช่หลักฐานว่าดีกว่า" in text


# ===========================================================================
# อินพุตที่ใช้ไม่ได้
# ===========================================================================

def test_empty_pool_is_refused_with_a_readable_message():
    with pytest.raises(SetupError, match="rank"):
        run_baselines([], CONFIG)


def test_missing_column_is_refused_and_names_the_column():
    rows = [{"molecule_id": 1, "smiles": SORAFENIB}]
    with pytest.raises(SetupError) as exc:
        run_baselines(rows, CONFIG)
    assert "percentile_craf" in str(exc.value)


def test_cli_knows_the_baselines_step():
    from src.cli import STEPS
    assert "baselines" in {name for name, _m, _d in STEPS}


# ===========================================================================
# วิธีพื้นฐานแบบกรองเงื่อนไขอย่างเดียว
# ===========================================================================

def test_constraint_only_is_one_of_the_five_baselines():
    """
    🔴 ข้อเสนอข้อ 6.3 ข้อ 7 กำหนดวิธีพื้นฐานไว้ห้าวิธี

    constraint-only สำคัญเป็นพิเศษ เพราะข้อเสนอระบุเหตุผลไว้ชัดว่า
    "เพื่อแยกผลของการกรองด้วยเงื่อนไขออกจากผลของการจัดอันดับแบบ Pareto"

    ถ้าไม่มีวิธีนี้ จะอ้างไม่ได้เลยว่าผลที่ดีมาจากแนวคิด Pareto
    เพราะอาจมาจากการกรองด้วยเงื่อนไขเทียบซอราเฟนิบล้วน ๆ ก็ได้
    """
    from src.baselines import PROPOSAL_BASELINES

    assert "constraint_only" in PROPOSAL_BASELINES
    assert len(PROPOSAL_BASELINES) == 5


def test_constraint_only_picks_only_molecules_that_pass():
    from src.baselines import run_baselines

    rows = make_rows()
    report = run_baselines(rows, CONFIG)
    passing = {int(r["molecule_id"]) for r in rows if int(r["passes"])}

    picks = [s for s in report.selections if s.method == "constraint_only"]
    assert picks, "ไม่มีวิธี constraint_only ในผล"
    for sel in picks:
        assert set(sel.molecule_ids) <= passing, (
            "เลือกโมเลกุลที่ไม่ผ่านเงื่อนไขมาด้วย")
        assert sel.n_passing == len(sel.molecule_ids)


def test_constraint_only_does_not_use_pareto_order():
    """
    🔴 ถ้าเรียงแบบเดียวกับวิธีเรา มันจะไม่ใช่ตัวเทียบอีกต่อไป

    วิธีนี้มีไว้วัดว่า "ถ้ากรองด้วยเงื่อนไขแล้วหยิบมั่ว ๆ จะได้แค่ไหน"
    ถ้าหยิบตามลำดับ Pareto ผลจะออกมาเท่ากับวิธีเราเสมอ แล้วสรุปอะไรไม่ได้เลย
    """
    from src.baselines import run_baselines

    report = run_baselines(make_rows(), CONFIG)
    pareto = {s.k: s.molecule_ids for s in report.selections if s.method == "pareto"}
    cons = {s.k: s.molecule_ids for s in report.selections
            if s.method == "constraint_only"}

    same = [k for k in cons if cons[k] == pareto.get(k)]
    assert not same, "constraint_only ให้ลำดับเดียวกับ pareto ที่ K = {}".format(same)


def test_constraint_only_short_without_a_reason_still_fails():
    """
    🔴 ข้อยกเว้นต้องแคบ ไม่ใช่ใบผ่านทาง

    ถ้ามีตัวผ่านเงื่อนไขมากพอแต่ยังเลือกมาไม่ครบ แปลว่าโค้ดผิด
    ต้องล้มเหมือนวิธีอื่นทุกประการ
    """
    report = BaselineReport(pool_size=100, k_values=[5])
    report.selections.append(Selection("pareto", 5, [1, 2, 3, 4, 5]))
    report.selections.append(
        Selection("constraint_only", 5, [1, 2, 3], detail={"n_pool": 40}))
    with pytest.raises(SetupError, match="ไม่เท่ากับ K"):
        validate_fairness(report)


def test_constraint_only_short_because_the_pool_is_small_is_allowed():
    report = BaselineReport(pool_size=100, k_values=[5])
    report.selections.append(Selection("pareto", 5, [1, 2, 3, 4, 5]))
    report.selections.append(
        Selection("constraint_only", 5, [1, 2, 3], detail={"n_pool": 3}))
    validate_fairness(report)          # ต้องไม่ล้ม
