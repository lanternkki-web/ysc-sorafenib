# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/rspi_alpha.py — RSPI แบบถ่วงน้ำหนัก และการวัดจุดอ่อนของสูตรเดิม

ที่มา
---------------------------------------------------------------------------
อาจารย์ที่ปรึกษาชี้จุดอ่อนของสูตร RSPI เดิมในการประชุม 30 พ.ย. 2569 ว่า

    RSPI = percentile_CRAF - percentile_VEGFR2

ให้คู่ (90, 80) กับ (30, 20) ได้ค่าเท่ากันคือ 10 ทั้งที่ตัวแรกจับ C-RAF
ได้ดีกว่ามาก เพราะผลต่างให้น้ำหนักสองเป้าหมายเท่ากัน

🔴 ทางแก้ที่อาจารย์เสนอ (หารด้วย VEGFR2) ทำให้อันดับกลับทาง
---------------------------------------------------------------------------
    (P_C - P_V) / P_V = P_C/P_V - 1

ซึ่งเท่ากับจัดอันดับด้วย "อัตราส่วน" P_C ต่อ P_V ยิ่ง P_V เล็กยิ่งได้เปรียบ
โดยไม่สนว่า P_C สูงจริงหรือไม่ ผลคือ (30, 20) ขึ้นมาเป็นอันดับหนึ่ง
ซึ่งตรงข้ามกับที่ต้องการ จึงใช้สูตรถ่วงน้ำหนักแทน

    RSPI(alpha) = alpha * P_CRAF - (1 - alpha) * P_VEGFR2     โดย 0.5 <= alpha <= 1

🔴 ข้อบังคับที่ห้ามพลาด: alpha = 0.5 ต้องให้อันดับเดิมเป๊ะ
---------------------------------------------------------------------------
สูตร RSPI ถูกประกาศไว้ล่วงหน้าในข้อเสนอโครงการข้อ 6.3.3 การเปลี่ยนสูตร
แล้วรายงานเฉพาะสูตรใหม่คือการเลือกเกณฑ์หลังเห็นผล ซึ่งทำให้ผลไม่น่าเชื่อถือ

alpha = 0.5 ให้ 0.5 * (P_C - P_V) = RSPI เดิม / 2 ซึ่งเป็นการแปลงแบบเพิ่ม
ทางเดียว อันดับจึงไม่เปลี่ยน สูตรเดิมจึงเป็นกรณีเฉพาะของสูตรใหม่
ผลหลักยังรายงานด้วย alpha = 0.5 ตามที่ประกาศไว้ ส่วน alpha อื่นเป็น
sensitivity analysis
"""

from __future__ import annotations

import math

import pytest

from src.rspi_alpha import (
    alpha_sweep,
    rspi_alpha,
    tie_weakness,
    excluded_by_constraint,
)


# ===========================================================================
# 1. สูตร
# ===========================================================================

def test_alpha_half_reproduces_the_original_ranking_exactly():
    """
    🔴 ข้อที่สำคัญที่สุด — alpha = 0.5 ต้องให้อันดับเดิมไม่เปลี่ยนเลย

    ถ้าข้อนี้ไม่ผ่าน แปลว่าเราเปลี่ยนสูตรที่ประกาศไว้ล่วงหน้าโดยไม่รู้ตัว
    ซึ่งเป็นปัญหาเรื่องความซื่อตรงของงาน ไม่ใช่แค่เรื่องตัวเลข
    """
    pairs = [(90.0, 80.0), (30.0, 20.0), (50.0, 40.0), (99.0, 10.0), (12.0, 77.0)]
    old = [pc - pv for pc, pv in pairs]
    new = [rspi_alpha(0.5, pc, pv) for pc, pv in pairs]

    order_old = sorted(range(len(pairs)), key=lambda i: -old[i])
    order_new = sorted(range(len(pairs)), key=lambda i: -new[i])
    assert order_old == order_new, "อันดับต้องไม่เปลี่ยน"

    for o, n in zip(old, new):
        assert n == pytest.approx(o / 2), "ต้องเป็นสูตรเดิมหารสอง"


def test_higher_alpha_separates_the_pair_the_advisor_raised():
    """
    (90, 80) กับ (30, 20) ต้องแยกออกจากกันเมื่อ alpha > 0.5

    นี่คือจุดอ่อนที่อาจารย์ชี้ไว้โดยตรง — ตัวเลขในข้อนี้มาจากเอกสารแผนปรับงาน
    """
    assert rspi_alpha(0.5, 90, 80) == rspi_alpha(0.5, 30, 20)

    for a in (0.6, 0.7):
        assert rspi_alpha(a, 90, 80) > rspi_alpha(a, 30, 20), \
            "ตัวที่จับ C-RAF ได้ดีกว่าต้องได้คะแนนสูงกว่า"

    assert rspi_alpha(0.6, 90, 80) == pytest.approx(22.0)
    assert rspi_alpha(0.6, 30, 20) == pytest.approx(10.0)
    assert rspi_alpha(0.7, 90, 80) == pytest.approx(39.0)
    assert rspi_alpha(0.7, 30, 20) == pytest.approx(15.0)


def test_alpha_outside_the_allowed_range_is_refused():
    """
    alpha < 0.5 แปลว่าให้น้ำหนัก VEGFR2 มากกว่า C-RAF ซึ่งขัดกับเป้าหมาย
    alpha > 1 ทำให้สัมประสิทธิ์ของ VEGFR2 เป็นบวก คือยิ่งจับ VEGFR2 แน่นยิ่งดี
    ทั้งสองกรณีเป็นความผิดพลาดเชิงแนวคิด ต้องหยุดทันทีไม่ใช่คำนวณต่อ
    """
    for bad in (-0.1, 0.0, 0.49, 1.01, 2.0):
        with pytest.raises(ValueError):
            rspi_alpha(bad, 50, 50)


# ===========================================================================
# 2. วัดจุดอ่อนเป็นตัวเลข
# ===========================================================================

def test_tie_weakness_counts_pairs_that_look_equal_but_are_not():
    """
    นับคู่ที่ RSPI ต่างกันน้อยมาก แต่เปอร์เซ็นไทล์ C-RAF ต่างกันเยอะ

    เป็นการแปลงคำติของอาจารย์ให้เป็นผลการทดลองหนึ่งชิ้น แทนที่จะเป็น
    ความเห็นลอย ๆ ว่า "สูตรมีจุดอ่อน"
    """
    rows = [
        {"percentile_craf": 90.0, "percentile_vegfr2": 80.0},   # RSPI 10
        {"percentile_craf": 30.0, "percentile_vegfr2": 20.0},   # RSPI 10  <- คู่ปัญหา
        {"percentile_craf": 55.0, "percentile_vegfr2": 45.0},   # RSPI 10
        {"percentile_craf": 10.0, "percentile_vegfr2": 90.0},   # RSPI -80 ไม่เข้าคู่กับใคร
    ]
    # สามตัวแรก RSPI เท่ากันหมด และ %C-RAF ห่างกันเกิน 20 ทุกคู่
    #   90-30 = 60   90-55 = 35   55-30 = 25
    n = tie_weakness(rows, rspi_tol=2.0, craf_gap=20.0)
    assert n == 3, "สามตัวแรกจับคู่กันได้ 3 คู่"


def test_tie_weakness_ignores_pairs_that_genuinely_agree():
    """คู่ที่ทั้ง RSPI และ %C-RAF ใกล้กัน ไม่ใช่จุดอ่อน ต้องไม่ถูกนับ"""
    rows = [{"percentile_craf": 70.0, "percentile_vegfr2": 60.0},
            {"percentile_craf": 72.0, "percentile_vegfr2": 62.0}]
    assert tie_weakness(rows, rspi_tol=2.0, craf_gap=20.0) == 0


def test_excluded_by_constraint_counts_high_rspi_molecules_thrown_out():
    """
    นับโมเลกุลที่ RSPI สูงแต่ถูกเงื่อนไขเทียบซอราเฟนิบตัดออก

    ข้อเสนอข้อ 6.3.5 กำหนดให้กรองด้วยเงื่อนไขก่อนเข้า Pareto โมเลกุลแบบ
    (30, 20) จึงถูกตัดตั้งแต่ก่อนจัดอันดับ จุดอ่อนที่อาจารย์ชี้จึงโผล่เฉพาะ
    ใน baseline แบบ RSPI อย่างเดียว ไม่ใช่ในวิธีหลักของเรา
    ตัวเลขนี้คือหลักฐานของข้อนั้น
    """
    rows = [
        {"percentile_craf": 95.0, "percentile_vegfr2": 20.0},  # ผ่าน
        {"percentile_craf": 30.0, "percentile_vegfr2": 10.0},  # RSPI 20 แต่ %C-RAF ต่ำ -> ถูกตัด
        {"percentile_craf": 40.0, "percentile_vegfr2": 15.0},  # RSPI 25 แต่ถูกตัด
        {"percentile_craf": 20.0, "percentile_vegfr2": 95.0},  # RSPI ติดลบ ไม่นับ
    ]
    n, total = excluded_by_constraint(rows, sora_craf=61.5, sora_vegfr2=91.0, top_k=3)
    assert total == 3, "ดู 3 อันดับแรกตาม RSPI"
    assert n == 2, "ในนั้นมี 2 ตัวที่ถูกเงื่อนไขตัดออก"


# ===========================================================================
# 3. เลือก alpha จากข้อมูลจริง
# ===========================================================================

def test_alpha_sweep_reports_one_row_per_alpha_with_confidence_interval():
    """
    กวาดค่า alpha แล้วคืนค่า Spearman เทียบ delta pIC50 พร้อมช่วงความเชื่อมั่น

    วิธีเลือก alpha ต้องมาจากข้อมูล ไม่ใช่เลือกค่าที่ทำให้ผลสวย
    การมีช่วงความเชื่อมั่นทุกค่าทำให้เห็นว่าความต่างระหว่าง alpha
    มีนัยสำคัญจริงหรือเป็นเพียง noise
    """
    rows = [
        {"percentile_craf": 90.0, "percentile_vegfr2": 20.0, "delta_pIC50": 3.0},
        {"percentile_craf": 80.0, "percentile_vegfr2": 30.0, "delta_pIC50": 2.0},
        {"percentile_craf": 40.0, "percentile_vegfr2": 60.0, "delta_pIC50": 0.5},
        {"percentile_craf": 20.0, "percentile_vegfr2": 85.0, "delta_pIC50": -1.0},
        {"percentile_craf": 60.0, "percentile_vegfr2": 50.0, "delta_pIC50": 1.2},
    ]
    out = alpha_sweep(rows, alphas=[0.5, 0.6, 0.7], rounds=80, seed=42)

    assert [r.alpha for r in out] == [0.5, 0.6, 0.7]
    for r in out:
        assert r.n == 5
        assert -1.0 <= r.lo <= r.value <= r.hi <= 1.0, "ค่าต้องอยู่ในช่วงและเรียงถูก"
        assert not math.isnan(r.value)


def test_alpha_sweep_needs_delta_pic50():
    """ไม่มีฤทธิ์ที่วัดจริง ก็เลือก alpha จากข้อมูลไม่ได้ ต้องบอกให้ชัด"""
    from src.errors import SetupError
    with pytest.raises(SetupError):
        alpha_sweep([], alphas=[0.5], rounds=10, seed=1)


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "rspi-alpha" in {name for name, _m, _d in STEPS}
