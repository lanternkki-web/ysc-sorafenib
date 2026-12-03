# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/braf.py — ตัวชี้วัดเสริม B-RAF

ข้อเสนอ 6.2 ข้อ 1 ระบุเหตุผลไว้ว่า

    ข้อมูลของ B-RAF ใช้เพื่อประเมินข้อมูลเพิ่มเติมเกี่ยวกับแนวโน้มการจับ
    ต่อ B-RAF ซึ่งมีความเกี่ยวข้องกับการกระตุ้น MAPK แบบย้อนแย้งของ
    สารยับยั้ง RAF

🔴 B-RAF เป็นตัวชี้วัด "เสริม" ไม่ได้อยู่ในเกณฑ์คัดเลือก
เทสต์ในไฟล์นี้ส่วนใหญ่มีไว้กันไม่ให้มันหลุดเข้าไปในเกณฑ์
"""

from __future__ import annotations

import pytest

from src.errors import SetupError


# ===========================================================================
# 1. 🔴 B-RAF ต้องไม่แตะเกณฑ์คัดเลือกเด็ดขาด
# ===========================================================================

def test_the_ranking_never_reads_braf():
    """
    🔴 เกณฑ์ Pareto และ RSPI ใช้แค่ C-RAF กับ VEGFR2 เท่านั้น

    ถ้า B-RAF หลุดเข้าไป เกณฑ์คัดเลือกจะเปลี่ยนไปจากที่ประกาศไว้ในข้อเสนอ
    โดยไม่มีอะไรฟ้อง เพราะอันดับยังออกมาเป็นตัวเลขปกติทุกอย่าง
    และผลที่รันไปแล้ว 394 CPU-hours จะเทียบกับผลใหม่ไม่ได้เลย
    """
    import inspect

    from src import rank, rank_results

    for mod in (rank, rank_results):
        src = inspect.getsource(mod)
        assert "BRAF" not in src and "braf" not in src, (
            "{} อ้างถึง B-RAF — เกณฑ์คัดเลือกต้องใช้แค่ C-RAF กับ VEGFR2"
            .format(mod.__name__))


def test_braf_module_does_not_change_the_ranking():
    """ไฟล์นี้ต้องอ่านอย่างเดียว ห้ามเขียนทับตารางอันดับ"""
    import inspect

    from src import braf

    src = inspect.getsource(braf)
    assert "ranking.csv" in src, "ต้องอ่านตารางอันดับ"
    assert "write_ranking" not in src, "ห้ามเขียนทับตารางอันดับ"


# ===========================================================================
# 2. การรายงาน
# ===========================================================================

def _rows():
    return [
        {"rank": 1, "molecule_id": 10, "percentile_craf": 95.0,
         "percentile_vegfr2": 20.0, "passes": 1},
        {"rank": 2, "molecule_id": 11, "percentile_craf": 90.0,
         "percentile_vegfr2": 30.0, "passes": 1},
        {"rank": 3, "molecule_id": 12, "percentile_craf": 70.0,
         "percentile_vegfr2": 95.0, "passes": 0},
    ]


def test_report_covers_only_molecules_that_have_a_braf_score():
    """
    โมเลกุลที่ยังไม่ได้ dock กับ B-RAF ต้องไม่โผล่ในตาราง

    การใส่ช่องว่างแทนจะอ่านเหมือนว่า "จับ B-RAF ไม่ได้" ซึ่งคนละเรื่อง
    กับ "ยังไม่ได้วัด"
    """
    from src.braf import build_rows

    got = build_rows(_rows(), {10: 55.0, 12: 80.0})
    assert [r["molecule_id"] for r in got] == [10, 12]
    assert got[0]["percentile_braf"] == pytest.approx(55.0)


def test_report_says_how_many_are_still_missing():
    from src.braf import coverage

    assert coverage(_rows(), {10: 55.0}) == (1, 3)


def test_no_braf_scores_at_all_is_refused():
    """
    🔴 ต้องล้มพร้อมบอกคำสั่งที่ต้องรัน ไม่ใช่เขียนไฟล์เปล่า

    ไฟล์ผลเปล่าแยกไม่ออกจาก "ไม่มีโมเลกุลไหนจับ B-RAF เลย"
    ซึ่งเป็นข้อสรุปทางเคมีที่ผิดอย่างสิ้นเชิง
    """
    from src.braf import build_rows

    with pytest.raises(SetupError) as exc:
        build_rows(_rows(), {})
    assert "dock" in str(exc.value)


def test_sorafenib_is_the_reference_point_not_a_threshold():
    """
    🔴 ข้อเสนอไม่ได้กำหนดเกณฑ์ตัดของ B-RAF ไว้

    จึงห้ามตั้งเกณฑ์ผ่าน/ไม่ผ่านขึ้นมาเอง ให้รายงานค่าเทียบกับซอราเฟนิบ
    ซึ่งเป็นจุดอ้างอิงเดียวกับที่ใช้ทั้งโครงงาน แล้วให้คนอ่านตัดสินเอง
    """
    from src.braf import compare_to_sorafenib

    assert compare_to_sorafenib(55.0, 70.0) == "ต่ำกว่าซอราเฟนิบ"
    assert compare_to_sorafenib(85.0, 70.0) == "สูงกว่าซอราเฟนิบ"
    assert compare_to_sorafenib(70.0, 70.0) == "เท่าซอราเฟนิบ"


def test_cli_knows_the_step():
    from src.cli import STEPS

    assert any(name == "braf" for name, _mod, _desc in STEPS)
