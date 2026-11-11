# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/funnel.py

attrition table เป็นสิ่งที่กรรมการจะดูในรายงาน ถ้าตัวเลขไม่สอดคล้องกัน
ความน่าเชื่อถือของทั้งงานจะเสียทันที เทสต์ชุดนี้จึงบังคับให้ตัวเลขบวกลบลงตัวเสมอ
"""

from __future__ import annotations

import csv
import io

import pytest

from src.funnel import Funnel, FunnelError, funnel_from_counts


def test_records_stages_and_computes_removed():
    f = Funnel("library")
    f.record("crem_raw", n_in=3864, n_out=3864, description="ผลดิบจาก CReM")
    f.record("standardize", n_in=3864, n_out=3800, reason="ปรับมาตรฐานไม่ผ่าน")
    f.record("lipinski", n_in=3800, n_out=3400, reason="ละเมิด Lipinski เกิน 1 ข้อ")
    f.record("pains_brenk", n_in=3400, n_out=3322, reason="ติด PAINS หรือ Brenk")
    f.validate()

    assert f.n_start == 3864
    assert f.n_final == 3322
    assert f.total_removed == 3864 - 3322

    lipinski = f.stages[2]
    assert lipinski.n_removed == 400
    assert lipinski.pct_kept == pytest.approx(100 * 3400 / 3800)


def test_validate_catches_broken_chain():
    """
    จำนวนออกของชั้นก่อนต้องเท่ากับจำนวนเข้าของชั้นถัดไป

    ถ้าไม่เท่า แปลว่ามีโมเลกุลหายหรือโผล่มาระหว่างสองชั้นโดยไม่มีคำอธิบาย
    ซึ่งเป็นบั๊กที่หาเจอยากมากถ้าไม่มีการตรวจตรงนี้
    """
    f = Funnel("library")
    f.record("a", n_in=100, n_out=90)
    f.record("b", n_in=80, n_out=70)        # 90 != 80 -> ขาดหายไป 10

    with pytest.raises(FunnelError) as exc:
        f.validate()
    assert "ไม่ต่อเนื่อง" in str(exc.value)


def test_cannot_gain_molecules_in_a_filter_stage():
    """การคัดกรองสร้างโมเลกุลใหม่ไม่ได้ — จำนวนออกห้ามมากกว่าจำนวนเข้า"""
    f = Funnel("library")
    with pytest.raises(FunnelError) as exc:
        f.record("impossible", n_in=100, n_out=120)
    assert "มากกว่าจำนวนเข้า" in str(exc.value)


def test_rejects_negative_counts():
    f = Funnel("library")
    with pytest.raises(FunnelError):
        f.record("bad", n_in=-1, n_out=0)


def test_rejects_duplicate_stage_name():
    """ชื่อชั้นซ้ำทำให้ตีความ attrition table ผิด"""
    f = Funnel("library")
    f.record("lipinski", n_in=100, n_out=90)
    with pytest.raises(FunnelError):
        f.record("lipinski", n_in=90, n_out=80)


def test_funnel_from_counts_builds_chain():
    """สร้างจากลำดับ (ชื่อขั้น, จำนวนที่เหลือ) ซึ่งเป็นรูปแบบที่บันทึกง่ายที่สุด"""
    f = funnel_from_counts("library", [
        ("crem_raw", 3864),
        ("standardize", 3800),
        ("lipinski", 3400),
        ("pains_brenk", 3322),
    ])
    f.validate()
    assert f.n_start == 3864
    assert f.n_final == 3322
    assert [s.n_out for s in f.stages] == [3864, 3800, 3400, 3322]


def test_csv_written_with_bom_for_excel(tmp_path):
    """
    CSV ต้องเขียนด้วย utf-8-sig (มี BOM) ไม่ใช่ utf-8 เฉย ๆ

    เพราะ Excel บน Windows ภาษาไทยจะเดาว่าไฟล์ UTF-8 ที่ไม่มี BOM เป็น cp874
    ทำให้ข้อความไทยในคอลัมน์ reason กลายเป็นตัวยึกยืออ่านไม่ออก
    เป็นปัญหาตระกูลเดียวกับที่เคยเจอตอน subprocess อ่าน stderr เพี้ยน
    """
    f = funnel_from_counts("library", [("เริ่มต้น", 100), ("กรอง", 80)])
    out = f.write_csv(tmp_path / "funnel.csv")

    raw = out.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "ไฟล์ CSV ต้องขึ้นต้นด้วย BOM"

    with io.open(out, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["stage"] == "เริ่มต้น"      # ข้อความไทยต้องอ่านกลับได้ตรง
    assert rows[1]["n_removed"] == "20"


def test_write_csv_refuses_inconsistent_data(tmp_path):
    """ต้องไม่ยอมเขียนไฟล์ถ้าตัวเลขไม่สอดคล้องกัน — กันตัวเลขผิดหลุดไปถึงรายงาน"""
    f = Funnel("broken")
    f.record("a", n_in=100, n_out=90)
    f.record("b", n_in=50, n_out=40)

    with pytest.raises(FunnelError):
        f.write_csv(tmp_path / "should_not_exist.csv")
    assert not (tmp_path / "should_not_exist.csv").exists()


def test_summary_text_runs(tmp_path):
    f = funnel_from_counts("library", [("a", 100), ("b", 80), ("c", 75)])
    text = f.summary_text()
    assert "100" in text and "75" in text
