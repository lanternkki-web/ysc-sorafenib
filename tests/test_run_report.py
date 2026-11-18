# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/run_report.py

เครื่องมือนี้เกิดจากปัญหาจริง: dock_runner สรุปว่า "ประมาณ 268 งาน/ชั่วโมง"
แต่การรันครั้งนั้นได้จริง 15 งาน/ชั่วโมง ต่างกัน 18 เท่า
เพราะสูตรที่ใช้สมมติว่า worker ทำงานเต็มเวลาและไม่มีงานล้มเหลว
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone

import pytest

from src.run_report import analyse, estimate_remaining, format_report, parse_timestamp

BASE = datetime(2026, 11, 17, 8, 0, 0, tzinfo=timezone.utc)


def write_run(directory, successes, failures=()):
    """สร้างโฟลเดอร์ผลลัพธ์ปลอมที่มีโครงสร้างเหมือน dock_runner เขียนจริง"""
    directory.mkdir(parents=True, exist_ok=True)
    with io.open(directory / "results.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "wall_s", "timestamp_utc"])
        w.writeheader()
        for i, (offset_min, wall) in enumerate(successes):
            w.writerow({
                "job_id": "SOR{:05d}__craf__s42".format(i),
                "wall_s": wall,
                "timestamp_utc": (BASE + timedelta(minutes=offset_min)).isoformat(),
            })
    if failures:
        with io.open(directory / "failures.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["job_id", "reason", "timestamp_utc"])
            w.writeheader()
            for i, reason in enumerate(failures):
                w.writerow({
                    "job_id": "FAIL{:05d}".format(i),
                    "reason": reason,
                    "timestamp_utc": (BASE + timedelta(minutes=i)).isoformat(),
                })


# ===========================================================================
# 🔴 หัวใจ: แยกอัตราจริงออกจากอัตราตอนเครื่องทำงาน
# ===========================================================================

def test_detects_gap_when_machine_stopped(tmp_path):
    """
    🔴 ต้องจับได้ว่าเครื่องหยุดทำงานไปกลางคัน

    นี่คือสาเหตุที่ทำให้ตัวเลขสองตัวใน dock_runner ขัดกัน 18 เท่า
    เครื่องหลับหรือถูกปิดไประหว่างทาง แต่นาฬิกายังเดิน
    เวลารวมจึงดูนานมากทั้งที่ทำงานจริงไม่กี่ชั่วโมง
    """
    d = tmp_path / "results" / "craf"
    # ทำงาน 10 นาทีแรก แล้วหยุด 10 ชั่วโมง แล้วกลับมาทำอีก 10 นาที
    jobs = [(i, 60.0) for i in range(10)]
    jobs += [(600 + i, 60.0) for i in range(10)]
    write_run(d, jobs)

    report = analyse(d)

    assert len(report.gaps) == 1
    assert report.gaps[0].hours == pytest.approx(590 / 60, abs=0.1)
    assert report.span_hours > 9, "ช่วงเวลารวมต้องนับช่วงที่หยุดด้วย"
    assert report.busy_hours < 1, "เวลาทำงานจริงต้องไม่นับช่วงที่หยุด"


def test_active_rate_much_higher_than_observed_when_gaps_exist(tmp_path):
    """
    อัตราตอนทำงานต้องสูงกว่าอัตราจริงมาก เมื่อมีช่วงหยุดยาว

    สองตัวเลขนี้ตอบคนละคำถาม และรายงานทั้งคู่ซื่อสัตย์กว่าเลือกตัวเดียว
      อัตราจริง      = ที่ผ่านมาทำได้เท่าไร (รวมช่วงหยุด)
      อัตราตอนทำงาน = เครื่องทำได้เร็วแค่ไหนถ้ารันต่อเนื่อง
    """
    d = tmp_path / "run"
    jobs = [(i, 60.0) for i in range(20)]
    jobs += [(1200 + i, 60.0) for i in range(20)]
    write_run(d, jobs)

    report = analyse(d)
    assert report.active_rate > report.observed_rate * 5


def test_no_gaps_when_work_is_continuous(tmp_path):
    """งานที่ไหลต่อเนื่องต้องไม่ถูกมองว่ามีช่วงหยุด"""
    d = tmp_path / "run"
    write_run(d, [(i * 2, 120.0) for i in range(30)])

    report = analyse(d)
    assert report.gaps == []
    assert report.observed_rate == pytest.approx(report.active_rate, rel=0.05)


# ===========================================================================
# งานที่ล้มเหลว
# ===========================================================================

def test_failure_reasons_are_counted(tmp_path):
    """
    ต้องแยกได้ว่าล้มเหลวเพราะอะไร

    ถ้าเป็น timeout แปลว่าแต่ละงานกินเวลาเต็มเพดาน (900 วินาที)
    ซึ่งไม่ถูกนับใน mean เพราะ dock_runner เก็บเวลาเฉพาะงานที่สำเร็จ
    """
    d = tmp_path / "run"
    write_run(d, [(i, 60.0) for i in range(10)],
              failures=["timeout"] * 7 + ["ligand pdbqt หาย"] * 3)

    report = analyse(d)
    assert report.n_failed == 10
    assert report.failure_reasons["timeout"] == 7
    assert report.failure_rate == pytest.approx(10 / 20)


def test_failure_rate_reported_even_without_failures_file(tmp_path):
    d = tmp_path / "run"
    write_run(d, [(i, 60.0) for i in range(5)])
    report = analyse(d)
    assert report.n_failed == 0
    assert report.failure_rate == 0.0


# ===========================================================================
# การประมาณเวลาที่เหลือ
# ===========================================================================

def test_estimate_gives_both_optimistic_and_realistic(tmp_path):
    """
    ต้องรายงานสองค่า ไม่ใช่ค่าเดียว

    บอกแค่ค่าเดียวจะทำให้วางแผนผิด เหมือนที่ dock_runner บอก 268 งาน/ชม.
    ทั้งที่จริงได้ 15 งาน/ชม.
    """
    d = tmp_path / "run"
    jobs = [(i, 60.0) for i in range(20)]
    jobs += [(1200 + i, 60.0) for i in range(20)]
    write_run(d, jobs)

    report = analyse(d)
    est = estimate_remaining(report, 1000)

    assert est["hours_if_continuous"] < est["hours_at_observed_pace"]
    assert est["n_remaining"] == 1000


def test_report_text_shows_both_rates_and_gaps(tmp_path):
    d = tmp_path / "run"
    jobs = [(i, 60.0) for i in range(10)]
    jobs += [(600 + i, 60.0) for i in range(10)]
    write_run(d, jobs, failures=["timeout"] * 3)

    text = format_report(analyse(d), n_remaining=500)

    assert "อัตราจริง" in text
    assert "อัตราตอนทำงาน" in text
    assert "เครื่องหยุด" in text
    assert "timeout" in text
    assert "ถ้ารันต่อเนื่องไม่หยุดเลย" in text


# ===========================================================================
# ความทนทาน
# ===========================================================================

def test_missing_directory_returns_empty_report(tmp_path):
    report = analyse(tmp_path / "ไม่มีโฟลเดอร์นี้")
    assert report.n_success == 0
    assert report.n_failed == 0


@pytest.mark.parametrize("value,ok", [
    ("2026-11-17T08:00:00+00:00", True),
    ("2026-11-17T08:00:00", True),       # ไม่มี timezone -> ถือเป็น UTC
    ("", False),
    (None, False),
    ("ไม่ใช่เวลา", False),
])
def test_timestamp_parsing_is_forgiving(value, ok):
    """ข้อมูลเสียบางแถวต้องไม่ทำให้ทั้งรายงานพัง"""
    assert (parse_timestamp(value) is not None) is ok
