# -*- coding: utf-8 -*-
"""
run_report.py — วิเคราะห์ว่าเกิดอะไรขึ้นจริงระหว่างการรัน docking

ทำไมต้องมีเครื่องมือนี้
---------------------------------------------------------------------------
dock_runner.py สรุปตอนจบว่า

    เฉลี่ย 80.5 วินาที/งาน -> ประมาณ 268 งาน/ชั่วโมง
    ==> ใช้ตัวเลขนี้คำนวณงบ docking ทั้งโครงงาน

แต่การรันครั้งนั้นใช้เวลา 20.61 ชั่วโมงกับ 310 งาน = **15 งาน/ชั่วโมงจริง**
ต่างจากที่สรุปไว้ 18 เท่า ถ้าเอา 268 ไปคำนวณงบจะประมาณผิดอย่างร้ายแรง

ตัวเลข 268 มาจากสูตร workers / mean_wall_s * 3600 ซึ่งตั้งอยู่บนสมมติฐานว่า
  1. worker ทั้ง 6 ตัวทำงานเต็มเวลา ไม่มีช่วงว่าง
  2. ไม่มีงานล้มเหลวมากินเวลา  (mean นับเฉพาะงานที่สำเร็จ)
  3. เครื่องไม่หลับ ไม่ถูกแย่ง CPU ไปทำอย่างอื่น

ในการใช้งานจริงสมมติฐานเหล่านี้พังเกือบทุกข้อ เครื่องมือนี้จึงอ่าน timestamp
ของงานทุกชิ้นจาก results.csv แล้วคำนวณ "อัตราที่เกิดขึ้นจริง" รวมถึงหาช่วงที่
ไม่มีงานเสร็จเลย ซึ่งเป็นร่องรอยว่าเครื่องหลับหรือถูกหยุด

ตัวเลขจากเครื่องมือนี้คือสิ่งที่ควรใช้วางแผนและใส่รายงาน
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def parse_timestamp(value: str | None) -> datetime | None:
    """อ่าน timestamp แบบ ISO ที่ dock_runner เขียนไว้"""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class Gap:
    """ช่วงที่ไม่มีงานเสร็จเลย — ร่องรอยว่าเครื่องหยุดทำงาน"""
    start: datetime
    end: datetime

    @property
    def hours(self) -> float:
        return (self.end - self.start).total_seconds() / 3600.0


@dataclass
class RunReport:
    directory: str
    n_success: int = 0
    n_failed: int = 0
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    mean_wall_s: float = 0.0
    median_wall_s: float = 0.0
    failure_reasons: dict[str, int] = field(default_factory=dict)
    gaps: list[Gap] = field(default_factory=list)
    busy_hours: float = 0.0

    @property
    def span_hours(self) -> float:
        """เวลาตั้งแต่งานแรกถึงงานสุดท้าย รวมช่วงที่เครื่องหยุด"""
        if not (self.first_seen and self.last_seen):
            return 0.0
        return (self.last_seen - self.first_seen).total_seconds() / 3600.0

    @property
    def gap_hours(self) -> float:
        return sum(g.hours for g in self.gaps)

    @property
    def observed_rate(self) -> float:
        """อัตราจริงรวมช่วงที่เครื่องหยุด — ตัวเลขที่ 'เกิดขึ้นจริง'"""
        return self.n_success / self.span_hours if self.span_hours else 0.0

    @property
    def active_rate(self) -> float:
        """
        อัตราเฉพาะช่วงที่เครื่องทำงานจริง (ตัดช่วงหยุดออก)

        ตัวเลขนี้คือ "ความเร็วที่เครื่องทำได้" ใช้วางแผนว่าถ้ารันต่อเนื่องจะใช้เวลาเท่าไร
        """
        return self.n_success / self.busy_hours if self.busy_hours else 0.0

    @property
    def failure_rate(self) -> float:
        total = self.n_success + self.n_failed
        return self.n_failed / total if total else 0.0


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with io.open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def analyse(
    directory: str | Path,
    gap_threshold_minutes: float = 15.0,
) -> RunReport:
    """
    อ่านผลการรันหนึ่งโฟลเดอร์แล้วสรุปว่าเกิดอะไรขึ้นจริง

    gap_threshold_minutes: ถ้าไม่มีงานเสร็จเลยนานกว่านี้ ถือว่าเครื่องหยุดทำงาน
    ตั้งไว้ 15 นาทีเพราะงาน docking หนึ่งชิ้นใช้เวลาไม่เกินราว 2-3 นาที
    การไม่มีงานเสร็จเลย 15 นาทีทั้งที่มี 6 worker จึงผิดปกติแน่นอน
    """
    directory = Path(directory)
    report = RunReport(directory=str(directory))

    results = read_csv(directory / "results.csv")
    failures = read_csv(directory / "failures.csv")

    report.n_success = len(results)
    report.n_failed = len(failures)
    report.failure_reasons = dict(
        Counter((f.get("reason") or "ไม่ระบุ").strip()[:60] for f in failures))

    walls = []
    for r in results:
        try:
            walls.append(float(r.get("wall_s")))
        except (TypeError, ValueError):
            continue
    if walls:
        report.mean_wall_s = statistics.mean(walls)
        report.median_wall_s = statistics.median(walls)

    stamps = sorted(
        t for t in (parse_timestamp(r.get("timestamp_utc")) for r in results) if t)
    if not stamps:
        return report

    report.first_seen = stamps[0]
    report.last_seen = stamps[-1]

    threshold = timedelta(minutes=gap_threshold_minutes)
    busy = timedelta()
    for a, b in zip(stamps, stamps[1:]):
        delta = b - a
        if delta > threshold:
            report.gaps.append(Gap(a, b))
        else:
            busy += delta
    report.busy_hours = busy.total_seconds() / 3600.0
    return report


def estimate_remaining(report: RunReport, n_remaining: int) -> dict[str, float]:
    """
    ประมาณเวลาที่เหลือจากสองมุมมอง

    มองโลกในแง่ดี  = ใช้อัตราตอนเครื่องทำงานจริง (ถ้ารันต่อเนื่องไม่หยุดเลย)
    มองตามที่ผ่านมา = ใช้อัตราจริงที่รวมช่วงหยุด (ถ้าใช้งานแบบเดิมต่อไป)

    ความจริงมักอยู่ระหว่างสองค่านี้ การรายงานทั้งคู่ซื่อสัตย์กว่าเลือกค่าเดียว
    """
    out = {"n_remaining": float(n_remaining)}
    out["hours_if_continuous"] = (
        n_remaining / report.active_rate if report.active_rate else float("nan"))
    out["hours_at_observed_pace"] = (
        n_remaining / report.observed_rate if report.observed_rate else float("nan"))
    return out


def format_report(report: RunReport, n_remaining: int | None = None) -> str:
    lines = [
        "=" * 70,
        "สรุปการรัน: {}".format(report.directory),
        "=" * 70,
        "",
        "  {:<34}{:>10,}".format("งานสำเร็จ", report.n_success),
        "  {:<34}{:>10,}".format("งานล้มเหลว", report.n_failed),
        "  {:<34}{:>9.1f}%".format("อัตราล้มเหลว", 100 * report.failure_rate),
        "",
        "  {:<34}{:>10.1f}".format("เวลาต่องาน เฉลี่ย (วินาที)", report.mean_wall_s),
        "  {:<34}{:>10.1f}".format("เวลาต่องาน มัธยฐาน (วินาที)", report.median_wall_s),
    ]

    if report.first_seen:
        lines += [
            "",
            "  {:<34}{:>10.2f}".format("ช่วงเวลาทั้งหมด (ชม.)", report.span_hours),
            "  {:<34}{:>10.2f}".format("เครื่องทำงานจริง (ชม.)", report.busy_hours),
            "  {:<34}{:>10.2f}".format("เครื่องหยุด (ชม.)", report.gap_hours),
            "",
            "  {:<34}{:>10.1f}".format("อัตราจริง (งาน/ชม.)", report.observed_rate),
            "  {:<34}{:>10.1f}".format("อัตราตอนทำงาน (งาน/ชม.)", report.active_rate),
        ]

    if report.gaps:
        lines += ["", "ช่วงที่เครื่องหยุดทำงาน (ไม่มีงานเสร็จเลย):"]
        for g in sorted(report.gaps, key=lambda x: -x.hours)[:8]:
            lines.append("  {}  ->  {}   {:.2f} ชม.".format(
                g.start.strftime("%d/%m %H:%M"), g.end.strftime("%d/%m %H:%M"), g.hours))
        if len(report.gaps) > 8:
            lines.append("  ... และอีก {} ช่วง".format(len(report.gaps) - 8))

    if report.failure_reasons:
        lines += ["", "สาเหตุที่ล้มเหลว:"]
        for reason, n in sorted(report.failure_reasons.items(), key=lambda x: -x[1]):
            lines.append("  {:<52}{:>6,}".format(reason, n))

    if n_remaining:
        est = estimate_remaining(report, n_remaining)
        lines += [
            "",
            "ประมาณเวลาที่เหลือสำหรับอีก {:,} งาน:".format(n_remaining),
            "  ถ้ารันต่อเนื่องไม่หยุดเลย   {:>8.1f} ชม.".format(est["hours_if_continuous"]),
            "  ถ้าใช้งานแบบเดิมต่อไป       {:>8.1f} ชม.".format(est["hours_at_observed_pace"]),
            "",
            "  ความจริงมักอยู่ระหว่างสองค่านี้ ขึ้นกับว่าปล่อยเครื่องรันได้ต่อเนื่องแค่ไหน",
        ]

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="วิเคราะห์ว่าเกิดอะไรขึ้นจริงระหว่างการรัน docking")
    ap.add_argument("directory", help="โฟลเดอร์ผลลัพธ์ เช่น results/craf")
    ap.add_argument("--remaining", type=int,
                    help="จำนวนงานที่เหลือ เพื่อประมาณเวลา")
    ap.add_argument("--gap-minutes", type=float, default=15.0,
                    help="ไม่มีงานเสร็จนานกว่านี้ = ถือว่าเครื่องหยุด (ค่าเริ่มต้น 15)")
    ap.add_argument("--json", help="เขียนผลเป็น JSON ที่ path นี้")
    args = ap.parse_args(argv)

    report = analyse(args.directory, gap_threshold_minutes=args.gap_minutes)
    if report.n_success == 0 and report.n_failed == 0:
        print("ไม่พบข้อมูลใน {} — ตรวจว่ามีไฟล์ results.csv อยู่จริง".format(args.directory))
        return 1

    print(format_report(report, args.remaining))

    if args.json:
        payload = {
            "directory": report.directory,
            "n_success": report.n_success,
            "n_failed": report.n_failed,
            "failure_rate": report.failure_rate,
            "mean_wall_s": report.mean_wall_s,
            "median_wall_s": report.median_wall_s,
            "span_hours": report.span_hours,
            "busy_hours": report.busy_hours,
            "gap_hours": report.gap_hours,
            "observed_rate": report.observed_rate,
            "active_rate": report.active_rate,
            "failure_reasons": report.failure_reasons,
            "gaps": [
                {"start": g.start.isoformat(), "end": g.end.isoformat(),
                 "hours": g.hours} for g in report.gaps
            ],
        }
        if args.remaining:
            payload["estimate"] = estimate_remaining(report, args.remaining)
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nเขียนผล -> {}".format(p))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
