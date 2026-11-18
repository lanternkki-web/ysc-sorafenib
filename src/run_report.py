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


def diagnose_failures(
    directory: str | Path,
    library_csv: str | Path,
) -> dict[str, Any]:
    """
    หาว่าโมเลกุลที่ล้มเหลวต่างจากโมเลกุลทั่วไปอย่างไร

    timeout ของ Vina มักเกิดกับโมเลกุลที่มีพันธะหมุนได้เยอะ เพราะจำนวนท่าที่ต้อง
    ค้นหาโตแบบทวีคูณตามจำนวนพันธะที่หมุนได้ โมเลกุลที่มี 12 พันธะหมุนได้
    ใช้เวลานานกว่าตัวที่มี 6 พันธะหลายเท่า ไม่ใช่แค่สองเท่า

    ฟังก์ชันนี้เทียบคุณสมบัติของกลุ่มที่ล้มเหลวกับทั้งไลบรารี
    ถ้าค่ามัธยฐานต่างกันชัดเจน แปลว่าเจอสาเหตุแล้ว ไม่ต้องเดา
    """
    directory = Path(directory)
    failures = read_csv(directory / "failures.csv")
    library = read_csv(Path(library_csv))
    if not failures or not library:
        return {}

    failed_ids = {(f.get("ligand_id") or "").strip() for f in failures}
    by_id = {(r.get("ligand_id") or "").strip(): r for r in library}

    numeric_cols = ["MW", "cLogP", "HBD", "HBA", "TPSA", "RotB",
                    "QED", "SA_score", "n_heavy_atoms"]
    present = [c for c in numeric_cols if c in library[0]]

    def values(rows, col):
        out = []
        for r in rows:
            try:
                out.append(float(r[col]))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    failed_rows = [by_id[i] for i in failed_ids if i in by_id]
    out: dict[str, Any] = {
        "n_failed_ligands": len(failed_ids),
        "n_found_in_library": len(failed_rows),
        "columns": {},
    }
    for col in present:
        all_v = values(library, col)
        bad_v = values(failed_rows, col)
        if not all_v or not bad_v:
            continue
        out["columns"][col] = {
            "library_median": statistics.median(all_v),
            "failed_median": statistics.median(bad_v),
            "library_max": max(all_v),
            "failed_min": min(bad_v),
            "failed_max": max(bad_v),
        }
    return out


def format_failure_diagnosis(diag: Mapping[str, Any]) -> str:
    """ตารางเทียบคุณสมบัติของกลุ่มที่ล้มเหลวกับทั้งไลบรารี"""
    if not diag or not diag.get("columns"):
        return "ไม่มีข้อมูลเพียงพอสำหรับวินิจฉัย (ต้องมี failures.csv และไฟล์ไลบรารี)"

    lines = [
        "",
        "เทียบคุณสมบัติ: กลุ่มที่ล้มเหลว ({} ตัว) เทียบทั้งไลบรารี".format(
            diag["n_found_in_library"]),
        "-" * 70,
        "{:<14}{:>14}{:>14}{:>16}".format(
            "คุณสมบัติ", "ไลบรารี", "ที่ล้มเหลว", "ต่างกัน"),
    ]
    for col, v in diag["columns"].items():
        lib, bad = v["library_median"], v["failed_median"]
        if lib:
            diff = "{:+.0f}%".format(100 * (bad - lib) / abs(lib))
        else:
            diff = "-"
        lines.append("{:<14}{:>14.2f}{:>14.2f}{:>16}".format(col, lib, bad, diff))

    rot = diag["columns"].get("RotB")
    if rot and rot["failed_median"] > rot["library_median"] * 1.3:
        lines += [
            "",
            "🔴 กลุ่มที่ล้มเหลวมีพันธะหมุนได้มากกว่าค่ากลางของไลบรารีอย่างชัดเจน",
            "   จำนวนท่าที่ Vina ต้องค้นหาโตแบบทวีคูณตามจำนวนพันธะที่หมุนได้",
            "   นี่คือสาเหตุของ timeout และเป็นข้อจำกัดที่ต้องเขียนลงรายงาน",
        ]
    return "\n".join(lines)


def filtered_worklist(
    worklist_csv: str | Path,
    directory: str | Path,
    out_csv: str | Path,
    max_attempts: int = 1,
) -> dict[str, int]:
    """
    สร้าง worklist ใหม่ที่ตัดทั้งงานที่เสร็จแล้วและงานที่ล้มเหลวซ้ำ ๆ ออก

    🔴 ทำไมจำเป็น
    ------------------------------------------------------------------
    dock_runner.py อ่านเฉพาะ results.csv เพื่อตัดสินว่างานไหนทำแล้ว
    มันไม่อ่าน failures.csv เลย งานที่ล้มเหลวจึงถูกลองใหม่ทุกครั้งที่รันใหม่
    และ timeout แต่ละครั้งกินเวลาเต็มเพดาน (900 วินาที)

    ถ้ามีงานพัง 21 ชิ้นแล้วรันใหม่ 3 ครั้ง = 15.75 CPU-hours หายไป
    กับงานที่ไม่มีวันสำเร็จ

    worklist ที่กรองแล้วทำให้รันต่อโดยไม่เสียเวลากับงานเหล่านั้น
    ส่วนงานที่พังจะถูกบันทึกไว้ใน attrition table ตามปกติ
    """
    directory = Path(directory)
    jobs = read_csv(Path(worklist_csv))
    done = {(r.get("job_id") or "").strip()
            for r in read_csv(directory / "results.csv")}

    fail_counts: Counter = Counter()
    for f in read_csv(directory / "failures.csv"):
        jid = (f.get("job_id") or "").strip()
        if jid:
            fail_counts[jid] += 1
    skip_failed = {j for j, n in fail_counts.items() if n >= max_attempts}

    def job_id(row: Mapping[str, str]) -> str:
        return "{}__{}__s{}".format(
            row.get("ligand_id"), row.get("receptor"), row.get("seed") or 42)

    keep = [j for j in jobs
            if job_id(j) not in done and job_id(j) not in skip_failed]

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    if jobs:
        with io.open(out, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(jobs[0].keys()))
            w.writeheader()
            w.writerows(keep)

    return {
        "total": len(jobs),
        "already_done": len(done),
        "skipped_failed": len(skip_failed),
        "remaining": len(keep),
    }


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
    ap.add_argument("--library", help="library_filtered.csv เพื่อวินิจฉัยว่าทำไมงานถึงล้มเหลว")
    ap.add_argument("--rebuild-worklist", nargs=2, metavar=("WORKLIST", "OUT"),
                    help="สร้าง worklist ใหม่ที่ตัดงานเสร็จแล้วและงานที่พังซ้ำออก")
    ap.add_argument("--json", help="เขียนผลเป็น JSON ที่ path นี้")
    args = ap.parse_args(argv)

    report = analyse(args.directory, gap_threshold_minutes=args.gap_minutes)
    if report.n_success == 0 and report.n_failed == 0:
        print("ไม่พบข้อมูลใน {} — ตรวจว่ามีไฟล์ results.csv อยู่จริง".format(args.directory))
        return 1

    print(format_report(report, args.remaining))

    if args.library:
        diag = diagnose_failures(args.directory, args.library)
        print(format_failure_diagnosis(diag))

    if args.rebuild_worklist:
        src_wl, out_wl = args.rebuild_worklist
        info = filtered_worklist(src_wl, args.directory, out_wl)
        print()
        print("สร้าง worklist ใหม่ -> {}".format(out_wl))
        for k, v in info.items():
            print("  {:<20}{:>8,}".format(k, v))
        print()
        print("  รันต่อด้วย worklist นี้จะไม่เสียเวลากับงานที่พังซ้ำอีก")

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
