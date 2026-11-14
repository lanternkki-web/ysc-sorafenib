# -*- coding: utf-8 -*-
"""
merge_results.py — รวมผล docking จากหลายโฟลเดอร์ให้เป็นชุดเดียว

ใช้เมื่อไหร่
---------------------------------------------------------------------------
  1. เผลอรันลงคนละโฟลเดอร์ (เช่นพิมพ์ --out result\\craf ตกตัว s)
     แล้วงานถูกแบ่งเป็นสองกองโดยไม่ตั้งใจ
  2. รวมผลจากเครื่อง A กับเครื่อง B ซึ่งเป็นขั้นตอนบังคับตาม CLAUDE.md

ทำไมรวมได้อย่างปลอดภัย
---------------------------------------------------------------------------
dock_runner.py ตั้ง job_id = "{ligand_id}__{receptor}__s{seed}" ซึ่งระบุ
"การคำนวณหนึ่งครั้ง" ได้ครบถ้วน งานเดียวกันจากคนละเครื่องจึงมี job_id เดียวกัน
การรวมจึงเป็นแค่การยุบแถวที่ job_id ซ้ำกัน

🔴 สิ่งที่สำคัญกว่าการรวม: การตรวจว่าค่าขัดกันหรือไม่
---------------------------------------------------------------------------
Vina ที่ seed เดียวกัน ลิแกนด์เดียวกัน box เดียวกัน และ cpu=1
ต้องให้คะแนนเท่ากันทุกครั้ง **ไม่ว่าจะรันเครื่องไหน**

ถ้า job_id เดียวกันได้คะแนนต่างกัน แปลว่ามีอย่างใดอย่างหนึ่งผิด
  - สองเครื่องใช้ Vina คนละเวอร์ชัน
  - config.yaml ไม่ตรงกัน (box ต่างกันแม้ทศนิยมเดียว)
  - ไฟล์ receptor pdbqt ไม่ใช่ไฟล์เดียวกัน
  - มีใครตั้ง cpu_per_job มากกว่า 1

ทั้งหมดนี้ทำให้ผลเทียบกันไม่ได้ และถ้าไม่ตรวจจะไม่มีใครรู้
เครื่องมือนี้จึงรายงานทุกกรณีที่ค่าไม่ตรงกัน ไม่ใช่เลือกค่าใดค่าหนึ่งมาเงียบ ๆ
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RESULT_FIELDS = [
    "job_id", "ligand_id", "receptor", "seed", "affinity",
    "rmsd_lb", "rmsd_ub", "n_modes", "wall_s", "exhaustiveness",
    "center", "size", "vina_exe", "timestamp_utc",
]


@dataclass
class Conflict:
    """job_id เดียวกันแต่คะแนนไม่ตรงกัน — สัญญาณว่าทำซ้ำไม่ได้"""
    job_id: str
    values: dict[str, float]          # ชื่อแหล่ง -> affinity
    spread: float

    def describe(self) -> str:
        parts = ", ".join("{}={:.4f}".format(k, v) for k, v in sorted(self.values.items()))
        return "{}  ต่างกัน {:.4f}  ({})".format(self.job_id, self.spread, parts)


@dataclass
class MergeReport:
    sources: list[str] = field(default_factory=list)
    rows_per_source: dict[str, int] = field(default_factory=dict)
    total_rows: int = 0
    unique_jobs: int = 0
    duplicate_rows: int = 0
    conflicts: list[Conflict] = field(default_factory=list)
    overlap: dict[str, int] = field(default_factory=dict)

    @property
    def is_consistent(self) -> bool:
        return not self.conflicts

    def summary(self) -> str:
        lines = ["รวมผลจาก {} โฟลเดอร์".format(len(self.sources)), ""]
        for src in self.sources:
            lines.append("  {:<40} {:>8,} แถว".format(src, self.rows_per_source[src]))
        lines += [
            "",
            "  {:<40} {:>8,}".format("แถวทั้งหมด", self.total_rows),
            "  {:<40} {:>8,}".format("งานไม่ซ้ำ (job_id)", self.unique_jobs),
            "  {:<40} {:>8,}".format("แถวที่ซ้ำกัน", self.duplicate_rows),
        ]
        if self.overlap:
            lines.append("")
            lines.append("งานที่ทำซ้ำกันระหว่างโฟลเดอร์ (เสียเวลาเครื่องฟรี):")
            for pair, n in sorted(self.overlap.items()):
                lines.append("  {:<44} {:>6,} งาน".format(pair, n))

        lines.append("")
        if self.conflicts:
            lines.append("🔴 พบค่าขัดกัน {} งาน — ผลสองแหล่งเทียบกันไม่ได้".format(
                len(self.conflicts)))
            lines.append("   Vina ที่ seed เดียวกันต้องให้คะแนนเท่ากันเสมอ")
            lines.append("   ตรวจ: เวอร์ชัน Vina / config.yaml / ไฟล์ receptor / cpu_per_job")
            for c in self.conflicts[:10]:
                lines.append("   {}".format(c.describe()))
            if len(self.conflicts) > 10:
                lines.append("   ... และอีก {} งาน".format(len(self.conflicts) - 10))
        else:
            lines.append("ค่าตรงกันทุกงานที่ทับซ้อน — ผลรวมกันได้อย่างปลอดภัย")
        return "\n".join(lines)


def read_results(path: str | Path) -> list[dict[str, str]]:
    """
    อ่าน results.csv หนึ่งไฟล์

    รองรับทั้งไฟล์ที่มีและไม่มี BOM เพราะไฟล์จากโค้ดเดิมเขียนด้วย utf-8 เปล่า
    ส่วนไฟล์ที่เราเขียนใหม่ใส่ BOM ให้ Excel อ่านไทยออก
    """
    path = Path(path)
    if not path.exists():
        return []
    with io.open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def find_results_files(directory: str | Path) -> list[Path]:
    """
    หาไฟล์ results.csv ในโฟลเดอร์ รวมถึงโฟลเดอร์ย่อยหนึ่งชั้น

    รองรับทั้ง  results/craf/results.csv  และ  results/results.csv
    """
    directory = Path(directory)
    found: list[Path] = []
    direct = directory / "results.csv"
    if direct.exists():
        found.append(direct)
    for sub in sorted(directory.glob("*/results.csv")):
        found.append(sub)
    return found


def merge(
    sources: Sequence[str | Path],
    affinity_tolerance: float = 0.0,
    add_source_column: bool = True,
) -> tuple[list[dict[str, str]], MergeReport]:
    """
    รวมผลจากหลายแหล่ง คืน (แถวที่รวมแล้ว, รายงาน)

    affinity_tolerance = 0.0 หมายถึงต้องตรงกันเป๊ะ
    ซึ่งเป็นสิ่งที่ควรเป็น เพราะ Vina กำหนดผลแน่นอนเมื่อ seed และ cpu คงที่
    (CLAUDE.md ระบุว่าความต่างระหว่างสองเครื่องต้องเป็น 0.0000)

    add_source_column เพิ่มคอลัมน์ _source บอกว่าแถวนี้มาจากโฟลเดอร์ไหน
    ------------------------------------------------------------------
    จำเป็นเพราะ results.csv ของ dock_runner บันทึก vina_exe ไว้เป็น path
    สัมพัทธ์ ("vina.exe") ซึ่งเหมือนกันทุกเครื่อง พอรวมผลเครื่อง A กับ B แล้ว
    จะตรวจย้อนไม่ได้เลยว่าแถวไหนมาจากเครื่องอะไร

    ข้อมูลนี้จำเป็นตอนเขียนรายงานและตอนไล่หาสาเหตุถ้าเจอค่าผิดปกติ
    """
    report = MergeReport()
    by_job: dict[str, dict[str, str]] = {}
    seen_in: dict[str, set[str]] = {}
    affinities: dict[str, dict[str, float]] = {}

    for src in sources:
        label = str(src)
        report.sources.append(label)
        rows: list[dict[str, str]] = []
        for f in find_results_files(src):
            rows += read_results(f)
        report.rows_per_source[label] = len(rows)
        report.total_rows += len(rows)

        for row in rows:
            jid = (row.get("job_id") or "").strip()
            if not jid:
                continue
            seen_in.setdefault(jid, set()).add(label)
            try:
                aff = float(row.get("affinity"))
            except (TypeError, ValueError):
                aff = float("nan")
            affinities.setdefault(jid, {})[label] = aff

            if jid in by_job:
                report.duplicate_rows += 1
            else:
                stored = dict(row)
                if add_source_column:
                    stored["_source"] = label
                by_job[jid] = stored

    report.unique_jobs = len(by_job)

    # ตรวจว่างานที่ปรากฏหลายแหล่งให้คะแนนตรงกันไหม
    for jid, per_source in affinities.items():
        values = [v for v in per_source.values() if v == v]      # ตัด NaN
        if len(values) < 2:
            continue
        spread = max(values) - min(values)
        if spread > affinity_tolerance:
            report.conflicts.append(Conflict(jid, dict(per_source), spread))

    # นับงานที่ทับซ้อนกันระหว่างคู่โฟลเดอร์
    for jid, labels in seen_in.items():
        if len(labels) < 2:
            continue
        key = " + ".join(sorted(labels))
        report.overlap[key] = report.overlap.get(key, 0) + 1

    merged = [by_job[k] for k in sorted(by_job)]
    report.conflicts.sort(key=lambda c: -c.spread)
    return merged, report


def write_merged(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """เขียนผลที่รวมแล้ว ใช้ลำดับคอลัมน์เดียวกับของเดิมเพื่อให้เครื่องมืออื่นอ่านต่อได้"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else RESULT_FIELDS
    with io.open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="รวมผล docking จากหลายโฟลเดอร์ และตรวจว่าค่าขัดกันหรือไม่")
    ap.add_argument("sources", nargs="+",
                    help="โฟลเดอร์ผลลัพธ์ เช่น results/craf result/craf")
    ap.add_argument("--out", help="ไฟล์ปลายทาง (ไม่ระบุ = ตรวจอย่างเดียว ไม่เขียน)")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="ยอมให้คะแนนต่างกันได้เท่าไร (ค่าเริ่มต้น 0 = ต้องตรงเป๊ะ)")
    ap.add_argument("--report", help="เขียนรายงานเป็น JSON ที่ path นี้")
    args = ap.parse_args(argv)

    merged, report = merge(args.sources, affinity_tolerance=args.tolerance)

    print("=" * 66)
    print(report.summary())
    print("=" * 66)

    if args.out:
        if not report.is_consistent:
            print("\n🔴 ไม่เขียนไฟล์ เพราะพบค่าขัดกัน — ต้องหาสาเหตุก่อน")
            print("   ถ้ายืนยันว่าต้องการรวมทั้งที่ค่าต่างกัน ให้ใส่ --tolerance")
            return 1
        out = write_merged(merged, args.out)
        print("\nเขียนผลที่รวมแล้ว {:,} งาน -> {}".format(len(merged), out))

    if args.report:
        payload = {
            "sources": report.sources,
            "rows_per_source": report.rows_per_source,
            "total_rows": report.total_rows,
            "unique_jobs": report.unique_jobs,
            "duplicate_rows": report.duplicate_rows,
            "overlap": report.overlap,
            "conflicts": [
                {"job_id": c.job_id, "values": c.values, "spread": c.spread}
                for c in report.conflicts
            ],
        }
        p = Path(args.report)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print("เขียนรายงาน -> {}".format(p))

    return 0 if report.is_consistent else 1


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
