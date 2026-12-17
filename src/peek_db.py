# -*- coding: utf-8 -*-
"""สรุปข้อมูลที่มีในไฟล์ SQLite ด้วยการเชื่อมต่อแบบอ่านอย่างเดียว"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .errors import SetupError


@dataclass
class DbPeek:
    path: str = ""
    #: (ชื่อ receptor, งานทั้งหมด, งานที่มีคะแนนแล้ว)
    receptors: list[tuple[str, int, int]] = field(default_factory=list)
    config_hashes: set[str] = field(default_factory=set)
    error: str = ""

    @property
    def total_scores(self) -> int:
        return sum(done for _n, _t, done in self.receptors)


def peek(path) -> DbPeek:
    """อ่านสรุปของไฟล์หนึ่งไฟล์ โดยไม่เขียนอะไรลงไปเลย"""
    from .merge_db import open_readonly

    p = Path(path)
    con = open_readonly(p)
    try:
        out = DbPeek(path=str(p))
        rows = con.execute(
            """
            SELECT r.name AS name,
                   COUNT(j.id) AS n_jobs,
                   SUM(CASE WHEN s.id IS NOT NULL THEN 1 ELSE 0 END) AS n_done
              FROM receptors r
              LEFT JOIN jobs j   ON j.receptor_id = r.id
              LEFT JOIN scores s ON s.job_id = j.id
             GROUP BY r.id ORDER BY r.name
            """).fetchall()
        out.receptors = [(str(r["name"]), int(r["n_jobs"] or 0),
                          int(r["n_done"] or 0)) for r in rows]
        try:
            out.config_hashes = {
                str(r["config_hash"]) for r in
                con.execute("SELECT DISTINCT config_hash FROM runs")
                if r["config_hash"]}
        except sqlite3.Error:                      # pragma: no cover - ไฟล์เก่า
            out.config_hashes = set()
        return out
    finally:
        con.close()


def format_table(results, active: str | None = None) -> str:
    """
    ตารางสรุปของทุกไฟล์

    🔴 ต้องทำเครื่องหมายไฟล์ที่ไปป์ไลน์ใช้อยู่ให้เห็นชัด
    ผู้ใช้ถามตรง ๆ ว่า "ของฉันไฟล์ไหน" การให้เดาเองคือต้นเหตุของการรวมผิดไฟล์
    """
    lines = ["ไฟล์ฐานข้อมูลที่ตรวจ", ""]
    for path, res in results:
        mark = "  <- ไฟล์ที่ไปป์ไลน์ใช้อยู่" if active and _same(path, active) else ""
        lines.append("  {}{}".format(Path(path).name, mark))
        if res is None:
            lines.append("      (ยังไม่ได้อ่าน)")
            continue
        if res.error:
            lines.append("      🔴 {}".format(res.error))
            continue
        if not res.receptors:
            lines.append("      ไม่มี receptor เลย — อาจไม่ใช่ไฟล์ของโครงงานนี้")
        for name, n_jobs, n_done in res.receptors:
            lines.append("      {:<16}{:>7,} งาน   มีคะแนนแล้ว {:>7,}"
                         .format(name, n_jobs, n_done))
        if res.config_hashes:
            # ตัดให้เหลือ 16 ตัว เท่ากับที่ doctor พิมพ์ จะได้เทียบกันได้ด้วยตา
            short = sorted(h[:16] for h in res.config_hashes)
            lines.append("      config hash  {}{}".format(
                ", ".join(short[:3]),
                "  (+{} ชุด)".format(len(short) - 3) if len(short) > 3 else ""))
    return "\n".join(lines)


def _same(a: str, b: str) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:                                # pragma: no cover
        return str(a) == str(b)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli peek-db",
        description="ดูว่าไฟล์ .sqlite แต่ละไฟล์มีผลอะไรอยู่ (อ่านอย่างเดียว)")
    ap.add_argument("files", nargs="+", help="ไฟล์ .sqlite ที่จะดู")
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        active = str(load_config(args.config)["paths"]["database"])
    except Exception:                              # pragma: no cover - ไม่มี config
        active = None

    results = []
    for f in args.files:
        try:
            results.append((f, peek(f)))
        except SetupError as exc:
            bad = DbPeek(path=f, error=str(exc).splitlines()[0])
            results.append((f, bad))

    print("=" * 70)
    print(format_table(results, active=active))
    print("=" * 70)
    print()
    print("  ไฟล์ของเครื่องนี้คือไฟล์ที่ทำเครื่องหมายไว้เสมอ")
    print("  ไฟล์อื่นเป็นสำเนาที่คัดลอกมา ดูที่จำนวนงานว่ามีผลของอะไรบ้าง")
    return 0


if __name__ == "__main__":                         # pragma: no cover
    sys.exit(main())
