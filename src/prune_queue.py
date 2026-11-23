# -*- coding: utf-8 -*-
"""
prune_queue.py — ลบงานที่ยังไม่ได้ทำออกจากคิว

ใช้เมื่อไหร่
---------------------------------------------------------------------------
`enqueue` จับทุกโครงสร้างคูณทุก receptor ซึ่งถูกต้องสำหรับไลบรารีอนุพันธ์
เพราะเราอยากได้คะแนนของทุกตัวกับทุกเป้าหมาย

แต่ผิดสำหรับ **สารอ้างอิง** ซึ่งต้องคู่กับเป้าหมายของตัวเองเท่านั้น
(สารอ้างอิงของ C-RAF คือสารที่มีข้อมูล IC50 กับ C-RAF จริง เอาไป dock
กับ VEGFR2 ก็ได้ตัวเลข แต่ตัวเลขนั้นไม่มีความหมาย)

และผิดเมื่อตัดสินใจภายหลังว่าจะไม่ทำ receptor บางตัว

🔴 เส้นที่ห้ามข้าม: ไม่ลบงานที่มีคะแนนแล้วเด็ดขาด
---------------------------------------------------------------------------
งานที่ยังไม่ได้ทำ ลบแล้วสร้างใหม่ได้ในไม่กี่วินาทีด้วย enqueue
แต่งานที่มีคะแนนแล้วคือผลการคำนวณจริงที่ใช้เวลาเป็นนาทีต่อชิ้น
บางชิ้นมาจากการรันข้ามคืนซึ่งทำซ้ำไม่ได้ในเวลาอันสั้น

จึงตรวจจากตาราง scores โดยตรง ไม่พึ่งคอลัมน์ status เพียงอย่างเดียว
เพราะถ้าสถานะเพี้ยนด้วยเหตุใดก็ตาม ผลการคำนวณจะหายอย่างกู้ไม่ได้

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli prune-queue                      # ดูว่าจะลบอะไรบ้าง
    python -m src.cli prune-queue --apply              # ลบจริง
    python -m src.cli prune-queue --receptor braf_1uwh # เฉพาะ receptor เดียว
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Sequence

from .errors import SetupError


@dataclass
class PruneReport:
    matched: int = 0           # งานที่เข้าเกณฑ์และยังไม่มีคะแนน
    protected: int = 0         # งานที่เข้าเกณฑ์แต่มีคะแนนแล้ว จึงไม่ลบ
    deleted: int = 0           # ลบจริงไปเท่าไร (0 เมื่อเป็นการดูเฉย ๆ)
    applied: bool = False
    receptor: str | None = None

    def summary(self) -> str:
        scope = ("ทุก receptor" if self.receptor is None
                 else "เฉพาะ receptor {}".format(self.receptor))
        lines = ["ล้างคิวงานที่ยังไม่ได้ทำ ({})".format(scope), ""]
        lines += [
            "  {:<40} {:>8,}".format("งานที่ยังไม่ได้ทำ", self.matched),
            "  {:<40} {:>8,}".format("งานที่มีคะแนนแล้ว (ไม่แตะ)", self.protected),
        ]
        lines.append("")
        if self.applied:
            lines.append("ลบไปแล้ว {:,} งาน".format(self.deleted))
            lines.append("สร้างคิวใหม่ได้ด้วย: python -m src.cli enqueue")
        else:
            lines.append("นี่เป็นการดูเฉย ๆ ยังไม่ได้ลบอะไร")
            lines.append("ถ้าตัวเลขถูกต้องแล้ว ใส่ --apply เพื่อลบจริง")
        return "\n".join(lines)


def prune_pending_jobs(
    db,
    receptor: str | None = None,
    apply: bool = False,
) -> PruneReport:
    """
    ลบงานที่ยังไม่มีคะแนนออกจากคิว คืนรายงาน

    apply=False (ค่าเริ่มต้น) คือดูเฉย ๆ ไม่ลบอะไร
    คำสั่งที่ลบข้อมูลทันทีที่พิมพ์ผิด คือคำสั่งที่รอทำลายงานของใครสักคน
    """
    report = PruneReport(applied=bool(apply), receptor=receptor)

    params: list = []
    where = "1=1"
    if receptor is not None:
        row = db.conn.execute(
            "SELECT id FROM receptors WHERE name = ?", (receptor,)).fetchone()
        if row is None:
            known = [r["name"] for r in db.conn.execute(
                "SELECT name FROM receptors ORDER BY name")]
            raise SetupError(
                "ไม่พบ receptor ชื่อ {!r} ในฐานข้อมูล\n"
                "  ที่มีอยู่: {}".format(receptor, ", ".join(known) or "(ยังไม่มีเลย)"))
        where = "j.receptor_id = ?"
        params.append(int(row["id"]))

    # แยกสองกลุ่มด้วยการมีอยู่ของคะแนน ไม่ใช่ด้วยคอลัมน์ status
    scored = db.conn.execute(
        "SELECT COUNT(*) AS n FROM jobs j "
        "WHERE {} AND EXISTS (SELECT 1 FROM scores s WHERE s.job_id = j.id)".format(where),
        params).fetchone()["n"]
    unscored = db.conn.execute(
        "SELECT COUNT(*) AS n FROM jobs j "
        "WHERE {} AND NOT EXISTS (SELECT 1 FROM scores s WHERE s.job_id = j.id)".format(where),
        params).fetchone()["n"]

    report.protected = int(scored)
    report.matched = int(unscored)

    if not apply or report.matched == 0:
        return report

    with db.transaction():
        cur = db.conn.execute(
            "DELETE FROM jobs WHERE id IN ("
            "  SELECT j.id FROM jobs j WHERE {} "
            "   AND NOT EXISTS (SELECT 1 FROM scores s WHERE s.job_id = j.id))".format(where),
            params)
        report.deleted = int(cur.rowcount)
    return report


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="ลบงานที่ยังไม่ได้ทำออกจากคิว (ไม่แตะงานที่มีคะแนนแล้ว)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", help="จำกัดเฉพาะ receptor ชื่อนี้")
    ap.add_argument("--apply", action="store_true",
                    help="ลบจริง (ถ้าไม่ใส่คือดูเฉย ๆ)")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    report = prune_pending_jobs(db, receptor=args.receptor, apply=args.apply)

    print("=" * 70)
    print(report.summary())
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
