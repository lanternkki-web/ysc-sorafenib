# -*- coding: utf-8 -*-
"""
split_work.py — วางแผนแบ่งงาน docking ข้ามเครื่อง แล้วพิมพ์ขั้นตอนให้ครบ

ทำไมต้องมีเครื่องมือนี้
---------------------------------------------------------------------------
การแบ่งงานสองเครื่องมีรายละเอียดที่พลาดง่ายหลายจุด
  - เลข shard ต้องไม่ซ้ำและต้องครบทุกช่อง ไม่งั้นงานตกหล่นหรือทำซ้ำ
  - ต้องคัดลอกฐานข้อมูลก่อนเริ่ม ไม่ใช่ต่างคนต่างสร้างคิว
  - ต้องรวมผลกลับมาด้วย merge-db ไม่ใช่ merge (คนละรูปแบบไฟล์)

🔴 และเรื่องที่คนมักลืม: สองเครื่องมักเร็วไม่เท่ากัน
---------------------------------------------------------------------------
ถ้าแบ่งครึ่ง-ครึ่งตายตัวทั้งที่เครื่องหนึ่งเร็วกว่า เครื่องเร็วจะเสร็จก่อน
แล้วนั่งว่าง ส่วนเครื่องช้ากลายเป็นคอขวด **เวลารวมจึงเท่ากับเวลาของเครื่องช้า**
ไม่ใช่ครึ่งหนึ่งของเวลาเดิมอย่างที่คิด

วิธีแก้: แบ่งเป็นช่องย่อยมากกว่าจำนวนเครื่อง แล้วให้เครื่องเร็วรับหลายช่อง
เช่นเครื่อง B เร็วเป็นสองเท่าของ A ก็แบ่งเป็น 3 ช่อง ให้ A หนึ่งช่อง B สองช่อง

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli split-work --machines 2
    python -m src.cli split-work --machines 2 --jobs-per-hour 94 188
    python -m src.cli split-work --machines 2 --weights 1 2
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

# เพดานของสัดส่วนความเร็ว กันไม่ให้จำนวนช่องบานปลาย
# ถ้าเครื่องหนึ่งเร็วกว่าอีกเครื่องเกินเท่านี้ การแบ่งงานให้เครื่องช้า
# แทบไม่ช่วยอะไรอยู่แล้ว และช่องจำนวนมากทำให้คำสั่งที่ต้องพิมพ์ยุ่งเกินจำเป็น
MAX_SPEED_RATIO = 8


@dataclass
class MachinePlan:
    """งานของเครื่องหนึ่งเครื่อง"""
    index: int
    of: int
    shards: list[int] = field(default_factory=list)
    n_jobs: int = 0
    hours: float | None = None

    def commands(self) -> list[str]:
        """คำสั่งที่ต้องพิมพ์บนเครื่องนี้ หนึ่งบรรทัดต่อหนึ่งหน้าต่าง"""
        return ["python -m src.cli dock --shard {} --of {}".format(s, self.of)
                for s in self.shards]


def _weights_from_speed(jobs_per_hour: Sequence[float]) -> list[int]:
    """
    แปลงความเร็วที่วัดได้ (งาน/ชม.) เป็นจำนวนช่องที่แต่ละเครื่องควรรับ

    ปัดเทียบกับเครื่องที่ช้าที่สุด เพราะเราสนใจ "เร็วกว่ากี่เท่า"
    ไม่ใช่ค่าสัมบูรณ์ ความต่างเล็กน้อย (เช่น 94 กับ 100) จึงปัดเป็น 1:1
    ซึ่งดีกว่าการแบ่งซับซ้อนเพื่อประโยชน์ที่แทบไม่มี
    """
    speeds = [float(s) for s in jobs_per_hour]
    if any(s <= 0 for s in speeds):
        raise ValueError("ความเร็วต้องมากกว่า 0 ทุกเครื่อง ได้รับ {}".format(speeds))
    slowest = min(speeds)
    return [max(1, min(MAX_SPEED_RATIO, int(round(s / slowest)))) for s in speeds]


def plan_split(
    n_machines: int,
    weights: Sequence[int] | None = None,
    jobs_per_hour: Sequence[float] | None = None,
    n_pending: int | None = None,
) -> list[MachinePlan]:
    """
    วางแผนว่าเครื่องไหนรับ shard อะไรบ้าง คืนรายการแผนเรียงตามเครื่อง

    weights        ระบุสัดส่วนเอง (จำนวนช่องที่แต่ละเครื่องรับ)
    jobs_per_hour  ให้คำนวณสัดส่วนจากความเร็วที่วัดได้จาก benchmark
    n_pending      จำนวนงานที่รออยู่ ใช้ประมาณว่าแต่ละเครื่องได้กี่งาน
    """
    n_machines = int(n_machines)
    if n_machines < 1:
        raise ValueError("ต้องมีอย่างน้อยหนึ่งเครื่อง ได้รับ {}".format(n_machines))

    if weights is None and jobs_per_hour is not None:
        if len(jobs_per_hour) != n_machines:
            raise ValueError(
                "ความเร็วต้องมีครบทุกเครื่อง: {} เครื่อง แต่ให้มา {} ค่า".format(
                    n_machines, len(jobs_per_hour)))
        weights = _weights_from_speed(jobs_per_hour)

    if weights is None:
        weights = [1] * n_machines

    weights = [int(w) for w in weights]
    if len(weights) != n_machines:
        raise ValueError(
            "น้ำหนักต้องมีครบทุกเครื่อง: {} เครื่อง แต่ให้มา {} ค่า".format(
                n_machines, len(weights)))
    if any(w <= 0 for w in weights):
        raise ValueError(
            "น้ำหนักต้องมากกว่า 0 ทุกเครื่อง เพราะเครื่องที่ได้ 0 จะไม่ได้งานเลย "
            "ได้รับ {}".format(weights))

    of = sum(weights)
    plans: list[MachinePlan] = []
    next_shard = 0
    cumulative = 0
    taken = 0

    for i, w in enumerate(weights):
        plan = MachinePlan(index=i, of=of)
        plan.shards = list(range(next_shard, next_shard + w))
        next_shard += w

        if n_pending is not None:
            cumulative += w
            # แบ่งด้วยยอดสะสม เพื่อให้ผลรวมเท่ากับ n_pending พอดีเสมอ
            # ถ้าปัดทีละเครื่องแยกกัน เศษจะหายหรือเกินได้
            upto = int(round(int(n_pending) * cumulative / of))
            plan.n_jobs = upto - taken
            taken = upto

        if jobs_per_hour is not None and n_pending is not None:
            speed = float(jobs_per_hour[i])
            plan.hours = plan.n_jobs / speed if speed > 0 else None

        plans.append(plan)

    return plans


# ===========================================================================
# CLI
# ===========================================================================

def _format_plan(
    plans: Sequence[MachinePlan],
    n_pending: int | None,
    names: Sequence[str] | None = None,
) -> str:
    lines: list[str] = []
    of = plans[0].of
    lines.append("แบ่งงานเป็น {} ช่อง ให้ {} เครื่อง".format(of, len(plans)))
    if n_pending is not None:
        lines.append("งานที่รออยู่ทั้งหมด {:,} งาน".format(n_pending))
    lines.append("")

    for p in plans:
        label = (names[p.index] if names and p.index < len(names)
                 else "เครื่องที่ {}".format(p.index + 1))
        head = "  {} — ช่อง {}".format(label, ", ".join(str(s) for s in p.shards))
        if n_pending is not None:
            head += "  (~{:,} งาน".format(p.n_jobs)
            head += ", ~{:.1f} ชม.)".format(p.hours) if p.hours else ")"
        lines.append(head)
        for cmd in p.commands():
            lines.append("      {}".format(cmd))
        if len(p.shards) > 1:
            lines.append("      (เปิดคนละหน้าต่าง รันพร้อมกันได้เลย)")
        lines.append("")

    return "\n".join(lines)


def _format_checklist(plans: Sequence[MachinePlan]) -> str:
    n = len(plans)
    lines = [
        "ขั้นตอนทั้งหมด เรียงตามลำดับที่ต้องทำ",
        "=" * 70,
        "",
        "1) ทุกเครื่องต้องใช้โค้ดและ config ชุดเดียวกัน",
        "     git pull",
        "     python -m pytest -q",
        "     python -m src.cli doctor",
        "   🔴 config hash ของทุกเครื่องต้องตรงกันทุกตัวอักษร ถ้าต่างให้หยุดก่อน",
        "",
        "2) สร้างคิวงานบนเครื่องเดียวเท่านั้น (ทำไปแล้วถ้าคิวมีงานรออยู่)",
        "   ห้ามให้แต่ละเครื่องสร้างคิวเอง เพราะการแบ่งช่องใช้เลข id ของงาน",
        "   ถ้า id เหลื่อมกัน งานบางชิ้นจะไม่มีเครื่องไหนทำเลย",
        "",
        "3) คัดลอก db/ysc.sqlite จากเครื่องที่สร้างคิว ไปให้ทุกเครื่อง",
        "   🔴 คัดลอกครั้งเดียวตอนเริ่ม ห้ามวางไฟล์เดียวบน OneDrive/Drive",
        "      แล้วให้หลายเครื่องเขียนพร้อมกัน ฐานข้อมูลจะเสียหาย",
        "",
        "4) คัดลอกไฟล์ receptor .pdbqt ให้ตรงกันทุกเครื่อง",
        "   ต้องเป็นไฟล์เดียวกันเป๊ะ ห้ามแปลงใหม่ — ถ้าไม่ตรง dock จะหยุดให้เอง",
        "",
        "5) แต่ละเครื่องรันคำสั่งของตัวเองตามตารางข้างบน",
        "",
        "6) ดูความคืบหน้าได้ทุกเมื่อ (เปิดอีกหน้าต่าง)",
        "     python -m src.cli status",
        "",
        "7) ทุกเครื่องเสร็จแล้ว รวบรวมไฟล์ .sqlite ของทุกเครื่องมาไว้เครื่องเดียว",
        "   ตั้งชื่อไม่ให้ซ้ำกัน เช่น ysc_m1.sqlite ysc_m2.sqlite",
        "",
        "8) รวมผล",
        "     python -m src.cli merge-db --inputs {} --out db/merged.sqlite".format(
            " ".join("db/ysc_m{}.sqlite".format(i + 1) for i in range(n))),
        "   ใช้ merge-db ไม่ใช่ merge — merge ใช้กับไฟล์ results.csv ของสคริปต์รุ่นเก่า",
        "",
        "   ถ้าขึ้นว่าพบค่าขัดกัน แปลว่าสองเครื่องให้คะแนนงานเดียวกันไม่เท่ากัน",
        "   ต้องหาสาเหตุก่อน ห้ามข้าม (เวอร์ชัน Vina / config / ไฟล์ receptor)",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="วางแผนแบ่งงาน docking ข้ามเครื่อง แล้วพิมพ์ขั้นตอนให้ครบ")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--machines", type=int, default=2, help="จำนวนเครื่องที่จะใช้")
    ap.add_argument("--weights", type=int, nargs="*",
                    help="สัดส่วนงานของแต่ละเครื่อง เช่น --weights 1 2")
    ap.add_argument("--jobs-per-hour", type=float, nargs="*",
                    help="ความเร็วของแต่ละเครื่องจาก benchmark เช่น --jobs-per-hour 94 188")
    ap.add_argument("--names", nargs="*", help="ชื่อเรียกของแต่ละเครื่อง")
    args = ap.parse_args(argv)

    # 🔴 ห้ามสร้างฐานข้อมูลที่นี่เด็ดขาด
    #
    # Database.init_schema() สร้างไฟล์ให้เองถ้ายังไม่มี คำสั่งที่เปิดฐานข้อมูล
    # เพียงเพื่อ "นับงานที่รออยู่" จึงทิ้งไฟล์เปล่าไว้เป็นผลข้างเคียง
    #
    # ไฟล์เปล่านั้นจะถูก git add -A กวาดไปด้วย แล้วตอนอีกเครื่อง pull
    # มันจะไปทับฐานข้อมูลจริงที่มีผลการคำนวณหลายร้อยชั่วโมง
    # (เกิดขึ้นจริงแล้วเมื่อ 2026-11-24 โชคดีที่ git ปฏิเสธ merge ไว้ทัน)
    #
    # คำสั่งที่แค่วางแผนต้องไม่เปลี่ยนแปลงอะไรบนดิสก์เลย
    n_pending: int | None = None
    try:
        config = load_config(args.config)
        db_path = Path(config["paths"]["database"])
        if db_path.exists():
            db = Database(db_path, config=config)
            n_pending = int(db.pending_count())
            db.close()
    except Exception:
        # วางแผนได้แม้ยังไม่มีฐานข้อมูล แค่ไม่มีตัวเลขงานให้ประมาณ
        n_pending = None

    plans = plan_split(
        n_machines=args.machines,
        weights=args.weights or None,
        jobs_per_hour=args.jobs_per_hour or None,
        n_pending=n_pending,
    )

    print("=" * 70)
    print(_format_plan(plans, n_pending, args.names))
    print(_format_checklist(plans))
    print("=" * 70)

    if args.jobs_per_hour is None and args.weights is None and len(plans) > 1:
        print()
        print("💡 ตอนนี้แบ่งเท่ากันทุกเครื่อง ถ้าเครื่องเร็วไม่เท่ากัน")
        print("   ให้วัดด้วย benchmark ทุกเครื่องก่อน แล้วรันใหม่แบบนี้")
        print("     python -m src.cli split-work --machines {} --jobs-per-hour <เครื่อง1> <เครื่อง2>"
              .format(len(plans)))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
