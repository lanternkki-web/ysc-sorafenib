# -*- coding: utf-8 -*-
"""
funnel.py — บันทึกจำนวนโมเลกุลที่เหลือหลังการคัดกรองทุกชั้น

ทำไมต้องมีโมดูลนี้แยกต่างหาก
---------------------------------------------------------------------------
ข้อเสนอโครงงานกำหนดให้ "บันทึก attrition table ทุกขั้นที่มีการกรอง" และต้องนำไป
ทำรูป funnel ในโปสเตอร์ ถ้าปล่อยให้แต่ละสคริปต์พิมพ์จำนวนออกมาเองตามใจ
เราจะไม่มีทางตรวจได้ว่าตัวเลขสอดคล้องกันหรือเปล่า

โมดูลนี้บังคับกฎข้อเดียวที่สำคัญที่สุด: **ตัวเลขต้องบวกลบลงตัว**
  - ทุกชั้น: จำนวนเข้า = จำนวนออก + จำนวนที่ถูกตัด
  - ชั้นที่ติดกัน: จำนวนออกของชั้นก่อน = จำนวนเข้าของชั้นถัดไป

ถ้ากฎนี้ไม่เป็นจริง แปลว่ามีโมเลกุลหายไปหรือโผล่มาโดยไม่มีคำอธิบาย
ซึ่งเป็นสัญญาณว่าโค้ดมีบั๊ก และกรรมการจะจับได้ทันทีถ้าตัวเลขในรายงานไม่ตรงกัน
การตรวจอัตโนมัติตรงนี้จึงกันความผิดพลาดที่ทำให้เสียความน่าเชื่อถือทั้งงาน
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


class FunnelError(ValueError):
    """ตัวเลขในขั้นการคัดกรองไม่สอดคล้องกัน"""


@dataclass
class FunnelStage:
    """หนึ่งชั้นของการคัดกรอง"""
    order: int
    name: str
    n_in: int
    n_out: int
    description: str = ""
    reason: str = ""

    @property
    def n_removed(self) -> int:
        return self.n_in - self.n_out

    @property
    def pct_kept(self) -> float:
        return (100.0 * self.n_out / self.n_in) if self.n_in else 0.0


@dataclass
class Funnel:
    """
    ลำดับชั้นการคัดกรองทั้งหมดของกระบวนการหนึ่ง

    ใช้แบบนี้:
        f = Funnel("library_generation")
        f.record("crem_raw", n_in=3864, n_out=3864, description="ผลดิบจาก CReM")
        f.record("standardize", n_in=3864, n_out=3800, reason="ปรับมาตรฐานไม่ผ่าน")
        f.validate()                    # โยน FunnelError ถ้าตัวเลขไม่ลงตัว
        f.write_csv("data/processed/funnel_library.csv")
    """
    name: str
    stages: list[FunnelStage] = field(default_factory=list)

    def record(
        self,
        name: str,
        n_in: int,
        n_out: int,
        description: str = "",
        reason: str = "",
    ) -> FunnelStage:
        """เพิ่มหนึ่งชั้น ตรวจความสมเหตุสมผลทันทีตั้งแต่ตอนบันทึก"""
        n_in, n_out = int(n_in), int(n_out)
        if n_in < 0 or n_out < 0:
            raise FunnelError("จำนวนติดลบไม่ได้: {} n_in={} n_out={}".format(name, n_in, n_out))
        if n_out > n_in:
            raise FunnelError(
                "ชั้น '{}' มีจำนวนออก ({}) มากกว่าจำนวนเข้า ({}) "
                "การคัดกรองสร้างโมเลกุลใหม่ไม่ได้".format(name, n_out, n_in)
            )
        if any(s.name == name for s in self.stages):
            raise FunnelError("ชื่อชั้นซ้ำ: {}".format(name))

        stage = FunnelStage(
            order=len(self.stages) + 1, name=name, n_in=n_in, n_out=n_out,
            description=description, reason=reason,
        )
        self.stages.append(stage)
        return stage

    def validate(self) -> None:
        """
        ตรวจว่าชั้นที่ติดกันต่อเนื่องกันจริง

        จำนวนออกของชั้นก่อนต้องเท่ากับจำนวนเข้าของชั้นถัดไปเสมอ
        ถ้าไม่เท่า แปลว่ามีโมเลกุลหายไปหรือเพิ่มมาระหว่างสองชั้นโดยไม่มีใครบันทึก
        """
        problems: list[str] = []
        for prev, cur in zip(self.stages, self.stages[1:]):
            if prev.n_out != cur.n_in:
                problems.append(
                    "ชั้น '{}' ออก {} แต่ชั้น '{}' เข้า {} (ต่างกัน {})".format(
                        prev.name, prev.n_out, cur.name, cur.n_in,
                        cur.n_in - prev.n_out)
                )
        if problems:
            raise FunnelError("ตัวเลขไม่ต่อเนื่อง: " + " | ".join(problems))

    @property
    def n_start(self) -> int:
        return self.stages[0].n_in if self.stages else 0

    @property
    def n_final(self) -> int:
        return self.stages[-1].n_out if self.stages else 0

    @property
    def total_removed(self) -> int:
        return self.n_start - self.n_final

    def to_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "order": s.order,
                "stage": s.name,
                "description": s.description,
                "n_in": s.n_in,
                "n_out": s.n_out,
                "n_removed": s.n_removed,
                "pct_kept": round(s.pct_kept, 2),
                "reason": s.reason,
            }
            for s in self.stages
        ]

    def write_csv(self, path: str | Path) -> Path:
        """
        เขียน attrition table ลง CSV

        ใช้ encoding "utf-8-sig" (UTF-8 พร้อม BOM) ไม่ใช่ utf-8 เฉย ๆ
        เพราะ Excel บน Windows ภาษาไทยจะอ่าน UTF-8 ที่ไม่มี BOM เป็น cp874
        ทำให้ข้อความไทยกลายเป็นตัวยึกยือ การใส่ BOM บอก Excel ว่าไฟล์นี้เป็น UTF-8
        (ปัญหาเดียวกับที่เคยเจอตอน subprocess อ่าน stderr เพี้ยนบน Windows)
        """
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.to_rows()
        fields = ["order", "stage", "description", "n_in", "n_out",
                  "n_removed", "pct_kept", "reason"]
        with io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def summary_text(self) -> str:
        """สรุปสั้น ๆ สำหรับพิมพ์ดูตอนรัน"""
        self.validate()
        lines = ["funnel: {}".format(self.name),
                 "{:<4}{:<28}{:>8}{:>8}{:>9}{:>9}".format(
                     "ชั้น", "ขั้นตอน", "เข้า", "ออก", "ถูกตัด", "คงเหลือ%")]
        for s in self.stages:
            lines.append("{:<4}{:<28}{:>8,}{:>8,}{:>9,}{:>8.1f}%".format(
                s.order, s.name, s.n_in, s.n_out, s.n_removed, s.pct_kept))
        lines.append("รวม: {:,} -> {:,} (ตัดออก {:,})".format(
            self.n_start, self.n_final, self.total_removed))
        return "\n".join(lines)


def funnel_from_counts(name: str, counts: Iterable[tuple[str, int]]) -> Funnel:
    """
    สร้าง Funnel จากลำดับ (ชื่อขั้นตอน, จำนวนที่เหลือ)

    สะดวกกว่าเวลาเรามีแค่ "จำนวนที่เหลือหลังแต่ละขั้น" ซึ่งเป็นรูปแบบที่
    บันทึกง่ายที่สุดระหว่างรัน โดยจำนวนเข้าของแต่ละชั้นคือจำนวนออกของชั้นก่อนหน้า
    """
    items = list(counts)
    if not items:
        raise FunnelError("ต้องมีอย่างน้อย 1 ขั้นตอน")
    funnel = Funnel(name)
    prev = items[0][1]
    funnel.record(items[0][0], n_in=prev, n_out=prev, description="จุดตั้งต้น")
    for stage_name, n_out in items[1:]:
        funnel.record(stage_name, n_in=prev, n_out=n_out)
        prev = n_out
    return funnel
