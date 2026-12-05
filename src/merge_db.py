# -*- coding: utf-8 -*-
"""
merge_db.py — รวมผล docking จากฐานข้อมูลของหลายเครื่องให้เป็นไฟล์เดียว

ต่างจาก merge_results.py อย่างไร
---------------------------------------------------------------------------
merge_results.py  รวมไฟล์ results.csv ของ legacy/dock_runner.py (สคริปต์รุ่นเก่า)
merge_db.py       รวมไฟล์ .sqlite ของ pipeline ปัจจุบัน (src/worker.py)

pipeline ปัจจุบันเขียนผลลงฐานข้อมูลอย่างเดียว ไม่ได้เขียน CSV
ผลจาก `python -m src.cli dock --shard 0 --of 2` จึงต้องรวมด้วยไฟล์นี้

วิธีใช้จริงทั้งกระบวนการ
---------------------------------------------------------------------------
    # ทำครั้งเดียวบนเครื่องใดเครื่องหนึ่ง
    python -m src.cli generate --mode import --csv ligands/library_filtered.csv
    python -m src.cli enqueue

    # คัดลอก db/ysc.sqlite ไปอีกเครื่องก่อนเริ่ม dock
    # 🔴 คัดลอกตอนเริ่มครั้งเดียวเท่านั้น ห้ามวางไฟล์เดียวบน OneDrive
    #    แล้วให้สองเครื่องเขียนพร้อมกัน — SQLite ล็อกไฟล์ข้ามเครือข่ายไม่น่าเชื่อถือ

    เครื่อง A:  python -m src.cli dock --shard 0 --of 2
    เครื่อง B:  python -m src.cli dock --shard 1 --of 2

    # จบงานแล้วคัดลอกไฟล์ของอีกเครื่องมารวมกัน
    python -m src.cli merge-db --inputs db/machine_a.sqlite db/machine_b.sqlite \\
                               --out db/merged.sqlite

ทำไมรวมด้วย cache_key ไม่ใช่เลข id
---------------------------------------------------------------------------
cache_key คำนวณจากเนื้อหาของงาน (โครงสร้าง + receptor + พารามิเตอร์)
งานเดียวกันจากคนละเครื่องจึงได้คีย์เดียวกันเสมอ ส่วนเลข id เป็นแค่ลำดับ
ที่ SQLite แจกให้ ซึ่งบังเอิญตรงกันเพราะคัดลอกไฟล์กันมาเท่านั้น

🔴 สิ่งที่สำคัญกว่าการรวมสำเร็จ
---------------------------------------------------------------------------
Vina ที่ seed เดียวกัน ลิแกนด์เดียวกัน box เดียวกัน ต้องให้คะแนนเท่ากันทุกครั้ง
ไม่ว่ารันเครื่องไหน ถ้างานเดียวกันได้คะแนนต่างกัน แปลว่ามีอย่างใดอย่างหนึ่งผิด
และผลจากสองเครื่องเอามาจัดอันดับร่วมกันไม่ได้

เครื่องมือนี้จึงรายงานทุกกรณีที่ค่าไม่ตรงกัน และไม่เขียนไฟล์ผลลัพธ์
แทนที่จะเลือกค่าใดค่าหนึ่งมาเงียบ ๆ ซึ่งเท่ากับซ่อนหลักฐานว่าทำซ้ำไม่ได้
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from urllib.request import pathname2url

from .errors import SetupError


@dataclass
class ScoreConflict:
    """งานเดียวกันแต่คะแนนไม่ตรงกัน — สัญญาณว่าการทดลองทำซ้ำไม่ได้"""
    cache_key: str
    values: dict[str, float]          # ชื่อแหล่ง -> affinity
    spread: float

    def describe(self) -> str:
        parts = ", ".join("{}={:.4f}".format(k, v) for k, v in sorted(self.values.items()))
        return "{}  ต่างกัน {:.4f}  ({})".format(self.cache_key[:16], self.spread, parts)


@dataclass
class DbMergeReport:
    sources: list[str] = field(default_factory=list)
    scored_per_source: dict[str, int] = field(default_factory=dict)
    total_jobs: int = 0
    scored_jobs: int = 0
    missing_jobs: int = 0
    overlap: dict[str, int] = field(default_factory=dict)
    shared_baseline: int = 0
    conflicts: list[ScoreConflict] = field(default_factory=list)
    queue_mismatch: list[str] = field(default_factory=list)
    queue_notes: list[str] = field(default_factory=list)
    config_mismatch: list[str] = field(default_factory=list)
    config_hash_only_on_one_machine: list[str] = field(default_factory=list)
    config_acknowledged: list[str] = field(default_factory=list)
    job_config_mismatch: list[str] = field(default_factory=list)
    dropped_scores: int = 0
    written_to: str | None = None

    @property
    def is_consistent(self) -> bool:
        """
        🔴 "จำนวนงานไม่เท่ากัน" ถูกย้ายออกจากเหตุผลที่ปฏิเสธการรวม

        รุ่นแรกนับ queue_mismatch ที่มาจาก "จำนวนงานไม่เท่ากัน" เป็นเหตุให้
        ปฏิเสธ ทั้งที่เป็นเรื่องปกติของการแบ่งงานกันทำ — ใครเข้าคิวเพิ่มทีหลัง
        คิวก็ไม่เท่ากัน การรวมจับคู่ด้วย cache_key จึงยังถูกต้องทุกประการ
        ผลคือคะแนนที่ dock มาแล้ว 784 งานรวมเข้าด้วยกันไม่ได้เลย
        ตอนนี้จึงเหลือเป็นคำเตือน (queue_notes)

        ส่วน config_mismatch ยังบล็อกอยู่ เพราะข้อมูลในฐานข้อมูลแยกไม่ได้ว่า
        เป็นชุดที่ตั้งใจให้พารามิเตอร์ต่าง หรือมีคนแก้ config.yaml กลางทาง
        ผู้ที่รันคำสั่งต้องระบุ hash ที่ยอมรับเองด้วย --expect-config
        """
        return not (self.conflicts or self.queue_mismatch
                    or self.config_mismatch or self.job_config_mismatch
                    or self.dropped_scores)

    def summary(self) -> str:
        lines = ["รวมผล docking จากฐานข้อมูล {} ไฟล์".format(len(self.sources)), ""]
        for src in self.sources:
            lines.append("  {:<44} {:>8,} งานที่มีคะแนน".format(
                Path(src).name, self.scored_per_source.get(src, 0)))

        lines += [
            "",
            "  {:<44} {:>8,}".format("งานในคิวทั้งหมด", self.total_jobs),
            "  {:<44} {:>8,}".format("งานที่มีคะแนนแล้วหลังรวม", self.scored_jobs),
            "  {:<44} {:>8,}".format("งานที่ยังไม่มีใครทำ", self.missing_jobs),
        ]

        if self.shared_baseline:
            lines += [
                "",
                "  {:<44} {:>8,} งาน".format(
                    "คะแนนเดิมที่ทุกเครื่องมีอยู่ก่อนเริ่ม", self.shared_baseline),
                "    (มาจากการคัดลอกฐานข้อมูลไปตั้งต้น ไม่ใช่การ dock ซ้ำ)",
            ]

        if self.overlap:
            lines += ["", "🔴 งานที่ถูก dock ซ้ำจริงระหว่างเครื่อง (เสียเวลาเครื่องฟรี):"]
            for pair, n in sorted(self.overlap.items()):
                lines.append("  {:<44} {:>8,} งาน".format(pair, n))
            lines.append("    ถ้าตัวเลขนี้เยอะผิดปกติ แปลว่าการแบ่ง shard มีบั๊ก")

        lines.append("")
        if self.queue_mismatch:
            lines.append("🔴 id ของสองเครื่องชี้ไปคนละงาน — รวมผลไม่ได้")
            lines.append("   การแบ่ง shard ใช้ jobs.id % of ถ้า id เหลื่อมกัน")
            lines.append("   งานบางชิ้นจะไม่มีเครื่องไหนทำเลยโดยไม่มีสัญญาณเตือน")
            for m in self.queue_mismatch[:10]:
                lines.append("   {}".format(m))
            lines.append("")
            lines.append("   วิธีที่ถูกต้อง: สร้างคิวครั้งเดียวบนเครื่องเดียว")
            lines.append("   แล้วคัดลอกไฟล์ .sqlite ไปอีกเครื่องก่อนเริ่ม dock")

        if self.dropped_scores:
            lines.append("🔴 มีคะแนน {:,} งานที่ไฟล์ฐานไม่มีในคิว — จะหายไป".format(
                self.dropped_scores))
            lines.append("   ไฟล์แรกในรายการคือไฟล์ฐาน คิวของมันเป็นตัวกำหนด")
            lines.append("   ว่าเก็บคะแนนของงานไหนได้")
            lines.append("")
            lines.append("   วิธีแก้: ใส่ไฟล์ที่คิวครบที่สุดไว้ก่อนใน --inputs")

        if self.job_config_mismatch:
            lines.append("🔴 งานเดียวกันถูกคำนวณด้วย config ต่างกัน — เทียบกันไม่ได้")
            lines.append("   คะแนนที่คำนวณด้วยพารามิเตอร์ต่างกันเอามาจัดอันดับร่วมกันไม่ได้")
            for m in self.job_config_mismatch[:10]:
                lines.append("   {}".format(m))
            lines.append("")
            lines.append("   เทียบด้วย: python -m src.cli doctor  (ดูบรรทัด config hash)")

        if self.config_mismatch:
            lines.append("🔴 แต่ละเครื่องใช้ config คนละชุด — คะแนนเทียบกันไม่ได้")
            lines.append("   คะแนนที่คำนวณด้วยพารามิเตอร์ต่างกันเอามาจัดอันดับร่วมกันไม่ได้")
            for m in self.config_mismatch:
                lines.append("   {}".format(m))
            lines.append("")
            lines.append("   เทียบด้วย: python -m src.cli doctor  (ดูบรรทัด config hash)")
            if self.config_hash_only_on_one_machine:
                lines.append("")
                lines.append("   ถ้าต่างกันโดยเจตนา (เช่นชุด seed variance ที่ dock")
                lines.append("   ด้วย random seed อื่น) ให้ยืนยันเป็นรายตัว:")
                lines.append("     python -m src.cli merge-db --inputs ... \\")
                lines.append("       {}".format(" ".join(
                    "--expect-config {}".format(h)
                    for h in self.config_hash_only_on_one_machine)))

        if self.config_acknowledged:
            lines.append("⚠️  รับทราบว่า config ต่างกันโดยเจตนา: {}".format(
                ", ".join(h[:16] for h in self.config_acknowledged)))
            lines.append("   คะแนนจาก config เหล่านี้ห้ามนำไปจัดอันดับร่วมกับชุดหลัก")
            lines.append("")

        if self.queue_notes:
            lines.append("⚠️  คิวงานของสองไฟล์ไม่เท่ากัน (รวมได้ แต่ควรรู้ไว้)")
            for m in self.queue_notes[:10]:
                lines.append("   {}".format(m))
            lines.append("   การรวมจับคู่ด้วย cache_key จึงไม่ผิด แต่ถ้าแบ่งงาน")
            lines.append("   ด้วย --shard/--of ข้ามไฟล์คู่นี้ งานที่มีแค่ไฟล์เดียว")
            lines.append("   จะไม่มีใครรับไป — แบ่งด้วย --selected-by แทน")
            lines.append("")


        if self.conflicts:
            lines.append("🔴 พบค่าขัดกัน {} งาน — ผลสองเครื่องเทียบกันไม่ได้".format(
                len(self.conflicts)))
            lines.append("   Vina ที่ seed เดียวกันต้องให้คะแนนเท่ากันเสมอ")
            lines.append("   ตรวจ: เวอร์ชัน Vina / config hash / ไฟล์ receptor / cpu_per_job")
            for c in self.conflicts[:10]:
                lines.append("   {}".format(c.describe()))
            if len(self.conflicts) > 10:
                lines.append("   ... และอีก {} งาน".format(len(self.conflicts) - 10))

        if self.is_consistent:
            lines.append("ค่าตรงกันทุกงานที่ทับซ้อน — ผลรวมกันได้อย่างปลอดภัย")
            if self.missing_jobs:
                lines.append("⚠️  ยังมีงานที่ไม่มีใครทำอีก {:,} งาน".format(self.missing_jobs))
        return "\n".join(lines)


# ===========================================================================
# การอ่านฐานข้อมูลต้นทาง
# ===========================================================================

def open_readonly(path: str | Path) -> sqlite3.Connection:
    """
    เปิดฐานข้อมูลแบบอ่านอย่างเดียว

    ข้อมูล docking ใช้เวลาหลายชั่วโมงกว่าจะได้มา ถ้า merge เขียนทับไฟล์ต้นทาง
    แล้วพลาด จะไม่มีอะไรให้กลับไปตั้งต้นใหม่ได้เลย การบังคับ mode=ro
    ทำให้ความผิดพลาดแบบนั้นเป็นไปไม่ได้ ไม่ใช่แค่ "ตั้งใจจะไม่ทำ"
    """
    p = Path(path)

    if p.is_dir():
        raise SetupError(
            "{} เป็นโฟลเดอร์ ไม่ใช่ไฟล์ฐานข้อมูล\n"
            "ระบุไฟล์ .sqlite ที่อยู่ข้างในแทน".format(p))

    if not p.exists():
        raise SetupError(missing_input_message(p))

    uri = "file:{}?mode=ro".format(pathname2url(str(p.resolve())))
    try:
        con = sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError as exc:        # pragma: no cover - ระบบไฟล์
        raise SetupError("เปิด {} ไม่ได้: {}".format(p, exc)) from exc
    con.row_factory = sqlite3.Row
    return con


def missing_input_message(p: Path) -> str:
    """
    ข้อความตอนหาไฟล์ไม่เจอ — ต้องชี้เป้าให้ได้ว่าพิมพ์ชื่อผิดตรงไหน

    สาเหตุที่พบบ่อยที่สุดคือชื่อไฟล์มีช่องว่าง เช่น Windows ตั้งชื่อ
    'from_friend (2).sqlite' ให้อัตโนมัติเมื่อดาวน์โหลดซ้ำ พอพิมพ์คำสั่ง
    โดยไม่ใส่เครื่องหมายคำพูด เทอร์มินัลตัดที่ช่องว่างเป็นสอง argument
    โปรแกรมจึงได้ path ที่ขาดไปครึ่งหนึ่ง

    ถ้าในโฟลเดอร์มีไฟล์ที่ขึ้นต้นเหมือนกัน แสดงชื่อจริงให้ดูไปเลย
    จะเห็นทันทีว่าต่างกันตรงไหน

    🔴 ห้ามเดาว่าไฟล์ไหนคือไฟล์ที่ผู้ใช้ต้องการ
    ------------------------------------------------------------------
    เคสจริง 3 ธ.ค. 2569 — เกือบทับฐานข้อมูลที่ใช้งานอยู่

    ผู้ใช้พิมพ์ --inputs db/ysc.sqlite db/ysc (2).sqlite โดยไม่ครอบ
    เครื่องหมายคำพูด เชลล์ตัดเป็น db/ysc ซึ่งไม่มีอยู่ ข้อความเดิมจึงหยิบ
    ไฟล์แรกที่ชื่อคล้ายกันมาแนะนำว่า

        ren "...\\db\\ysc-ก่อนรวม-สำรอง.sqlite" ysc.sqlite

    ไฟล์นั้นคือไฟล์สำรองเก่าของผู้ใช้เอง ไม่ใช่ไฟล์ของเพื่อน ถ้าคำสั่ง
    สำเร็จ ฐานข้อมูลที่มีผล docking 394 CPU-hours จะถูกทับด้วยของเก่า
    โชคดีที่ Windows ปฏิเสธเพราะมีไฟล์ชื่อนั้นอยู่แล้ว

    โปรแกรมไม่มีทางรู้ว่าไฟล์ไหนคือของเพื่อน การเดาแล้วใส่มาในคำสั่งที่
    คัดลอกไปวางได้เลย ทำให้ผู้ใช้เชื่อว่าโปรแกรมรู้ ทั้งที่ไม่รู้
    จึงแสดงรายชื่อให้ดูเฉย ๆ และสอนวิธีครอบเครื่องหมายคำพูดเท่านั้น
    """
    lines = ["ไม่พบไฟล์ฐานข้อมูล: {}".format(p)]

    folder = p.parent if str(p.parent) else Path(".")
    near: list[str] = []
    try:
        if folder.is_dir():
            stem = p.name.lower()
            near = sorted(
                f.name for f in folder.iterdir()
                if f.is_file() and f.name.lower().startswith(stem) and f.name != p.name)
    except OSError:                                # pragma: no cover - ระบบไฟล์
        near = []

    if near:
        lines += [
            "",
            "ในโฟลเดอร์มีไฟล์ชื่อคล้ายกันอยู่:",
        ]
        lines += ["    {}".format(n) for n in near[:8]]
        lines += [
            "",
            "ชื่อที่มีช่องว่างต้องครอบด้วยเครื่องหมายคำพูดทั้งชื่อ เช่น",
            '    --inputs db/ysc.sqlite "db/ชื่อที่มี ช่องว่าง.sqlite"',
            "",
            "🔴 เลือกเองว่าไฟล์ไหนคือไฟล์ที่ต้องการ",
            "   โปรแกรมไม่รู้ว่าไฟล์ไหนมาจากเครื่องไหน จึงไม่เดาให้",
            "   และห้ามเปลี่ยนชื่อไฟล์อื่นทับ ysc.sqlite เพราะเป็นฐานข้อมูล",
            "   ที่ใช้งานอยู่ ถ้าทับแล้วผลที่คำนวณไว้จะหายทั้งหมด",
        ]
    else:
        lines += [
            "",
            "ตรวจว่าพิมพ์ path ถูกไหม — ดูไฟล์ที่มีอยู่จริงด้วย",
            "    dir {}".format(folder),
        ]
    return "\n".join(lines)


def read_queue(con: sqlite3.Connection) -> dict[int, str]:
    """คืน id -> cache_key ของทุกงานในคิว"""
    return {int(r["id"]): r["cache_key"]
            for r in con.execute("SELECT id, cache_key FROM jobs ORDER BY id")}


def read_scores(con: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    """คืน cache_key -> แถวคะแนน (รวมคอลัมน์ของ scores ทั้งหมด)"""
    rows = con.execute(
        """
        SELECT j.cache_key AS cache_key, r.run_uuid AS run_uuid,
               r.command AS run_command, r.config_hash AS config_hash, s.*
          FROM scores s
          JOIN jobs j ON j.id = s.job_id
          JOIN runs r ON r.id = s.run_id
        """
    ).fetchall()
    return {r["cache_key"]: r for r in rows}


def read_config_hashes(con: sqlite3.Connection) -> set[str]:
    """
    คืน config hash ของ run ที่ผลิตคะแนนในฐานข้อมูลนี้

    ดูเฉพาะ run ที่มีคะแนนจริง ไม่ใช่ทุก run เพราะ run ที่ไม่ได้ผลิตอะไรเลย
    (เช่นสั่ง enqueue แล้วยกเลิก) ไม่มีผลต่อความถูกต้องของข้อมูลที่กำลังรวม
    """
    return {r["config_hash"] for r in con.execute(
        "SELECT DISTINCT r.config_hash AS config_hash "
        "FROM scores s JOIN runs r ON r.id = s.run_id")}


def compare_configs(hashes: dict[str, set[str]]) -> list[str]:
    """
    ตรวจว่าทุกเครื่องคำนวณคะแนนด้วย config ชุดเดียวกันหรือไม่

    ทำไมต้องตรวจทั้งที่คิวงานตรงกันแล้ว
    ------------------------------------------------------------------
    cache_key ถูกคำนวณตอน enqueue ถ้ามีคนแก้ config.yaml *หลัง* คัดลอกคิวไปแล้ว
    คิวจะยังเหมือนเดิมทุกประการ แต่ vina จะถูกเรียกด้วยพารามิเตอร์คนละชุด
    ร่องรอยเดียวที่เหลืออยู่คือ config_hash ที่ตาราง runs บันทึกไว้ตอนรัน

    🔴 เงื่อนไขที่ถูกต้องคือ "ไม่ตรงกันระหว่างเครื่อง" ไม่ใช่ "มีหลายรุ่น"
    ------------------------------------------------------------------
    โครงงานที่รันข้ามหลายสัปดาห์ย่อมมี config หลายรุ่นเป็นเรื่องปกติ
    เช่น เพิ่ม receptor ตัวที่สองลง config.yaml ระหว่างทาง ทุกเครื่องที่
    `git pull` เหมือนกันก็จะมีคะแนนจาก config ทุกรุ่นเหมือนกันทั้งหมด

        config 353dbd9d ใช้โดย: ของเพื่อน, ของเรา
        config 8b1d16dc ใช้โดย: ของเพื่อน, ของเรา
        config e5f2275f ใช้โดย: ของเพื่อน, ของเรา

    แบบนี้ไม่มีเครื่องไหนใช้ config ที่อีกเครื่องไม่ได้ใช้ — ไม่มีอะไรขัดกัน
    เวอร์ชันแรกนับแค่จำนวน hash จึงเตือนและปฏิเสธการรวมผลทั้งที่ข้อมูลถูกต้อง
    ซึ่งแย่กว่าการไม่ตรวจเลย เพราะผู้ใช้จะเริ่มเพิกเฉยต่อคำเตือนทุกอัน

    จึงรายงานเฉพาะ hash ที่ "บางเครื่องมี บางเครื่องไม่มี" เท่านั้น
    """
    if len(hashes) < 2:
        return []

    all_hashes = sorted({h for hs in hashes.values() for h in hs})
    labels = set(hashes)

    problems: list[str] = []
    for h in all_hashes:
        has = {lbl for lbl, hs in hashes.items() if h in hs}
        if has == labels:
            continue                      # ทุกเครื่องใช้เหมือนกัน ไม่ใช่ปัญหา
        missing = sorted(Path(lbl).name for lbl in labels - has)
        problems.append(
            "config {} ใช้โดย: {}  แต่ไม่มีใน: {}".format(
                h[:16],
                ", ".join(sorted(Path(lbl).name for lbl in has)),
                ", ".join(missing)))
    return problems


def one_sided_configs(hashes: dict[str, set[str]]) -> list[str]:
    """
    คืน config hash ที่ "บางเครื่องมี บางเครื่องไม่มี" เรียงแล้ว

    แยกออกมาเป็นฟังก์ชันของตัวเองเพราะรายงานต้องบอกผู้ใช้ได้ว่า hash ตัวไหน
    ที่ต้องยืนยันด้วย --expect-config ไม่ใช่ให้ไปอ่านเอาจากข้อความ
    """
    if len(hashes) < 2:
        return []
    labels = set(hashes)
    return sorted(
        h for h in {h for hs in hashes.values() for h in hs}
        if {lbl for lbl, hs in hashes.items() if h in hs} != labels)


def compare_job_configs(
    job_configs: dict[str, dict[str, str]],
) -> list[str]:
    """
    ตรวจว่า "งานเดียวกัน" ถูกคำนวณด้วย config เดียวกันทุกเครื่องหรือไม่

    ทำไมต้องดูทีละงาน ไม่ใช่ดูชุด hash ทั้งไฟล์
    ------------------------------------------------------------------
    การดูชุด hash ทั้งไฟล์ตอบได้แค่ว่า "ไฟล์นี้มี hash ที่ไฟล์นั้นไม่มี"
    ซึ่งเกิดขึ้นตามปกติเมื่อแบ่งงานกันทำ เช่นชุด seed variance ที่ต้อง dock
    ด้วย random seed อื่นโดยเจตนา — มีแค่เครื่องที่รันมันเท่านั้นที่มี hash นั้น

    สิ่งที่ทำให้คะแนนเทียบกันไม่ได้จริงคือ งานที่ cache_key ตรงกัน (งานเดียวกัน)
    แต่สองเครื่องบันทึก config hash ไม่เหมือนกัน แปลว่า vina ถูกเรียกด้วย
    พารามิเตอร์คนละชุดกับงานชิ้นเดียวกัน ซึ่งเป็นกรณีที่กลไกนี้ตั้งใจจะจับ
    (มีคนแก้ config.yaml หลังคัดลอกคิวไปแล้ว)

    job_configs: ชื่อไฟล์ -> {cache_key -> config hash ของ run ที่ให้คะแนน}
    """
    if len(job_configs) < 2:
        return []

    per_key: dict[str, dict[str, str]] = {}
    for label, by_key in job_configs.items():
        for cache_key, config_hash in by_key.items():
            per_key.setdefault(cache_key, {})[label] = config_hash

    problems: list[str] = []
    for cache_key in sorted(per_key):
        seen = per_key[cache_key]
        if len(seen) < 2 or len(set(seen.values())) < 2:
            continue
        parts = ", ".join(
            "{}={}".format(Path(lbl).name, h[:16])
            for lbl, h in sorted(seen.items()))
        problems.append("งาน {} — {}".format(cache_key[:16], parts))

    return problems


def compare_queues(
    queues: dict[str, dict[int, str]],
) -> tuple[list[str], list[str]]:
    """
    ตรวจว่าคิวงานของทุกเครื่องเป็นคิวเดียวกันหรือไม่

    คืน (ปัญหาที่ต้องหยุด, คำเตือนที่รวมผลต่อได้)

    🔴 "จำนวนงานไม่เท่ากัน" ไม่ใช่เหตุให้ปฏิเสธการรวมผล
    ------------------------------------------------------------------
    เคสจริงที่ทำให้งาน 784 ชิ้นเกือบรวมเข้าด้วยกันไม่ได้: เครื่องหนึ่ง dock
    ชุด seed variance อยู่ อีกเครื่องเข้าคิวชุด DUD-E เพิ่ม 995 งานในช่วงเดียวกัน
    คิวของเครื่องแรกจึงเป็นสับเซ็ตของอีกเครื่องแบบที่ id ทุกตัวตรงกันหมด

    การรวมจับคู่ด้วย cache_key ซึ่งตรงกันทุกงาน การรวมจึงถูกต้องทุกประการ
    สิ่งที่จำนวนงานต่างกันบอกได้จริงคือ "ยังมีงานที่ไม่มีใครทำ" ซึ่งรายงาน
    นับไว้ในบรรทัด missing_jobs อยู่แล้ว จึงลดเหลือคำเตือน

    สิ่งที่ยังต้องหยุดคือ id เดียวกันแต่ชี้ไปคนละงาน เพราะแปลว่าสองเครื่อง
    สร้างคิวแยกกัน การแบ่งด้วย jobs.id % of จะข้ามงานไปโดยไม่มีสัญญาณเตือน
    """
    problems: list[str] = []
    notes: list[str] = []
    labels = list(queues)
    if len(labels) < 2:
        return problems, notes

    base_label = labels[0]
    base = queues[base_label]

    for label in labels[1:]:
        other = queues[label]

        shifted = [jid for jid in sorted(set(base) & set(other))
                   if base[jid] != other[jid]]
        if shifted:
            problems.append(
                "{} กับ {} มี id ที่ชี้ไปคนละงาน {:,} รายการ (เช่น id={})".format(
                    Path(base_label).name, Path(label).name, len(shifted), shifted[0]))
            continue              # id เหลื่อมแล้ว จำนวนไม่เท่ากันไม่ใช่ประเด็น

        if len(base) != len(other):
            notes.append(
                "{} มี {:,} งาน แต่ {} มี {:,} งาน (id ที่มีร่วมกันตรงกันหมด)".format(
                    Path(base_label).name, len(base), Path(label).name, len(other)))

    return problems, notes


# ===========================================================================
# การรวม
# ===========================================================================

def merge_databases(
    sources: Sequence[str | Path],
    out: str | Path | None = None,
    tolerance: float = 0.0,
    expect_configs: Sequence[str] = (),
) -> DbMergeReport:
    """
    รวมผลจากฐานข้อมูลหลายไฟล์ คืนรายงาน

    out = None หมายถึงตรวจอย่างเดียวไม่เขียนไฟล์
    tolerance = 0.0 หมายถึงคะแนนต้องตรงกันเป๊ะ ซึ่งเป็นสิ่งที่ควรเป็น
    เพราะ Vina ให้ผลแน่นอนเมื่อ seed และ cpu คงที่

    จะไม่เขียนไฟล์ผลลัพธ์เลยถ้าตรวจพบความไม่สอดคล้อง เพราะไฟล์ที่รวมมาผิด ๆ
    อันตรายกว่าไม่มีไฟล์ — มันดูใช้งานได้ตามปกติจนกว่าจะมีคนสังเกตเห็นเอง
    """
    source_paths = [Path(s).resolve() for s in sources]
    if not source_paths:
        raise ValueError("ต้องระบุฐานข้อมูลต้นทางอย่างน้อยหนึ่งไฟล์")

    report = DbMergeReport(sources=[str(p) for p in source_paths])

    if out is not None:
        out_path = Path(out).resolve()
        if out_path in source_paths:
            raise ValueError(
                "ไฟล์ปลายทางซ้ำกับไฟล์ต้นทาง: {} — เลือกชื่อใหม่".format(out_path))

    queues: dict[str, dict[int, str]] = {}
    scores: dict[str, dict[str, sqlite3.Row]] = {}
    config_hashes: dict[str, set[str]] = {}
    for path in source_paths:
        label = str(path)
        con = open_readonly(path)
        try:
            queues[label] = read_queue(con)
            scores[label] = read_scores(con)
            config_hashes[label] = read_config_hashes(con)
        finally:
            con.close()
        report.scored_per_source[label] = len(scores[label])

    report.queue_mismatch, report.queue_notes = compare_queues(queues)

    # hash ที่อยู่ฝ่ายเดียว: รายงานเป็นตัวบล็อก เว้นแต่ผู้ใช้ยืนยันมาเป็นรายตัว
    one_sided = one_sided_configs(config_hashes)
    report.config_hash_only_on_one_machine = one_sided
    acknowledged = sorted(set(expect_configs) & set(one_sided))
    report.config_acknowledged = acknowledged
    report.config_mismatch = [
        m for m in compare_configs(config_hashes)
        if not any(h[:16] in m for h in acknowledged)
    ]
    report.job_config_mismatch = compare_job_configs({
        label: {k: (row["config_hash"] or "") for k, row in by_key.items()}
        for label, by_key in scores.items()
    })

    base_label = str(source_paths[0])
    report.total_jobs = len(queues[base_label])

    # 🔴 คะแนนที่ไฟล์ฐานไม่มีคิวรองรับจะถูก _write_merged ข้ามไปเงียบ ๆ
    #    ต้องนับไว้ ไม่ใช่ปล่อยให้ผู้ใช้ได้ไฟล์ที่ดูครบแต่คะแนนหาย
    base_queue_keys = set(queues[base_label].values())
    unholdable: set[str] = set()
    for label, by_key in scores.items():
        if label == base_label:
            continue
        unholdable |= set(by_key) - base_queue_keys
    report.dropped_scores = len(unholdable - set(scores[base_label]))

    # -- หาคะแนนของแต่ละงาน และตรวจว่าเครื่องที่ทำงานเดียวกันได้ค่าตรงกันไหม --
    per_key: dict[str, dict[str, float]] = {}
    per_key_run: dict[str, dict[str, str]] = {}
    per_key_cmd: dict[str, dict[str, str]] = {}
    for label, by_key in scores.items():
        for cache_key, row in by_key.items():
            per_key.setdefault(cache_key, {})[label] = float(row["affinity"])
            per_key_run.setdefault(cache_key, {})[label] = row["run_uuid"]
            per_key_cmd.setdefault(cache_key, {})[label] = (
                row["run_command"] or "")

    for cache_key, values in per_key.items():
        if len(values) < 2:
            continue
        spread = max(values.values()) - min(values.values())
        if spread > tolerance:
            report.conflicts.append(ScoreConflict(cache_key, dict(values), spread))
        # 🔴 แยก "ข้อมูลร่วมที่คัดลอกมาก่อนเริ่ม" ออกจาก "การคำนวณซ้ำจริง"
        #
        # วิธีใช้งานสองเครื่องคือคัดลอกฐานข้อมูลที่มีคะแนนเดิมอยู่แล้วไปอีกเครื่อง
        # คะแนนชุดเดิมจึงอยู่ในทั้งสองไฟล์โดยธรรมชาติ ไม่มีใคร dock ซ้ำเลย
        #
        # ถ้านับรวมเป็น "งานที่ทำซ้ำ เสียเวลาเครื่องฟรี" ผู้ใช้จะเข้าใจว่า
        # เสียเวลาไปหลายร้อยชั่วโมงเปล่า ๆ แล้วเขียนตัวเลขผิดลงรายงาน
        #
        # run_uuid แยกสองกรณีนี้ได้ตรง ๆ: คะแนนจาก run เดียวกันคือข้อมูลร่วม
        # ที่คัดลอกมา ส่วนคะแนนจากคนละ run คือการคำนวณสองครั้งจริง
        runs_here = set(per_key_run.get(cache_key, {}).values())

        # 🔴 run_uuid อย่างเดียวยังไม่พอ
        #
        # ถ้าสองเครื่องต่างคนต่าง import ผล results.csv ไฟล์เดียวกันเข้ามา
        # run_uuid จะคนละตัว (เพราะเป็นคนละการนำเข้า) แต่ **ไม่มีใคร dock ซ้ำเลย**
        # คะแนนชุดนั้นมาจากการคำนวณครั้งเดียวที่ถูกคัดลอกเข้าสองฐานข้อมูล
        #
        # ถ้านับเป็น "เสียเวลาเครื่องฟรี" ผู้ใช้จะเขียนลงรายงานว่าเสียเวลา
        # ไปหลายพันงานทั้งที่ไม่ได้เสีย ซึ่งเป็นความผิดพลาดแบบเดียวกับที่
        # การแยก shared_baseline ตั้งใจจะกันไว้ตั้งแต่แรก
        #
        # runs.command บอกได้ตรง ๆ ว่า run นั้นเป็นการนำเข้าหรือการ dock
        cmds = per_key_cmd.get(cache_key, {})
        from_import = any(c.startswith("import-legacy") for c in cmds.values())

        if len(runs_here) <= 1 or from_import:
            report.shared_baseline += 1
            continue
        key = " + ".join(sorted(Path(lbl).name for lbl in values))
        report.overlap[key] = report.overlap.get(key, 0) + 1

    report.conflicts.sort(key=lambda c: -c.spread)

    base_keys = set(queues[base_label].values())
    report.scored_jobs = len(base_keys & set(per_key))
    report.missing_jobs = len(base_keys - set(per_key))

    if out is None or not report.is_consistent:
        return report

    _write_merged(source_paths, scores, Path(out))
    report.written_to = str(Path(out).resolve())
    return report


def _write_merged(
    source_paths: Sequence[Path],
    scores: dict[str, dict[str, sqlite3.Row]],
    out: Path,
) -> None:
    """
    สร้างไฟล์ผลลัพธ์: คัดลอกเครื่องแรกเป็นฐาน แล้วเติมคะแนนจากเครื่องที่เหลือ

    คัดลอกทั้งไฟล์แทนการสร้าง schema ใหม่ เพราะทำให้ได้ทั้งโมเลกุล โครงสร้าง
    receptor และคิวงานมาครบถ้วนโดยไม่ต้องไล่คัดลอกทีละตาราง
    ซึ่งเป็นจุดที่พลาดได้ง่ายเมื่อ schema เปลี่ยนในอนาคต
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source_paths[0], out)

    con = sqlite3.connect(str(out))
    con.row_factory = sqlite3.Row
    try:
        job_id_by_key = {r["cache_key"]: int(r["id"])
                         for r in con.execute("SELECT id, cache_key FROM jobs")}
        already = {r["cache_key"] for r in con.execute(
            "SELECT j.cache_key AS cache_key FROM scores s JOIN jobs j ON j.id = s.job_id")}

        con.execute("BEGIN IMMEDIATE")
        for path in source_paths[1:]:
            label = str(path)
            src = open_readonly(path)
            try:
                run_map: dict[int, int] = {}
                for cache_key, row in scores[label].items():
                    if cache_key in already:
                        continue
                    job_id = job_id_by_key.get(cache_key)
                    if job_id is None:
                        # งานที่เครื่องฐานไม่มีในคิว — ข้ามไว้ ไม่เดาแทนผู้ใช้
                        continue
                    run_id = _import_run(con, src, int(row["run_id"]), run_map)
                    con.execute(
                        """
                        INSERT INTO scores (job_id, run_id, affinity, all_modes_json,
                                            wall_seconds, cpu_seconds, vina_version,
                                            out_pdbqt_path, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (job_id, run_id, row["affinity"], row["all_modes_json"],
                         row["wall_seconds"], row["cpu_seconds"], row["vina_version"],
                         row["out_pdbqt_path"], row["created_at"]),
                    )
                    con.execute("UPDATE jobs SET status = 'done' WHERE id = ?", (job_id,))
                    already.add(cache_key)
            finally:
                src.close()
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def _import_run(
    out_con: sqlite3.Connection,
    src_con: sqlite3.Connection,
    src_run_id: int,
    run_map: dict[int, int],
) -> int:
    """
    คัดลอกแถว runs ของเครื่องต้นทางเข้ามา คืน id ใหม่ในไฟล์ผลลัพธ์

    ต้องเก็บ run เดิมไว้ ไม่ใช่สร้าง run ใหม่กลาง ๆ เพราะแถวนี้บันทึกว่า
    คะแนนนี้คำนวณบนเครื่องไหน ด้วย config hash อะไร และแพ็กเกจเวอร์ชันใด
    ถ้าทิ้งข้อมูลนี้ไป จะตอบไม่ได้ว่าคะแนนแถวไหนมาจากเครื่องอะไร
    """
    if src_run_id in run_map:
        return run_map[src_run_id]

    row = src_con.execute("SELECT * FROM runs WHERE id = ?", (src_run_id,)).fetchone()
    if row is None:
        raise ValueError("ไม่พบ run id={} ในฐานข้อมูลต้นทาง".format(src_run_id))

    existing = out_con.execute(
        "SELECT id FROM runs WHERE run_uuid = ?", (row["run_uuid"],)).fetchone()
    if existing is not None:
        run_map[src_run_id] = int(existing["id"])
        return run_map[src_run_id]

    cur = out_con.execute(
        """
        INSERT INTO runs (run_uuid, worker_id, command, started_at, finished_at,
                          git_commit, package_versions_json, config_hash,
                          config_json, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (row["run_uuid"], row["worker_id"], row["command"], row["started_at"],
         row["finished_at"], row["git_commit"], row["package_versions_json"],
         row["config_hash"], row["config_json"], row["notes"]),
    )
    run_map[src_run_id] = int(cur.lastrowid)
    return run_map[src_run_id]


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="รวมผล docking จากฐานข้อมูลของหลายเครื่อง และตรวจว่าค่าขัดกันหรือไม่")
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="ไฟล์ .sqlite ของแต่ละเครื่อง เช่น db/machine_a.sqlite db/machine_b.sqlite")
    ap.add_argument("--out", help="ไฟล์ปลายทาง (ไม่ระบุ = ตรวจอย่างเดียว ไม่เขียน)")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="ยอมให้คะแนนต่างกันได้เท่าไร (ค่าเริ่มต้น 0 = ต้องตรงเป๊ะ)")
    ap.add_argument("--expect-config", action="append", default=[],
                    metavar="HASH", dest="expect_config",
                    help="ยืนยันว่า config hash นี้ต่างกันโดยเจตนา "
                         "(เช่นชุด seed variance) ระบุซ้ำได้หลายตัว")
    args = ap.parse_args(argv)

    report = merge_databases(args.inputs, out=args.out, tolerance=args.tolerance,
                             expect_configs=args.expect_config)

    print("=" * 66)
    print(report.summary())
    print("=" * 66)

    if args.out:
        if report.written_to:
            print("\nเขียนไฟล์ที่รวมแล้ว -> {}".format(report.written_to))
        else:
            print("\n🔴 ไม่เขียนไฟล์ เพราะพบความไม่สอดคล้อง — ต้องหาสาเหตุก่อน")

    return 0 if report.is_consistent else 1


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
