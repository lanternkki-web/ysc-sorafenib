# -*- coding: utf-8 -*-
"""
benchmark.py — วัดว่าควรรัน vina กี่ process พร้อมกันบนเครื่องนี้

ทำไมต้องวัด ไม่ใช่เดาจากจำนวนคอร์
---------------------------------------------------------------------------
เครื่อง A มี 4 คอร์ / 8 เธรด ส่วนเครื่อง B มี 14 คอร์ / 18 เธรด
จำนวน process ที่เร็วที่สุดไม่ใช่ "เท่ากับจำนวนเธรด" เสมอไป เพราะ

  - hyperthreading ให้เธรดเสมือนที่แรงไม่เท่าคอร์จริง
  - Core Ultra มีคอร์สองแบบ (performance กับ efficiency) ที่เร็วไม่เท่ากัน
  - RAM และ cache ถูกแย่งกันใช้เมื่อ process เยอะขึ้น
  - ระบบปฏิบัติการเองก็ต้องการ CPU บ้าง

วัดจริงบนเครื่องจริงจึงเป็นคำตอบเดียวที่เชื่อถือได้ และเป็นตัวเลขที่ใส่รายงานได้

⚠️ ข้อขัดแย้งที่ต้องรู้: จำนวนเธรดภายใน vina กับการทำซ้ำได้
---------------------------------------------------------------------------
สเปกขอให้ลองทุกคู่ (จำนวน process x จำนวนเธรดภายใน vina) ที่คูณกันเท่ากับ
จำนวนเธรดของเครื่อง โมดูลนี้ทำตามนั้น แต่ต้องบันทึกข้อเท็จจริงไว้ให้ชัด:

**เฉพาะแถวที่เธรดภายใน vina = 1 เท่านั้นที่ใช้กับงานจริงได้**

เพราะเมื่อ --cpu > 1 เธรดภายใน vina จะแย่งกันทำงาน ลำดับการสุ่มจึงเปลี่ยนไป
ในแต่ละครั้ง ผลลัพธ์ไม่เท่ากันแม้ใส่ seed เดียวกัน ซึ่งทำให้
  - ทำซ้ำไม่ได้ ผิดหลักการข้อแรกของโครงงาน
  - การทดสอบ cross-machine ไม่มีวันได้ผลต่าง 0.0000
  - cache ใช้ไม่ได้ เพราะเงื่อนไขเดิมให้ผลไม่เหมือนเดิม

แถวที่ --cpu > 1 จึงรายงานไว้เพื่อความครบถ้วนและเพื่อแสดงให้เห็นว่า
เราตรวจสอบทางเลือกนั้นแล้ว ไม่ใช่เพื่อนำไปใช้จริง
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import psutil

from .db import Database, load_config


@dataclass
class BenchmarkRow:
    """ผลการวัดของคู่ (process, thread) หนึ่งคู่"""
    n_processes: int
    n_threads_per_job: int
    n_jobs: int
    wall_seconds: float
    cpu_seconds: float

    @property
    def jobs_per_hour(self) -> float:
        return (3600.0 * self.n_jobs / self.wall_seconds) if self.wall_seconds else 0.0

    @property
    def seconds_per_job(self) -> float:
        return self.wall_seconds / self.n_jobs if self.n_jobs else 0.0

    @property
    def reproducible(self) -> bool:
        """ใช้กับงานจริงได้ก็ต่อเมื่อเธรดภายใน vina เป็น 1"""
        return self.n_threads_per_job == 1

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(jobs_per_hour=round(self.jobs_per_hour, 1),
                 seconds_per_job=round(self.seconds_per_job, 2),
                 reproducible=self.reproducible)
        return d


def cpu_topology() -> dict[str, int]:
    """จำนวนคอร์จริงและเธรดทั้งหมดของเครื่องนี้"""
    physical = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or physical
    return {"physical_cores": int(physical), "logical_threads": int(logical)}


def candidate_grid(logical_threads: int) -> list[tuple[int, int]]:
    """
    คู่ (จำนวน process, เธรดต่องาน) ที่คูณกันแล้วไม่เกินจำนวนเธรดของเครื่อง

    เรียงให้คู่ที่ใช้งานจริงได้ (เธรด = 1) มาก่อน เพราะเป็นคู่ที่เราสนใจจริง
    """
    pairs: list[tuple[int, int]] = []
    for threads in range(1, logical_threads + 1):
        if logical_threads % threads != 0:
            continue
        procs = logical_threads // threads
        pairs.append((procs, threads))
    pairs.sort(key=lambda p: (p[1] != 1, -p[0]))
    return pairs


def process_counts_to_try(
    logical_threads: int,
    physical_cores: int | None = None,
) -> list[int]:
    """
    จำนวน process ที่ควรลองจริง (ทุกค่าใช้เธรดภายใน vina = 1)

    ทำไมไม่ใช้ candidate_grid
    ------------------------------------------------------------------
    candidate_grid ทำตามสเปกที่ขอให้ลองทุกคู่ (process x เธรด) ที่คูณกัน
    เท่ากับจำนวนเธรดของเครื่อง แต่เมื่อ dock บังคับ --cpu 1 เสมอ
    คู่ที่ใช้ได้จริงจึงเหลือ **คู่เดียว** คือ (จำนวนเธรด, 1)

    วัดค่าเดียวแล้วตอบคำถาม "ควรใช้กี่ process" ไม่ได้ เพราะไม่ได้เลือกอะไร
    (เจอจริงตอนรันบนเครื่อง 18 เธรด: "วัดจริง 1 คู่")

    ค่าที่เลือกมาลอง
    ------------------------------------------------------------------
      ครึ่งหนึ่งของคอร์จริง  — เผื่อกรณีที่งานติดขัดที่หน่วยความจำ ไม่ใช่ CPU
      จำนวนคอร์จริง         — มักเป็นคำตอบ เพราะ vina ใช้ CPU เต็มที่
      จำนวนเธรดทั้งหมด      — hyperthreading ช่วยหรือไม่ ขึ้นกับงาน

    สามค่านี้ครอบคำตอบที่เป็นไปได้เกือบทั้งหมดโดยใช้เวลาวัดไม่นานเกินไป
    """
    logical = max(1, int(logical_threads))
    physical = max(1, int(physical_cores if physical_cores else max(1, logical // 2)))
    physical = min(physical, logical)

    counts = {max(1, physical // 2), physical, logical}
    ladder = sorted(c for c in counts if 1 <= c <= logical)

    # ต้องมีอย่างน้อยสองค่าเสมอ ไม่งั้นไม่ได้เลือกอะไรเลย
    if len(ladder) < 2:
        extra = 2 if logical >= 2 else 1
        ladder = sorted({1, extra, logical})
        ladder = [c for c in ladder if 1 <= c <= logical]
    return ladder


def split_grid(
    pairs: Sequence[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    แยกคู่ที่ "วัดได้จริง" ออกจากคู่ที่ "วัดไม่ได้" คืน (วัดได้, ข้าม)

    ทำไมมีคู่ที่วัดไม่ได้
    ------------------------------------------------------------------
    สเปกขอให้ลองทุกคู่ (จำนวน process x เธรดภายใน vina) ที่คูณกันเท่ากับ
    จำนวนเธรดของเครื่อง แต่ dock.py บังคับว่า --cpu ต้องเป็น 1 เสมอ
    เพื่อให้ผลทำซ้ำได้ คู่ที่เธรด > 1 จึง **รันไม่ได้เลย** ไม่ใช่แค่ไม่ควรใช้

    เดิมโมดูลนี้พยายามวัดคู่พวกนั้นด้วย แล้วพังทั้งคำสั่งกลางทาง
    ผู้ใช้เสียเวลาไปกับคู่แรก (ห้านาที) แล้วไม่ได้ผลอะไรกลับมาเลย

    ยังคืนรายการที่ข้ามออกมาด้วย เพื่อให้รายงานบอกได้ว่าพิจารณาครบทุกคู่แล้ว
    และข้ามด้วยเหตุผลอะไร ไม่ใช่เงียบ ๆ หายไป
    """
    measurable = [(p, t) for p, t in pairs if t == 1]
    skipped = [(p, t) for p, t in pairs if t != 1]
    return measurable, skipped


def _run_batch(
    job_fn: Callable[[int], float],
    job_ids: Sequence[int],
    n_processes: int,
) -> tuple[float, float]:
    """
    รันงานหลายชิ้นพร้อมกัน คืน (wall_seconds, cpu_seconds รวม)

    ใช้ process จริงไม่ใช่เธรด เพราะ vina เป็นโปรแกรมภายนอก
    และเพราะต้องการวัดการแย่ง CPU จริงของระบบปฏิบัติการ
    """
    t0 = time.perf_counter()
    cpu_total = 0.0
    if n_processes <= 1:
        for jid in job_ids:
            cpu_total += job_fn(jid)
    else:
        with ProcessPoolExecutor(max_workers=n_processes) as pool:
            for cpu in pool.map(job_fn, job_ids):
                cpu_total += cpu
    return time.perf_counter() - t0, cpu_total


def run_benchmark(
    job_fn: Callable[[int], float],
    job_ids: Sequence[int],
    grid: Sequence[tuple[int, int]] | None = None,
    logical_threads: int | None = None,
) -> list[BenchmarkRow]:
    """
    วัดทุกคู่ในตาราง คืนผลเรียงจากเร็วที่สุด

    job_fn(job_id) -> cpu_seconds  เป็นฟังก์ชันที่ทำงานหนึ่งชิ้นแล้วคืนเวลา CPU
    แยกออกมาเป็นพารามิเตอร์เพื่อให้เทสต์ฉีดงานปลอมเข้ามาได้
    """
    if logical_threads is None:
        logical_threads = cpu_topology()["logical_threads"]
    if grid is None:
        grid = candidate_grid(logical_threads)

    rows: list[BenchmarkRow] = []
    for n_proc, n_thread in grid:
        wall, cpu = _run_batch(job_fn, job_ids, n_proc)
        rows.append(BenchmarkRow(
            n_processes=n_proc, n_threads_per_job=n_thread,
            n_jobs=len(job_ids), wall_seconds=wall, cpu_seconds=cpu))
    rows.sort(key=lambda r: -r.jobs_per_hour)
    return rows


def best_usable(rows: Sequence[BenchmarkRow]) -> BenchmarkRow | None:
    """คู่ที่เร็วที่สุด **ในบรรดาที่ใช้กับงานจริงได้** (เธรดภายใน vina = 1)"""
    usable = [r for r in rows if r.reproducible]
    return max(usable, key=lambda r: r.jobs_per_hour) if usable else None


# ถ้างานแต่ละชิ้นสั้นกว่านี้ ต้นทุนการเปิด process จะมีน้ำหนักมากจนผลเพี้ยน
# Windows สร้าง process ด้วย spawn ซึ่งต้องเปิด Python ใหม่ทั้งตัว ~0.3 วินาที
# ส่วน Linux ใช้ fork ซึ่งเกือบฟรี ผลจึงต่างกันมากระหว่างสองระบบ
MIN_SECONDS_PER_JOB_FOR_RELIABLE_RESULT = 2.0


def format_table(rows: Sequence[BenchmarkRow], topology: Mapping[str, int]) -> str:
    """ตารางผลที่อ่านง่ายและก๊อปลงรายงานได้"""
    lines = [
        "เครื่องนี้: {} คอร์จริง / {} เธรด".format(
            topology["physical_cores"], topology["logical_threads"]),
        "",
        "{:<10}{:<12}{:>12}{:>14}{:>10}  {}".format(
            "process", "เธรด/งาน", "วินาที/งาน", "งาน/ชั่วโมง", "CPU รวม", "ใช้จริงได้ไหม"),
        "-" * 76,
    ]
    for r in rows:
        lines.append("{:<10}{:<12}{:>12.2f}{:>14.1f}{:>10.0f}  {}".format(
            r.n_processes, r.n_threads_per_job, r.seconds_per_job,
            r.jobs_per_hour, r.cpu_seconds,
            "ใช่" if r.reproducible else "ไม่ (--cpu>1 ทำซ้ำไม่ได้)"))

    shortest = min((r.seconds_per_job for r in rows if r.n_jobs), default=0.0)
    if 0 < shortest < MIN_SECONDS_PER_JOB_FOR_RELIABLE_RESULT:
        lines += [
            "",
            "⚠️  งานแต่ละชิ้นใช้เวลาแค่ {:.2f} วินาที ซึ่งสั้นเกินกว่าจะวัดได้แม่น".format(
                shortest),
            "    การเปิด process ใหม่บน Windows ใช้เวลาราว 0.3 วินาทีต่อตัว (วิธี spawn)",
            "    ถ้างานสั้นกว่านี้มาก ต้นทุนการเปิดจะกลบประโยชน์ของการขนานจนหมด",
            "    ทำให้ผลบอกว่า 'ขนานแล้วช้ากว่า' ซึ่งไม่จริงกับงาน docking จริง",
            "    งาน docking จริงใช้ 30-60 วินาที ควร benchmark ด้วยลิแกนด์จริง",
        ]

    best = best_usable(rows)
    if best is not None:
        lines += [
            "",
            "🎯 ตั้งค่าที่แนะนำ: รัน {} process พร้อมกัน (--cpu 1 ต่องาน)".format(
                best.n_processes),
            "   ได้ {:.0f} งาน/ชั่วโมง  หรือ {:.1f} วินาทีต่องาน".format(
                best.jobs_per_hour, best.seconds_per_job),
        ]
        faster = [r for r in rows if not r.reproducible
                  and r.jobs_per_hour > best.jobs_per_hour]
        if faster:
            top = max(faster, key=lambda r: r.jobs_per_hour)
            lines += [
                "",
                "หมายเหตุ: คู่ {} process x {} เธรด เร็วกว่า {:.0f}% "
                "แต่ใช้ไม่ได้".format(
                    top.n_processes, top.n_threads_per_job,
                    100 * (top.jobs_per_hour / best.jobs_per_hour - 1)),
                "เพราะ --cpu > 1 ทำให้ผลไม่เท่ากันทุกครั้งแม้ seed เดียวกัน",
                "ซึ่งขัดกับข้อกำหนดเรื่องการทำซ้ำได้ของโครงงาน",
            ]
    return "\n".join(lines)


# ===========================================================================
# การวัดด้วยงาน docking จริง
# ===========================================================================

class RealDockingJob:
    """
    งาน docking จริงหนึ่งชิ้น ใช้เป็น callable ส่งให้ ProcessPoolExecutor

    🔴 ทำไมต้องเป็นคลาสระดับโมดูล ไม่ใช่ฟังก์ชันซ้อนใน (closure)
    ------------------------------------------------------------------
    ProcessPoolExecutor ต้องส่งฟังก์ชันข้ามไปยัง process ลูกด้วยการ pickle
    ซึ่ง **pickle ฟังก์ชันที่นิยามซ้อนอยู่ข้างในฟังก์ชันอื่นไม่ได้**

    บน Linux ปัญหานี้ไม่โผล่ เพราะใช้วิธี fork ที่ลูกได้หน่วยความจำของแม่มาเลย
    แต่ **Windows ใช้วิธี spawn** ซึ่งสร้าง process ใหม่หมดแล้วส่งข้อมูลด้วย pickle
    โค้ดที่เขียนเป็น closure จึงทำงานได้บน Linux แต่พังบน Windows

    โครงงานนี้รันบน Windows จึงต้องใช้คลาสระดับโมดูลแบบนี้เท่านั้น
    instance ของมันมีแต่สตริงกับตัวเลข จึง pickle ได้ปกติ
    """

    def __init__(self, config_path: str, n_threads: int) -> None:
        self.config_path = str(config_path)
        self.n_threads = int(n_threads)

    def __call__(self, structure_id: int) -> float:
        from .db import Database, load_config
        from .dock import dock_structure

        config = dict(load_config(self.config_path))
        config["docking"] = dict(config["docking"])
        config["docking"]["cpu_per_job"] = self.n_threads

        db = Database(config["paths"]["database"], config=config)
        srow = db.conn.execute(
            "SELECT smiles FROM structures WHERE id = ?", (structure_id,)).fetchone()
        rname = next(iter(config["receptors"]))
        receptor = config["receptors"][rname]

        tmp = Path(config["ligand_prep"]["pose_dir"]) / "bench"
        tmp.mkdir(parents=True, exist_ok=True)
        result = dock_structure(
            smiles=srow["smiles"], receptor=receptor, config=config,
            ligand_pdbqt=tmp / "lig_{}.pdbqt".format(structure_id),
            out_pdbqt=tmp / "out_{}_{}.pdbqt".format(structure_id, self.n_threads),
        )
        return result.cpu_seconds


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="วัดว่าควรรัน vina กี่ process พร้อมกันบนเครื่องนี้")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--n-jobs", type=int, default=8,
                    help="จำนวนงานต่อหนึ่งคู่ที่ทดสอบ (มากขึ้น = แม่นขึ้น แต่ช้าขึ้น)")
    ap.add_argument("--out", default="data/processed/benchmark.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    topo = cpu_topology()

    db = Database(config["paths"]["database"], config=config)
    rows = db.conn.execute(
        "SELECT id FROM structures ORDER BY id LIMIT ?", (args.n_jobs,)).fetchall()
    if not rows:
        print("ไม่มี structure ในฐานข้อมูล — รัน src.generate ก่อน")
        return 1
    structure_ids = [int(r["id"]) for r in rows]

    print("=" * 76)
    print("วัดประสิทธิภาพการรัน docking บนเครื่องนี้")
    print("=" * 76)
    print("เครื่องนี้: {} คอร์จริง / {} เธรด".format(
        topo["physical_cores"], topo["logical_threads"]))
    grid = candidate_grid(topo["logical_threads"])
    _measurable, skipped = split_grid(grid)
    ladder = process_counts_to_try(topo["logical_threads"], topo["physical_cores"])
    measurable = [(n, 1) for n in ladder]

    print("จะวัด {} แบบ x {} งาน: {}".format(
        len(ladder), len(structure_ids),
        ", ".join("{} process".format(n) for n in ladder)))
    if skipped:
        print("ข้าม {} คู่ที่เธรดภายใน vina > 1 ({}) เพราะ dock บังคับ --cpu 1".format(
            len(skipped),
            ", ".join("{}x{}".format(p, t) for p, t in skipped)))
        print("  ถ้า vina ใช้หลายเธรด ลำดับการสุ่มจะเปลี่ยน ผลจึงทำซ้ำไม่ได้")
    print()

    results: list[BenchmarkRow] = []
    for n_proc, n_thread in measurable:
        print("  กำลังวัด {} process x {} เธรด ...".format(n_proc, n_thread), end="")
        sys.stdout.flush()
        job_fn = RealDockingJob(args.config, n_thread)
        wall, cpu = _run_batch(job_fn, structure_ids, n_proc)
        row = BenchmarkRow(n_processes=n_proc, n_threads_per_job=n_thread,
                           n_jobs=len(structure_ids), wall_seconds=wall,
                           cpu_seconds=cpu)
        results.append(row)
        print(" {:.1f} วินาที ({:.0f} งาน/ชม.)".format(wall, row.jobs_per_hour))

    results.sort(key=lambda r: -r.jobs_per_hour)
    print()
    print(format_table(results, topo))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "topology": topo,
        "n_jobs_per_combo": len(structure_ids),
        "rows": [r.as_dict() for r in results],
        "recommended": best_usable(results).as_dict() if best_usable(results) else None,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nบันทึกผล -> {}".format(out))
    print("ทำแยกกันทั้งสองเครื่อง เพราะสเปกต่างกันมาก")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
