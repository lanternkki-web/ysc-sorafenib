# -*- coding: utf-8 -*-
"""
worker.py — ตัวรันงาน docking: จองงาน -> เช็ค cache -> รัน vina -> บันทึกผล

ออกแบบให้รันทิ้งไว้ข้ามคืนได้
---------------------------------------------------------------------------
งาน docking ทั้งโครงงานใช้เวลาราว 9 ชั่วโมง ระหว่างนั้นเครื่องอาจดับ
อาจต้องปิดไปโรงเรียน หรือโดน Ctrl-C โดยบังเอิญ worker จึงต้อง

  - จองงานทีละชิ้นแบบ atomic (ไม่มีทางทำงานซ้ำกับ worker ตัวอื่น)
  - ส่ง heartbeat ระหว่างรัน vina เพื่อบอกว่ายังมีชีวิตอยู่
  - ถ้าตายกลางคัน งานที่ค้างจะถูกคืนเข้าคิวอัตโนมัติเมื่อ heartbeat ขาด
  - เช็ค cache ก่อนเสมอ ถ้าเคยคำนวณเงื่อนไขเดียวกันแล้วไม่ต้องรันซ้ำ

การแบ่งงานสองเครื่อง
---------------------------------------------------------------------------
    เครื่อง A:  python -m src.worker run --shard 0 --of 2
    เครื่อง B:  python -m src.worker run --shard 1 --of 2

แต่ละเครื่องมีไฟล์ฐานข้อมูลของตัวเอง ไม่ต้องคุยกันผ่านเครือข่าย
แล้วค่อยรวมผลทีหลังด้วย cache_key ซึ่งเป็นรหัสที่ไม่ชนกันข้ามเครื่อง
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .db import Database, load_config
from .dock import DockingResult, LigandPrepError, VinaError, dock_structure, MachineSuspended


@dataclass
class WorkerStats:
    """สรุปผลการทำงานของ worker หนึ่งรอบ"""
    n_done: int = 0
    n_from_cache: int = 0
    n_failed: int = 0
    #: งานที่ถูกคืนเข้าคิวเพราะเครื่องหลับ ไม่นับเป็นความล้มเหลว
    n_suspended: int = 0
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return self.n_done + self.n_from_cache + self.n_failed

    def summary(self) -> str:
        lines = [
            "งานที่ทำเสร็จ      : {:,}".format(self.n_done),
            "ได้จาก cache       : {:,}".format(self.n_from_cache),
            "ล้มเหลว            : {:,}".format(self.n_failed),
        ] + ([
            "เครื่องหลับ คืนคิว  : {:,}  (ไม่นับเป็นความล้มเหลว)".format(
                self.n_suspended),
        ] if self.n_suspended else []) + [
            "เวลาที่ใช้จริง      : {:.1f} วินาที".format(self.wall_seconds),
            "CPU time รวม       : {:.1f} วินาที ({:.2f} ชม.)".format(
                self.cpu_seconds, self.cpu_seconds / 3600),
        ]
        if self.n_done:
            lines.append("เฉลี่ยต่องาน        : {:.1f} วินาที CPU".format(
                self.cpu_seconds / self.n_done))
        if self.n_from_cache:
            saved = (self.cpu_seconds / self.n_done) * self.n_from_cache if self.n_done else 0
            lines.append("ประหยัดจาก cache   : ~{:.0f} วินาที CPU".format(saved))
        return "\n".join(lines)


# ===========================================================================
# การสร้างคิวงาน
# ===========================================================================

DEFAULT_RANKING = "data/processed/ranking.csv"


def passing_molecule_ids(path=DEFAULT_RANKING) -> set[int]:
    """
    molecule_id ของโมเลกุลที่ผ่านเกณฑ์เทียบซอราเฟนิบทั้งสองข้อ

    ใช้สำหรับเป้าหมายที่เป็น **ตัวชี้วัดเสริม** อย่าง B-RAF ซึ่งข้อเสนอ
    6.3 ข้อ 6 และ 8 กำหนดให้รายงาน แต่ไม่ได้อยู่ในเกณฑ์คัดเลือก
    จึงไม่จำเป็นต้องรู้ค่าของโมเลกุลที่ไม่ผ่านเกณฑ์อยู่แล้ว

        ทั้งไลบรารี            3,970 งาน  ~130 CPU-hours
        เฉพาะตัวที่ผ่านเกณฑ์     825 งาน   ~27 CPU-hours

    🔴 ถ้าไม่มีใครผ่านเกณฑ์ ต้องล้ม ไม่ใช่เข้าคิวศูนย์งานเงียบ ๆ
    ------------------------------------------------------------------
    ข้อความ "สร้างงานใหม่ 0 งาน" แยกไม่ออกจาก "งานมีอยู่แล้วครบ"
    ผู้ใช้จะรัน dock ต่อแล้วรอเก้อ โดยไม่รู้ว่าไม่มีอะไรให้รันเลย
    """
    import csv

    from .errors import SetupError

    path = Path(path)
    if not path.exists():
        raise SetupError(
            "ไม่พบตารางอันดับ: {}\n"
            "  ต้องรันก่อน: python -m src.cli rank".format(path))

    ids: set[int] = set()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("passes", "0")).strip() in {"1", "True", "true"}:
                ids.add(int(row["molecule_id"]))

    if not ids:
        raise SetupError(
            "ไม่มีโมเลกุลที่ผ่านเกณฑ์เลยใน {}\n"
            "  จึงไม่มีอะไรให้เข้าคิว ตรวจผลของ: python -m src.cli rank"
            .format(path))
    return ids


def enqueue_all(
    db: Database,
    config: Mapping[str, Any],
    receptor_names: Sequence[str] | None = None,
    structure_set: int | None = 1,
    al_round: int = 0,
    selected_by: str = "full_library",
    only_molecule_ids: set[int] | None = None,
) -> dict[str, int]:
    """
    สร้างงาน docking สำหรับทุก structure x ทุก receptor ที่เลือก

    ค่าเริ่มต้นคือเฉพาะ receptor ชุดที่ 1 (ชุดที่ใช้คัดเลือก)
    ชุดที่ 2 ใช้ทดสอบความสม่ำเสมอเฉพาะ top-K จึง enqueue ทีหลังแยกต่างหาก

    งานที่มี cache_key ซ้ำจะไม่ถูกสร้างใหม่ เรียกซ้ำได้โดยไม่เกิดงานซ้ำ
    """
    dcfg = config["docking"]
    receptors = config["receptors"]

    names = list(receptor_names) if receptor_names else [
        n for n, r in receptors.items()
        if structure_set is None or int(r.get("set", 1)) == structure_set
    ]

    # ลงทะเบียน receptor ลงฐานข้อมูลก่อน (ถ้ายังไม่มี)
    receptor_ids: dict[str, int] = {}
    for name in names:
        r = receptors[name]
        if r.get("center") is None or r.get("size") is None:
            print("  ข้าม {} — ยังไม่ได้คำนวณ docking box".format(name))
            continue
        pdbqt = Path(r["pdbqt"])
        file_hash = _receptor_hash(pdbqt)
        receptor_ids[name] = db.add_receptor(
            name=name,
            target=r["target"],
            file_hash=file_hash,
            box_center=r["center"],
            box_size=r["size"],
            structure_set=int(r.get("set", 1)),
            pdb_id=r.get("pdb_id"),
            chain=r.get("chain"),
            file_path=str(pdbqt),
            conformational_state=r.get("conformational_state"),
            notes=r.get("note"),
        )

    # 🔴 ข้ามสารอ้างอิงเสมอ ไม่ใช่ตัวเลือก
    #
    # สารอ้างอิงต้องคู่กับเป้าหมายของตัวเองเท่านั้น ซึ่ง load-reference จัดการให้แล้ว
    # โดยอ่านจาก worklist ที่ระบุคู่ไว้ชัดเจน
    #
    # ส่วนคำสั่งนี้จับทุกโครงสร้างคูณทุก receptor ซึ่งถูกสำหรับไลบรารีอนุพันธ์
    # แต่ถ้าเผลอจับสารอ้างอิงด้วย จะได้คู่ผิดฝา เช่นสารอ้างอิงของ C-RAF
    # ถูกส่งไป dock กับ VEGFR2 ซึ่งได้ตัวเลขที่เอาไปใช้ไม่ได้ และกินเวลาเครื่องฟรี
    #
    # ทำเป็นกฎตายตัวเพราะถ้าปล่อยให้เป็นหน้าที่ของผู้ใช้ที่ต้องจำ
    # ความผิดพลาดนี้จะกลับมาทุกครั้งที่มีคนรัน enqueue ซ้ำ
    sql = """
        SELECT st.id AS id
          FROM structures st
          JOIN molecules m ON m.id = st.molecule_id
         WHERE (m.source IS NULL OR m.source != 'reference')
    """
    params: list[Any] = []
    if only_molecule_ids is not None:
        wanted = sorted(int(i) for i in only_molecule_ids)
        sql += " AND m.id IN ({})".format(",".join("?" * len(wanted)))
        params.extend(wanted)
    sql += " ORDER BY st.id"

    structures = db.conn.execute(sql, params).fetchall()
    if not structures:
        raise ValueError("ไม่มี structure ในฐานข้อมูล — รัน src.generate ก่อน")

    created = 0
    skipped = 0
    with db.transaction():
        for srow in structures:
            for name, rid in receptor_ids.items():
                _, was_created = db.enqueue_job(
                    structure_id=int(srow["id"]),
                    receptor_id=rid,
                    exhaustiveness=int(dcfg["exhaustiveness"]),
                    seed=int(dcfg["seed"]),
                    vina_version=_vina_version(config),
                    al_round=al_round,
                    selected_by=selected_by,
                )
                created += was_created
                skipped += (not was_created)

    return {
        "receptors": len(receptor_ids),
        "structures": len(structures),
        "jobs_created": created,
        "jobs_already_present": skipped,
    }


def _receptor_hash(pdbqt: Path) -> str:
    """
    hash ของไฟล์ receptor — ถ้าเตรียม receptor ใหม่ cache จะ miss เองอัตโนมัติ

    ถ้ายังไม่มีไฟล์ (เช่นตอนวางแผนก่อนเตรียมจริง) ใช้ชื่อไฟล์แทนไปก่อน
    แล้วจะ miss เมื่อไฟล์จริงปรากฏ ซึ่งเป็นพฤติกรรมที่ปลอดภัย
    """
    from .db import file_sha256
    if pdbqt.exists():
        return file_sha256(pdbqt)
    from .db import hash_text
    return "MISSING:" + hash_text(str(pdbqt))


def register_receptors(
    db: Database,
    names: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, int]:
    """
    ลงทะเบียน receptor ตามชื่อที่ระบุลงฐานข้อมูล คืนชื่อ -> id

    ชื่อที่ไม่มีใน config ต้องหยุดทันที ไม่ใช่เดาว่าหมายถึงตัวไหน
    คะแนน docking ผูกกับ receptor ที่ใช้คำนวณ ถ้าเดาผิดคือเอาคะแนนไปแปะ
    กับโปรตีนผิดตัว ซึ่งทำให้ข้อสรุปทั้งหมดผิดโดยไม่มีอะไรฟ้อง
    """
    from .errors import SetupError

    known = config["receptors"]
    unknown = sorted({n for n in names if n not in known})
    if unknown:
        raise SetupError(
            "อ้างถึง receptor ที่ไม่มีใน config: {}\n"
            "  ที่มีอยู่: {}".format(", ".join(unknown), ", ".join(sorted(known))))

    ids: dict[str, int] = {}
    for name in sorted(set(names)):
        r = known[name]
        if r.get("center") is None or r.get("size") is None:
            raise SetupError(
                "receptor {} ยังไม่มีค่า docking box ใน config — ใช้งานไม่ได้".format(name))
        pdbqt = Path(r["pdbqt"])
        ids[name] = db.add_receptor(
            name=name, target=r["target"], file_hash=_receptor_hash(pdbqt),
            box_center=r["center"], box_size=r["size"],
            structure_set=int(r.get("set", 1)), pdb_id=r.get("pdb_id"),
            chain=r.get("chain"), file_path=str(pdbqt),
            conformational_state=r.get("conformational_state"),
            notes=r.get("note"),
        )
    return ids


def verify_receptor_files(db: Database) -> None:
    """
    ตรวจว่าไฟล์ receptor ในเครื่องนี้ยังเป็นไฟล์เดียวกับที่ลงทะเบียนไว้ตอน enqueue

    ทำไมต้องตรวจซ้ำ ทั้งที่ enqueue คำนวณ hash ไว้แล้ว
    ------------------------------------------------------------------
    วิธีใช้งานสองเครื่องคือสร้างคิวครั้งเดียวแล้วคัดลอกไฟล์ฐานข้อมูลไปอีกเครื่อง
    ฐานข้อมูลจึงพก hash ของไฟล์ "เครื่องแรก" ติดไปด้วย แต่ตอน dock จริง
    แต่ละเครื่องอ่านไฟล์ .pdbqt ของตัวเองจากดิสก์

    ถ้าสองไฟล์นั้นไม่เหมือนกัน แต่ละเครื่องจะ dock ใส่โปรตีนคนละไฟล์
    โดยไม่มีอะไรฟ้อง และเพราะแบ่ง shard กันไปคนละครึ่ง merge_db ก็จับไม่ได้
    เพราะไม่มีงานไหนทับกันให้เทียบคะแนน

    ตรวจครั้งเดียวตอนเริ่มรัน ไม่ใช่ทุกงาน เพราะไฟล์ไม่เปลี่ยนระหว่างรัน
    และการ hash ไฟล์หลายร้อย KB ทุกงานเป็นการเสียเวลาเปล่า
    """
    from .db import file_sha256
    from .errors import SetupError

    problems: list[str] = []
    rows = db.conn.execute(
        "SELECT name, file_path, file_hash FROM receptors ORDER BY name").fetchall()

    for row in rows:
        if not row["file_path"]:
            continue
        path = Path(row["file_path"])
        if not path.exists():
            problems.append("  {} : ไม่พบไฟล์ {}".format(row["name"], path))
            continue
        actual = file_sha256(path)
        if actual != row["file_hash"]:
            problems.append(
                "  {} : ไฟล์ไม่ตรงกับที่ลงทะเบียนไว้\n"
                "      ไฟล์นี้      {}\n"
                "      ที่ลงทะเบียน {}\n"
                "      {}".format(row["name"], actual[:16], row["file_hash"][:16], path))

    if problems:
        raise SetupError(
            "ไฟล์ receptor ไม่ตรงกับที่ลงทะเบียนไว้ตอนสร้างคิวงาน\n"
            + "\n".join(problems)
            + "\n\n"
            "  คะแนน docking ขึ้นกับไฟล์ receptor โดยตรง ถ้าใช้คนละไฟล์\n"
            "  ผลจากสองเครื่องจะเทียบกันไม่ได้ และจะไม่มีอะไรฟ้องให้รู้เลย\n"
            "  ขอไฟล์ .pdbqt ตัวเดียวกับเครื่องที่สร้างคิวมาใช้ อย่าแปลงใหม่เอง")


def _vina_version(config: Mapping[str, Any]) -> str:
    """เวอร์ชันของ vina — เป็นส่วนหนึ่งของ cache key เพราะคะแนนขึ้นกับเวอร์ชัน"""
    return str(config["docking"].get("vina_version", "1.2.7"))


# ===========================================================================
# ตัว worker
# ===========================================================================

class Worker:
    """
    วนลูปทำงาน docking จนกว่าจะหมดคิวหรือถูกสั่งหยุด

    heartbeat ถูกส่งจาก callback ของ run_with_metrics ซึ่งถูกเรียกเป็นระยะ
    ระหว่างที่ vina ทำงานอยู่ ลูปเดียวจึงทำสองหน้าที่: วัด CPU และบอกว่ายังไม่ตาย
    ไม่ต้องสร้างเธรดเพิ่มให้ซับซ้อน
    """

    def __init__(
        self,
        db: Database,
        config: Mapping[str, Any],
        run_id: int,
        shard: int | None = None,
        of: int | None = None,
        dock_fn=dock_structure,
        source: str | None = None,
        selected_by: str | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.run_id = run_id
        self.shard = shard
        self.of = of
        self.source = source
        self.selected_by = selected_by
        self.dock_fn = dock_fn
        self.stop_requested = False
        self._current_job_id: int | None = None

    def request_stop(self, *_args) -> None:
        """สั่งหยุดอย่างสุภาพ — ทำงานชิ้นปัจจุบันให้จบก่อนแล้วค่อยออก"""
        if not self.stop_requested:
            print("\nได้รับสัญญาณหยุด — จะทำงานชิ้นปัจจุบันให้จบก่อนแล้วค่อยออก")
            print("(กด Ctrl-C อีกครั้งเพื่อหยุดทันที งานที่ค้างจะถูกคืนคิวอัตโนมัติ)")
        self.stop_requested = True

    # -- ลูปหลัก -----------------------------------------------------------

    def run(self, max_jobs: int | None = None, verbose: bool = True) -> WorkerStats:
        stats = WorkerStats()
        t0 = time.perf_counter()

        # คืนงานของ worker ที่ตายไปแล้วเข้าคิวก่อนเริ่ม
        requeued = self.db.requeue_stale_jobs()
        if requeued and verbose:
            print("คืนงานที่ค้างจาก worker ที่หยุดไปแล้ว {} ชิ้น\n".format(requeued))

        while not self.stop_requested:
            if max_jobs is not None and stats.n_total >= max_jobs:
                break

            job = self.db.claim_job(shard=self.shard, of=self.of,
                                    source=self.source,
                                    selected_by=self.selected_by)
            if job is None:
                if self.db.requeue_stale_jobs():
                    continue          # มีงานค้างถูกคืนมา ลองใหม่
                break                 # หมดคิวจริง

            self._current_job_id = job["id"]
            try:
                self._handle_job(job, stats, verbose=verbose)
            except KeyboardInterrupt:
                self.db.fail_job(job["id"], "ถูกผู้ใช้สั่งหยุดกลางคัน")
                raise
            finally:
                self._current_job_id = None

        stats.wall_seconds = time.perf_counter() - t0
        return stats

    def _handle_job(self, job: Mapping[str, Any], stats: WorkerStats,
                    verbose: bool = True) -> None:
        job_id = int(job["id"])

        # ---- 1. เช็ค cache ก่อนเสมอ ----
        cached = self.db.lookup_cached_score(job["cache_key"], run_id=self.run_id)
        if cached is not None:
            self.db.complete_job(
                job_id=job_id, run_id=self.run_id,
                affinity=float(cached["affinity"]),
                wall_seconds=0.0, cpu_seconds=0.0,
                vina_version=cached["vina_version"],
                out_pdbqt_path=cached.get("out_pdbqt_path"),
            )
            stats.n_from_cache += 1
            if verbose:
                print("  งาน {:>6}  cache hit  {:.2f} kcal/mol".format(
                    job_id, float(cached["affinity"])))
            return

        # ---- 2. เตรียมข้อมูลที่ต้องใช้ ----
        srow = self.db.conn.execute(
            "SELECT smiles, molecule_id, protonation_state FROM structures WHERE id = ?",
            (job["structure_id"],)).fetchone()
        rrow = self.db.get_receptor(int(job["receptor_id"]))

        receptor = {
            "pdbqt": rrow["file_path"],
            "center": [rrow["box_center_x"], rrow["box_center_y"], rrow["box_center_z"]],
            "size": [rrow["box_size_x"], rrow["box_size_y"], rrow["box_size_z"]],
            "description": rrow["name"],
        }

        lcfg = self.config["ligand_prep"]
        ligand_path = Path(lcfg["output_dir"]) / "structure_{:07d}.pdbqt".format(
            int(job["structure_id"]))
        out_path = Path(lcfg["pose_dir"]) / "job_{:07d}.pdbqt".format(job_id)

        # ---- 3. รัน vina พร้อมส่ง heartbeat ----
        try:
            result: DockingResult = self.dock_fn(
                smiles=srow["smiles"],
                receptor=receptor,
                config=self.config,
                ligand_pdbqt=ligand_path,
                out_pdbqt=out_path,
                seed=int(job["seed"]),
                on_sample=lambda w, c: self.db.heartbeat(job_id),
            )
        except MachineSuspended as exc:
            # 🔴 เครื่องหลับระหว่างรัน ไม่ใช่ความผิดของโมเลกุล
            # คืนงานเข้าคิวโดยไม่นับเป็นการลอง ไม่งั้นเครื่องที่หลับสามคืน
            # ติดกันจะทำให้งานที่ไม่มีปัญหาถูกตีตราว่าล้มเหลวถาวร
            self.db.release_job(job_id, str(exc)[:500])
            stats.n_suspended += 1
            if verbose:
                print("  งาน {:>6}  เครื่องหลับระหว่างรัน — คืนงานเข้าคิวแล้ว"
                      .format(job_id))
            return
        except (LigandPrepError, VinaError, ValueError) as exc:
            self.db.fail_job(job_id, str(exc)[:500])
            stats.n_failed += 1
            stats.errors.append("งาน {}: {}".format(job_id, str(exc)[:200]))
            if verbose:
                print("  งาน {:>6}  ล้มเหลว: {}".format(job_id, str(exc)[:70]))
            return

        # ---- 4. บันทึกผล ----
        self.db.complete_job(
            job_id=job_id, run_id=self.run_id,
            affinity=result.best_affinity,
            wall_seconds=result.wall_seconds,
            cpu_seconds=result.cpu_seconds,
            vina_version=_vina_version(self.config),
            all_modes=result.affinities,
            out_pdbqt_path=str(out_path) if lcfg.get("keep_poses", True) else None,
        )
        stats.n_done += 1
        stats.cpu_seconds += result.cpu_seconds

        if not lcfg.get("keep_poses", True):
            out_path.unlink(missing_ok=True)

        if verbose:
            print("  งาน {:>6}  {:.2f} kcal/mol  ({:.1f} วินาที CPU)".format(
                job_id, result.best_affinity, result.cpu_seconds))


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ตอนที่ 5: รัน docking")
    sub = ap.add_subparsers(dest="command", required=True)

    p_enq = sub.add_parser("enqueue", help="สร้างคิวงาน docking")
    p_enq.add_argument("--config", default="config/config.yaml")
    p_enq.add_argument("--set", type=int, default=1,
                       help="ชุดโครงสร้าง (1 = ชุดหลักที่ใช้คัดเลือก)")
    p_enq.add_argument("--receptors", nargs="*")
    p_enq.add_argument(
        "--only-passing", action="store_true",
        help="เข้าคิวเฉพาะโมเลกุลที่ผ่านเกณฑ์เทียบซอราเฟนิบ "
             "ใช้กับเป้าหมายที่เป็นตัวชี้วัดเสริมอย่าง B-RAF "
             "(825 งาน แทนที่จะเป็น 3,970 งาน)")
    p_enq.add_argument("--ranking", default=DEFAULT_RANKING,
                       help="ตารางอันดับที่ใช้อ่านว่าใครผ่านเกณฑ์")

    p_run = sub.add_parser("run", help="เริ่มทำงานในคิว")
    p_run.add_argument("--config", default="config/config.yaml")
    p_run.add_argument("--shard", type=int)
    p_run.add_argument("--of", type=int)
    p_run.add_argument("--max-jobs", type=int)
    p_run.add_argument(
        "--source", default=None,
        help="ทำเฉพาะงานของสารกลุ่มนี้ก่อน เช่น validation หรือ reference "
             "(ไม่ใส่ = ไล่ทั้งคิวตามลำดับ id)")
    p_run.add_argument(
        "--selected-by", default=None,
        help="ทำเฉพาะงานที่เข้าคิวมาด้วยเหตุผลนี้ เช่น dude หรือ seed_variance "
             "(ใช้แบ่งงานข้ามเครื่องให้ไม่ซ้อนกัน)")
    p_run.add_argument("--quiet", action="store_true")

    p_st = sub.add_parser("status", help="ดูสถานะคิว")
    p_st.add_argument("--failures", type=int, default=10,
                      help="แสดงรายละเอียดงานที่ล้มเหลวกี่งาน (ค่าเริ่มต้น 10)")
    p_st.add_argument("--config", default="config/config.yaml")

    args = ap.parse_args(argv)
    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    if args.command == "enqueue":
        only_ids = None
        selected_by = "full_library"
        if args.only_passing:
            from .errors import SetupError
            try:
                only_ids = passing_molecule_ids(args.ranking)
            except SetupError as exc:
                print("ยังทำขั้นตอนนี้ไม่ได้\n{}".format(exc), file=sys.stderr)
                return 1
            selected_by = "passing_only"
            print("เข้าคิวเฉพาะโมเลกุลที่ผ่านเกณฑ์ {:,} ตัว"
                  .format(len(only_ids)))

        print("กำลังสร้างคิวงาน docking ...")
        info = enqueue_all(db, config, receptor_names=args.receptors,
                           structure_set=args.set, selected_by=selected_by,
                           only_molecule_ids=only_ids)
        print()
        for k, v in info.items():
            print("  {:<24} {:>8,}".format(k, v))
        print()
        print("เริ่มทำงานด้วย: python -m src.worker run")
        print("แบ่งสองเครื่อง: python -m src.worker run --shard 0 --of 2")
        return 0

    if args.command == "status":
        counts = db.job_status_counts()
        total = sum(counts.values())
        print("สถานะคิวงาน (ทั้งหมด {:,} งาน)".format(total))
        for name in ["pending", "claimed", "done", "failed"]:
            n = counts.get(name, 0)
            pct = (100 * n / total) if total else 0
            print("  {:<10} {:>8,}  {:5.1f}%".format(name, n, pct))
        cost = db.compute_cost_summary()
        print()
        print("  CPU-hours ที่ใช้ไปแล้ว : {:.2f}".format(cost["cpu_hours_total"]))
        if cost["n_scores"]:
            print("  เฉลี่ยต่องาน            : {:.1f} วินาที CPU".format(
                cost["mean_cpu_seconds"]))
            remaining = counts.get("pending", 0)
            if remaining:
                est = remaining * cost["mean_cpu_seconds"] / 3600
                print("  เหลืออีกประมาณ          : {:.1f} CPU-hours".format(est))

        # 🔴 "ยังทำงานอยู่ไหม" เป็นคำถามที่จำนวนงานค้างตอบไม่ได้
        # ถ้าโปรแกรมตายกลางคัน ตัวเลขจะค้างเท่าเดิมตลอดไปโดยไม่มีอะไรบอก
        act = db.recent_activity()
        print()
        if act["seconds_since"] is None:
            print("  ยังไม่เคยมีคะแนนถูกบันทึกเลย")
        else:
            mins = act["seconds_since"] / 60.0
            if mins < 2:
                state = "🟢 กำลังทำงานอยู่"
            elif mins < 20:
                state = "🟡 เงียบไป {:.0f} นาที".format(mins)
            else:
                state = "🔴 หยุดไปแล้ว (เงียบ {:.1f} ชั่วโมง)".format(mins / 60)
            print("  สถานะตอนนี้             : {}".format(state))
            print("  คะแนนล่าสุดบันทึกเมื่อ   : {:.1f} นาทีที่แล้ว".format(mins))
            if act["n_recent"]:
                print("  {:.0f} นาทีที่ผ่านมาทำได้   : {:,} งาน "
                      "({:,.0f} งาน/ชั่วโมง)".format(
                          act["window_minutes"], act["n_recent"],
                          act["jobs_per_hour"]))
                remaining = counts.get("pending", 0)
                if remaining and act["jobs_per_hour"] > 0:
                    hours = remaining / act["jobs_per_hour"]
                    print("  คาดว่าจะเสร็จในอีก       : {:.1f} ชั่วโมง "
                          "(จากความเร็วจริงตอนนี้)".format(hours))
            else:
                print("  {:.0f} นาทีที่ผ่านมา        : ไม่มีงานเสร็จเลย".format(
                    act["window_minutes"]))

        # 🔴 ถ้ามีงานล้มเหลว ต้องบอกด้วยว่าเพราะอะไร ไม่ใช่บอกแค่จำนวน
        #
        # เหตุผลเก็บอยู่ในคอลัมน์ jobs.last_error มาตลอด แต่ไม่มีคำสั่งไหน
        # แสดงออกมา ผู้ใช้จึงเห็นแค่เลข "failed 2" แล้วไม่มีทางรู้ว่า
        # เป็น timeout (ไม่เป็นไร บันทึกลงตารางการสูญเสีย) หรือเป็นปัญหา
        # การตั้งค่า เช่น หาไฟล์ receptor ไม่เจอ (ต้องหยุดแก้ก่อนทำต่อ)
        # ซึ่งสองอย่างนี้ต้องทำคนละอย่างกันโดยสิ้นเชิง
        if counts.get("failed"):
            print()
            print("งานที่ล้มเหลว")
            rows = db.failed_jobs(limit=args.failures)
            for r in rows:
                kind = {"legacy_import": "ไลบรารี",
                        "reference": "สารอ้างอิง"}.get(r["source"], r["source"] or "?")
                print("  [{}] {} | {} | ลองไปแล้ว {} ครั้ง".format(
                    kind, r["inchikey"] or "?", r["receptor"], r["attempts"]))
                print("      {}".format(r["last_error"] or "(ไม่ได้บันทึกเหตุผล)"))
            n_more = counts["failed"] - len(rows)
            if n_more > 0:
                print("  ... และอีก {:,} งาน (ดูทั้งหมดด้วย --failures {})".format(
                    n_more, counts["failed"]))
            print()
            print("  สรุปตามสาเหตุ")
            for reason, n in db.failure_reasons():
                print("    {:>5,}  {}".format(n, reason))
        return 0

    # ---- run ----
    if (args.shard is None) != (args.of is None):
        ap.error("ต้องระบุ --shard และ --of คู่กัน")

    # ตรวจไฟล์ receptor ก่อนเริ่ม ไม่ใช่หลังจาก dock ไปแล้วหลายชั่วโมง
    verify_receptor_files(db)

    run_id = db.start_run(command="worker run shard={} of={}{}{}".format(
        args.shard, args.of,
        " source={}".format(args.source) if args.source else "",
        " selected_by={}".format(args.selected_by) if args.selected_by else ""))
    worker = Worker(db, config, run_id, shard=args.shard, of=args.of,
                    source=args.source, selected_by=args.selected_by)

    signal.signal(signal.SIGINT, worker.request_stop)
    try:
        signal.signal(signal.SIGTERM, worker.request_stop)
    except (AttributeError, ValueError):               # pragma: no cover
        pass

    pending = db.pending_count(shard=args.shard, of=args.of)
    print("=" * 62)
    print("เริ่มทำงาน docking  (worker {})".format(db.worker_id))
    if args.of:
        print("แบ่งงาน: shard {} จาก {}".format(args.shard, args.of))
    if args.selected_by:
        print("ทำเฉพาะงานกลุ่ม: {}".format(args.selected_by))
    if args.source:
        print("ทำเฉพาะสารกลุ่ม: {}".format(args.source))
    print("งานที่รออยู่: {:,}".format(pending))
    print("=" * 62)

    stats = worker.run(max_jobs=args.max_jobs, verbose=not args.quiet)
    db.finish_run(run_id)

    print()
    print("=" * 62)
    print(stats.summary())
    if stats.errors:
        print()
        print("ตัวอย่างข้อผิดพลาด:")
        for e in stats.errors[:5]:
            print("  {}".format(e))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
