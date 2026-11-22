# -*- coding: utf-8 -*-
"""
import_legacy.py — นำผล docking จาก legacy/dock_runner.py เข้าฐานข้อมูลปัจจุบัน

ทำไมต้องมีสะพานเส้นนี้
---------------------------------------------------------------------------
งาน docking ส่วนใหญ่ของโครงงานถูกทำไปแล้วด้วยสคริปต์รุ่นเก่า ซึ่งเขียนผลเป็น
results.csv ส่วน pipeline ปัจจุบันเก็บทุกอย่างในฐานข้อมูล และขั้นตอนวิเคราะห์
ทั้งหมด (surrogate, cascade, การจัดอันดับ) อ่านจากฐานข้อมูล

ถ้าไม่มีสะพานเชื่อม ผลหลายพันงานที่ใช้เวลาหลายสิบชั่วโมงกว่าจะได้มา
จะเอามาใช้กับเครื่องมือที่เขียนไว้ไม่ได้เลย

🔴 หลักการ: ห้ามเติมข้อมูลที่ไม่มีให้ดูเหมือนมี
---------------------------------------------------------------------------
สคริปต์รุ่นเก่าเก็บข้อมูลน้อยกว่า pipeline ปัจจุบันอยู่สองเรื่อง

  1. ไม่ได้บันทึก CPU time (มีแต่ wall time)
  2. ไม่ได้แจกแจง protonation state (หนึ่งโมเลกุล = หนึ่งโครงสร้าง)

ทั้งสองเรื่องถูกบันทึกไว้อย่างเปิดเผย: cpu_seconds เป็นค่าอนุมานจาก
wall x cpu_per_job และ protonation_state ติดป้ายว่า "legacy_as_supplied"
เพื่อให้แยกออกได้เสมอว่าแถวไหนมาจากการนำเข้า ไม่ใช่จากการรันของ pipeline นี้

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli import-legacy ^
        --sources C:\\YSC-sorafenib\\results\\craf C:\\YSC-sorafenib\\results\\vegfr2 ^
        --manifest C:\\YSC-sorafenib\\ligands\\manifest.csv

รวมโฟลเดอร์ที่พิมพ์ผิดเข้ามาด้วยได้ ใส่ต่อท้าย --sources ได้เลย
การตรวจค่าขัดกันใช้ merge_results.py ตัวเดิม จึงได้การตรวจชุดเดียวกัน
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

# ป้ายที่ติดให้โครงสร้างที่นำเข้ามา
# ต้องต่างจากป้ายของ pipeline ปัจจุบัน (เช่น "pH7.4_s0") เพื่อให้แยกออกได้เสมอ
LEGACY_STATE = "legacy_as_supplied"


@dataclass
class ImportReport:
    sources: list[str] = field(default_factory=list)
    rows_read: int = 0
    imported: int = 0
    already_present: int = 0
    duplicate_molecule: int = 0
    unknown_ligand: list[str] = field(default_factory=list)
    unsuitable_smiles: list[str] = field(default_factory=list)
    conflicts: int = 0
    cpu_per_job: int = 1
    cpu_seconds_is_estimated: bool = True

    def summary(self) -> str:
        lines = ["นำเข้าผล docking จากสคริปต์รุ่นเก่า", ""]
        for s in self.sources:
            lines.append("  {}".format(s))
        lines += [
            "",
            "  {:<40} {:>8,}".format("แถวที่อ่านได้", self.rows_read),
            "  {:<40} {:>8,}".format("นำเข้าใหม่", self.imported),
            "  {:<40} {:>8,}".format("เคยนำเข้ามาแล้ว ข้ามไป", self.already_present),
            "  {:<40} {:>8,}".format("รหัสคนละตัวแต่เป็นโมเลกุลเดียวกัน", self.duplicate_molecule),
        ]
        if self.duplicate_molecule:
            lines += [
                "",
                "ℹ️  ไลบรารีมีสารเดียวกันหลายรหัส จำนวนโมเลกุลที่ dock จริงจึงน้อยกว่า",
                "    จำนวนงานที่รัน — ต้องอธิบายข้อนี้ในรายงาน",
            ]
        if self.unknown_ligand:
            lines += [
                "",
                "⚠️  หา SMILES ไม่เจอใน manifest {:,} ตัว — ไม่ได้นำเข้า".format(
                    len(self.unknown_ligand)),
                "    {}".format(", ".join(self.unknown_ligand[:8])),
            ]
            if len(self.unknown_ligand) > 8:
                lines.append("    ... และอีก {:,} ตัว".format(len(self.unknown_ligand) - 8))
        if self.unsuitable_smiles:
            lines += [
                "",
                "⚠️  ปรับมาตรฐาน SMILES ไม่ได้ {:,} ตัว — ไม่ได้นำเข้า".format(
                    len(self.unsuitable_smiles)),
                "    {}".format(", ".join(self.unsuitable_smiles[:8])),
            ]
        if self.conflicts:
            lines += [
                "",
                "🔴 พบค่าขัดกันระหว่างแหล่ง {:,} งาน — ตรวจด้วย `merge` ก่อน".format(
                    self.conflicts),
            ]
        lines += [
            "",
            "หมายเหตุเรื่องความครบถ้วนของข้อมูล",
            "  cpu_seconds เป็นค่าอนุมาน = wall_s x cpu_per_job ({})".format(self.cpu_per_job),
            "  เพราะสคริปต์รุ่นเก่าไม่ได้บันทึก CPU time ไว้",
            "  protonation_state ติดป้าย {!r} เพราะรุ่นเก่าไม่ได้แจกแจงสถานะ".format(
                LEGACY_STATE),
        ]
        return "\n".join(lines)


def read_manifest(path: str | Path) -> dict[str, str]:
    """
    อ่าน manifest.csv ของ prepare_ligands.py คืน ligand_id -> smiles

    manifest คือไฟล์เดียวที่บอกได้ว่า ligand_id ในผล docking หมายถึงโมเลกุลใด
    ถ้าไม่มีไฟล์นี้ ผลที่นำเข้าจะเป็นแค่ตัวเลขที่ไม่รู้ว่าของสารอะไร
    """
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบ manifest ที่ {}\n"
            "  ไฟล์นี้คือตัวเชื่อม ligand_id กับ SMILES ขาดไม่ได้\n"
            "  ปกติอยู่ที่ ligands/manifest.csv ของโปรเจกต์รุ่นเก่า".format(p))

    with io.open(p, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    out: dict[str, str] = {}
    for r in rows:
        lig = (r.get("ligand_id") or "").strip()
        smi = (r.get("smiles") or "").strip()
        if lig and smi:
            out[lig] = smi
    return out


def _resolve_receptor_ids(
    db,
    receptor_names: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, int]:
    """
    ลงทะเบียน receptor ที่ปรากฏในผล docking ลงฐานข้อมูล คืนชื่อ -> id

    ชื่อที่ไม่มีใน config ต้องหยุดทันที ไม่ใช่เดาว่าหมายถึงตัวไหน
    คะแนน docking ผูกกับ receptor ที่ใช้คำนวณ ถ้าเดาผิดคือเอาคะแนนไปแปะ
    กับโปรตีนผิดตัว ซึ่งทำให้ข้อสรุปทั้งหมดผิดโดยไม่มีอะไรฟ้อง
    """
    from .worker import _receptor_hash

    known = config["receptors"]
    unknown = sorted({n for n in receptor_names if n not in known})
    if unknown:
        raise SetupError(
            "ผล docking อ้างถึง receptor ที่ไม่มีใน config: {}\n"
            "  ที่มีอยู่: {}\n"
            "  ตรวจว่าใช้ config.yaml ตัวเดียวกับตอน dock หรือไม่".format(
                ", ".join(unknown), ", ".join(sorted(known))))

    ids: dict[str, int] = {}
    for name in sorted(set(receptor_names)):
        r = known[name]
        if r.get("center") is None or r.get("size") is None:
            raise SetupError(
                "receptor {} ยังไม่มีค่า docking box ใน config — "
                "นำเข้าผลของมันไม่ได้".format(name))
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


def import_legacy_results(
    db,
    sources: Sequence[str | Path],
    manifest_path: str | Path,
    config: Mapping[str, Any],
    run_id: int,
    cpu_per_job: int = 1,
) -> ImportReport:
    """
    อ่านผลจาก results.csv ทุกแหล่ง แล้วสร้างโมเลกุล โครงสร้าง งาน และคะแนน

    ใช้ merge_results.merge() อ่านและยุบแถวซ้ำ จึงได้การตรวจค่าขัดกัน
    ชุดเดียวกับคำสั่ง `merge` โดยไม่ต้องเขียนตรรกะซ้ำ
    """
    from .merge_results import merge
    from .standardize import StandardizationError, standardize_smiles

    report = ImportReport(sources=[str(s) for s in sources], cpu_per_job=int(cpu_per_job))
    manifest = read_manifest(manifest_path)

    rows, merge_report = merge(sources, affinity_tolerance=0.0)
    report.rows_read = len(rows)
    report.conflicts = len(merge_report.conflicts)

    receptor_ids = _resolve_receptor_ids(
        db, [r.get("receptor", "") for r in rows], config)

    dcfg = config["docking"]
    vina_version = str(dcfg.get("vina_version", "1.2.7"))

    # จำผลการปรับมาตรฐานไว้ เพราะโมเลกุลเดียวกันถูก dock กับหลาย receptor
    # ของจริงมี ~3,300 โมเลกุล แต่ ~6,600 แถว การคิดซ้ำคือเสียเวลาไปครึ่งหนึ่งฟรี ๆ
    standardized: dict[str, Any] = {}
    # แยกสองกรณีที่ดูเหมือนกันแต่คนละความหมาย
    #   scored_before = เคยนำเข้ามาแล้วในรอบก่อน
    #   scored_now    = เพิ่งให้คะแนนไปในรอบนี้ (= ไลบรารีมีโมเลกุลซ้ำ)
    scored_before = {
        r["job_id"] for r in db.conn.execute("SELECT job_id FROM scores")
    }
    scored_now: set[int] = set()

    for row in rows:
        lig_id = (row.get("ligand_id") or "").strip()
        smiles = manifest.get(lig_id)
        if not smiles:
            report.unknown_ligand.append(lig_id)
            continue

        if smiles not in standardized:
            try:
                standardized[smiles] = standardize_smiles(smiles, config)
            except (StandardizationError, ValueError):
                standardized[smiles] = None
        std = standardized[smiles]
        if std is None:
            report.unsuitable_smiles.append(lig_id)
            continue

        mol_id = db.add_molecule(
            smiles=std.smiles, inchikey=std.inchikey,
            source="legacy_import", run_id=run_id)
        structure_id = db.add_structure(
            molecule_id=mol_id, protonation_state=LEGACY_STATE,
            smiles=std.smiles, inchikey=std.inchikey)

        job_id, _created = db.enqueue_job(
            structure_id=structure_id,
            receptor_id=receptor_ids[row["receptor"]],
            exhaustiveness=int(float(row.get("exhaustiveness") or dcfg["exhaustiveness"])),
            seed=int(float(row.get("seed") or dcfg["seed"])),
            vina_version=vina_version,
            al_round=0,
            selected_by="legacy_import",
        )

        if job_id in scored_before:
            report.already_present += 1
            continue
        if job_id in scored_now:
            report.duplicate_molecule += 1
            continue

        wall = float(row.get("wall_s") or 0.0)
        db.complete_job(
            job_id=job_id, run_id=run_id,
            affinity=float(row["affinity"]),
            wall_seconds=wall,
            cpu_seconds=wall * float(cpu_per_job),
            vina_version=vina_version,
        )
        scored_now.add(job_id)
        report.imported += 1

    return report


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="นำผล docking จากสคริปต์รุ่นเก่า (results.csv) เข้าฐานข้อมูล")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--sources", nargs="+", required=True,
                    help="โฟลเดอร์ผลลัพธ์ เช่น results/craf results/vegfr2")
    ap.add_argument("--manifest", required=True,
                    help="ligands/manifest.csv ของโปรเจกต์รุ่นเก่า")
    ap.add_argument("--cpu-per-job", type=int, default=1,
                    help="ค่า cpu_per_job ที่ใช้ตอน dock จริง (ดูใน config รุ่นเก่า)")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    run_id = db.start_run(
        command="import-legacy sources={}".format(",".join(args.sources)),
        notes="นำเข้าจาก results.csv ของ legacy/dock_runner.py; "
              "cpu_seconds เป็นค่าอนุมาน wall x cpu_per_job={}".format(args.cpu_per_job))

    report = import_legacy_results(
        db, sources=args.sources, manifest_path=args.manifest,
        config=config, run_id=run_id, cpu_per_job=args.cpu_per_job)

    db.finish_run(run_id)

    print("=" * 70)
    print(report.summary())
    print("=" * 70)
    print()
    print("ดูสถานะคิวงานได้ด้วย: python -m src.cli status")
    return 0 if not report.conflicts else 1


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
