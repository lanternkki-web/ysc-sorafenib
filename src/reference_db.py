# -*- coding: utf-8 -*-
"""
reference_db.py — นำชุดสารอ้างอิงเข้าฐานข้อมูลเพื่อรอ dock

ทำไมต้องมีขั้นตอนนี้
---------------------------------------------------------------------------
คะแนน Vina ดิบเทียบข้ามเป้าหมายไม่ได้ เพราะ C-RAF กับ VEGFR2 มีขนาดโพรง
และลักษณะต่างกัน คะแนน -10 ที่ VEGFR2 จึงไม่ได้ "ดีเท่า" คะแนน -10 ที่ C-RAF

วิธีแก้ของโครงงานคือแปลงคะแนนดิบเป็น **เปอร์เซ็นไทล์เทียบกับสารที่รู้ฤทธิ์จริง**
ของเป้าหมายนั้น ๆ ซึ่งแปลว่า **ต้อง dock ชุดสารอ้างอิงด้วย** ไม่ใช่แค่ไลบรารี

`reference-set` สร้างรายชื่อสารอ้างอิงไว้ในไฟล์ CSV แล้ว ไฟล์นี้พามันเข้า
ฐานข้อมูล เพื่อให้ `enqueue` สร้างคิวงานให้ได้ตามปกติ แล้ว `dock` รันต่อได้เลย
รวมถึงแบ่งงานสองเครื่องด้วย `--shard` ได้เหมือนงานอื่น

ลำดับการใช้งาน
---------------------------------------------------------------------------
    python -m src.cli reference-set      # สร้างรายชื่อสารอ้างอิง
    python -m src.cli load-reference     # ไฟล์นี้ — พาเข้าฐานข้อมูล
    python -m src.cli enqueue            # สร้างคิวงาน
    python -m src.cli dock               # dock จริง

🔴 สารอ้างอิงต้องแยกออกจากไลบรารีได้เสมอ
---------------------------------------------------------------------------
ติดป้าย `molecules.source = 'reference'` เพราะสารเหล่านี้ทำหน้าที่
"นิยามสเกลของฤทธิ์ที่เกิดขึ้นจริง" ไม่ใช่ "ผู้สมัครที่เราจะพัฒนา"

ถ้าปนกันจนแยกไม่ออก สารอ้างอิงจะโผล่ไปอยู่ในอันดับผลลัพธ์สุดท้าย
ซึ่งผิดความหมายทั้งหมด และเป็นความผิดพลาดที่ไม่มีอะไรในตัวเลขฟ้องให้เห็น

🔴 ต้องได้รับการปฏิบัติแบบเดียวกับไลบรารีเป๊ะ
---------------------------------------------------------------------------
ไลบรารี 3,322 ตัวถูก dock ด้วย **SMILES มาตรฐานหนึ่งรูปต่อโมเลกุล**
ไม่ได้แจกแจง protonation state สารอ้างอิงจึงต้องทำแบบเดียวกัน

ถ้าสารอ้างอิงถูกแจกแจงหลายสถานะแล้วเอาคะแนนที่ดีที่สุดของแต่ละตัวมาใช้
สเกลเปอร์เซ็นไทล์จะสูงเกินจริง แล้วอนุพันธ์ของเราจะดูแย่กว่าที่ควรทั้งชุด
— เป็นอคติที่ไม่มีอะไรในผลลัพธ์ฟ้องให้เห็น
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

# ป้ายของโครงสร้างที่มาจากการปรับมาตรฐานรูปเดียว ไม่ได้แจกแจง protonation state
#
# ต่างจากป้าย 'legacy_as_supplied' ของไลบรารีตรงที่มาคนละทาง
# (อันนั้นมาจากสคริปต์รุ่นเก่า อันนี้มาจาก reference-set ของ pipeline ปัจจุบัน)
# แต่ **การปฏิบัติต่อโมเลกุลเหมือนกันทุกประการ** คือหนึ่งโมเลกุลหนึ่งรูป
# ซึ่งเป็นเงื่อนไขที่ทำให้เปอร์เซ็นไทล์เทียบกันได้อย่างเป็นธรรม
SINGLE_FORM_STATE = "single_standard_form"


@dataclass
class ReferenceLoadReport:
    source_csv: str = ""
    rows_read: int = 0
    loaded: int = 0
    already_present: int = 0
    jobs_created: int = 0
    jobs_already_present: int = 0
    unreadable: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = ["นำชุดสารอ้างอิงเข้าฐานข้อมูล", ""]
        lines.append("  {}".format(self.source_csv))
        lines += [
            "",
            "  {:<40} {:>8,}".format("แถวที่อ่านได้", self.rows_read),
            "  {:<40} {:>8,}".format("เพิ่มใหม่", self.loaded),
            "  {:<40} {:>8,}".format("มีอยู่แล้วในฐานข้อมูล", self.already_present),
            "  {:<40} {:>8,}".format("งาน docking ที่สร้างใหม่", self.jobs_created),
            "  {:<40} {:>8,}".format("งานที่มีอยู่แล้ว", self.jobs_already_present),
        ]
        if self.unreadable:
            lines += [
                "",
                "⚠️  ปรับมาตรฐาน SMILES ไม่ได้ {:,} ตัว — ไม่ได้เพิ่ม".format(
                    len(self.unreadable)),
                "    {}".format(", ".join(self.unreadable[:8])),
            ]
            if len(self.unreadable) > 8:
                lines.append("    ... และอีก {:,} ตัว".format(len(self.unreadable) - 8))
            lines.append("    🔴 สเกลเปอร์เซ็นไทล์จะสร้างจากสารน้อยกว่าที่ระบุในรายงาน")

        lines += [
            "",
            "ขั้นต่อไป: python -m src.cli dock      (คิวงานสร้างให้แล้ว ไม่ต้อง enqueue ซ้ำ)",
        ]
        return "\n".join(lines)


def read_reference_csv(path: str | Path) -> list[tuple[str, str]]:
    """อ่านไฟล์รายชื่อสารอ้างอิงจาก reference-set คืน (ligand_id, smiles)"""
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบรายชื่อสารอ้างอิงที่ {}\n"
            "  สร้างก่อนด้วย: python -m src.cli reference-set".format(p))

    with io.open(p, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    out: list[tuple[str, str]] = []
    for r in rows:
        lig = (r.get("ligand_id") or "").strip()
        smi = (r.get("smiles") or "").strip()
        if lig and smi:
            out.append((lig, smi))
    return out


def read_worklist(path: str | Path) -> list[tuple[str, str]]:
    """
    อ่าน worklist ของ reference-set คืน (ligand_id, ชื่อ receptor)

    คอลัมน์ receptor ในไฟล์นี้คือสิ่งที่บอกว่าสารตัวนี้เป็นสารอ้างอิง
    "ของเป้าหมายไหน" ซึ่งเป็นข้อมูลที่ขาดไม่ได้ เพราะสารอ้างอิงของ C-RAF
    เอาไป dock กับ VEGFR2 แล้วได้ตัวเลขที่ไม่มีความหมาย
    """
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบ worklist ที่ {}\n"
            "  สร้างก่อนด้วย: python -m src.cli reference-set".format(p))

    with io.open(p, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    out: list[tuple[str, str]] = []
    for r in rows:
        lig = (r.get("ligand_id") or "").strip()
        rec = (r.get("receptor") or "").strip()
        if lig and rec:
            out.append((lig, rec))
    return out


def load_reference_ligands(
    db,
    csv_path: str | Path,
    config: Mapping[str, Any],
    run_id: int,
    worklists: Sequence[str | Path] | None = None,
    source: str = "reference",
    selected_by: str = "reference_set",
) -> ReferenceLoadReport:
    """
    เพิ่มสารอ้างอิงเข้าตาราง molecules และ structures คืนรายงาน

    สารที่มีอยู่แล้วในฐานข้อมูล (เช่นซอราเฟนิบซึ่งอยู่ทั้งในไลบรารีและชุดอ้างอิง)
    จะถูกนับว่า "มีอยู่แล้ว" และ **ไม่เขียนทับป้าย source เดิม**
    ถ้าเขียนทับ โมเลกุลนั้นจะหลุดออกจากผลการจัดอันดับ ทั้งที่เป็นตัวที่เราสนใจที่สุด
    """
    from .standardize import StandardizationError, standardize_smiles

    report = ReferenceLoadReport(source_csv=str(csv_path))
    pairs = read_reference_csv(csv_path)
    report.rows_read = len(pairs)

    seen_inchikeys: set[str] = set()
    structure_by_ligand: dict[str, int] = {}
    for lig_id, smiles in pairs:
        try:
            std = standardize_smiles(smiles, config)
        except (StandardizationError, ValueError):
            report.unreadable.append(lig_id)
            continue

        if std.inchikey in seen_inchikeys:
            report.already_present += 1
            continue
        seen_inchikeys.add(std.inchikey)

        existing = db.conn.execute(
            "SELECT id FROM molecules WHERE inchikey = ?", (std.inchikey,)).fetchone()
        if existing is not None:
            mol_id = int(existing["id"])
            report.already_present += 1
        else:
            mol_id = db.add_molecule(
                smiles=std.smiles, inchikey=std.inchikey,
                source=source, run_id=run_id)
            report.loaded += 1

        structure_by_ligand[lig_id] = db.add_structure(
            molecule_id=mol_id, protonation_state=SINGLE_FORM_STATE,
            smiles=std.smiles, inchikey=std.inchikey)

    if worklists:
        _enqueue_from_worklists(
            db, worklists, structure_by_ligand, config, report,
            selected_by=selected_by)

    return report


def _enqueue_from_worklists(
    db,
    worklists: Sequence[str | Path],
    structure_by_ligand: Mapping[str, int],
    config: Mapping[str, Any],
    report: ReferenceLoadReport,
    selected_by: str = "reference_set",
) -> None:
    """
    สร้างคิวงานโดยจับคู่สารอ้างอิงกับ receptor ของเป้าหมายตัวเองเท่านั้น

    ไม่ใช้ enqueue_all เพราะคำสั่งนั้นจับทุกโครงสร้างคูณทุก receptor
    ซึ่งจะสร้างงานที่เอาผลไปใช้ไม่ได้จำนวนมาก (สารอ้างอิงของ C-RAF
    คูณกับ VEGFR2 และในทางกลับกัน)
    """
    from .worker import register_receptors

    pairs: list[tuple[str, str]] = []
    for wl in worklists:
        pairs.extend(read_worklist(wl))

    receptor_ids = register_receptors(db, [rec for _lig, rec in pairs], config)

    dcfg = config["docking"]
    vina_version = str(dcfg.get("vina_version", "1.2.7"))
    for lig_id, receptor in pairs:
        structure_id = structure_by_ligand.get(lig_id)
        if structure_id is None:
            continue              # สารที่ปรับมาตรฐานไม่ได้ รายงานไว้แล้วข้างบน
        _job_id, created = db.enqueue_job(
            structure_id=structure_id,
            receptor_id=receptor_ids[receptor],
            exhaustiveness=int(dcfg["exhaustiveness"]),
            seed=int(dcfg["seed"]),
            vina_version=vina_version,
            al_round=0,
            selected_by=selected_by,
        )
        report.jobs_created += int(created)
        report.jobs_already_present += int(not created)


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="นำชุดสารอ้างอิงจาก reference-set เข้าฐานข้อมูลเพื่อรอ dock")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--ligands", default="data/processed/reference_ligands.csv",
                    help="ไฟล์รายชื่อสารอ้างอิงที่ reference-set สร้างไว้")
    ap.add_argument("--worklists", nargs="+",
                    default=["worklists/reference_craf.csv",
                             "worklists/reference_vegfr2.csv"],
                    help="worklist ที่บอกว่าสารแต่ละตัวเป็นสารอ้างอิงของเป้าหมายไหน")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    run_id = db.start_run(
        command="load-reference {}".format(args.ligands),
        notes="นำชุดสารอ้างอิงเข้าฐานข้อมูล ติดป้าย source='reference' "
              "และใช้รูปมาตรฐานเดียวต่อโมเลกุลเหมือนไลบรารี")

    report = load_reference_ligands(db, args.ligands, config=config, run_id=run_id,
                                    worklists=args.worklists)
    db.finish_run(run_id)

    print("=" * 70)
    print(report.summary())
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
