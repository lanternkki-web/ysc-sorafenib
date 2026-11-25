# -*- coding: utf-8 -*-
"""
add_parent.py — เติมซอราเฟนิบ (สารตั้งต้น) เข้าไลบรารีเพื่อใช้เป็นจุดอ้างอิง

ช่องว่างที่คำสั่งนี้ปิด
---------------------------------------------------------------------------
ไลบรารีที่สร้างด้วย CReM มีแต่ **อนุพันธ์** ที่ดัดแปลงมาจากซอราเฟนิบ
แต่ไม่มีตัวซอราเฟนิบเองอยู่ด้วย

เป็นช่องว่างที่มองข้ามได้ง่ายมาก เพราะทุกอย่างดูครบถ้วนดี — ไลบรารี 3,322 ตัว
ถูก dock ครบ มีคะแนนครบ — จนกระทั่งถึงขั้นจัดอันดับแล้วถึงจะรู้ว่า
**ไม่มีอะไรให้เทียบ**

เกณฑ์ทั้งหมดของโครงงานวัดเทียบกับซอราเฟนิบ
    percentile_CRAF   >= ของซอราเฟนิบ   (จับ C-RAF ไม่แย่กว่าเดิม)
    percentile_VEGFR2 <  ของซอราเฟนิบ   (จับ VEGFR2 อ่อนลงจริง)

ถ้าไม่มีคะแนน docking ของซอราเฟนิบเอง ก็ตัดสินไม่ได้ว่าใคร "ดีกว่า"
ทั้งที่ dock ไปแล้วเกือบแปดพันงาน

🔴 ทำไมติดป้าย reference_ligand ไม่ใช่ reference
---------------------------------------------------------------------------
คำว่า reference ในโครงงานนี้มีสองความหมายที่ต่างกันสิ้นเชิง

    source='reference'         สารจาก ChEMBL ที่ใช้ "นิยามสเกล" เปอร์เซ็นไทล์
                               ไม่ใช่ผู้สมัคร ต้องไม่โผล่ในอันดับผลลัพธ์

    source='reference_ligand'  ซอราเฟนิบ — เป็น "ผู้ถูกเทียบ" ที่ต้องอยู่
                               ในกลุ่มผู้สมัคร เพราะเกณฑ์วัดจากตำแหน่งของมัน

ถ้าติดป้ายผิดเป็น 'reference' ซอราเฟนิบจะถูกตัดออกจากกลุ่มผู้สมัคร
แล้วขั้นจัดอันดับจะหาจุดอ้างอิงไม่เจอ — อาการเดียวกับตอนที่ยังไม่ได้เติมเลย

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli add-parent     # เติมและสร้างคิวงาน 2 งาน
    python -m src.cli dock           # dock สองงานนั้น (ไม่กี่นาที)
    python -m src.cli rank           # จัดอันดับได้แล้ว
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# ป้ายของสารตั้งต้น — ต้องต่างจาก 'reference' ของชุดสารอ้างอิง ChEMBL
PARENT_SOURCE = "reference_ligand"

# เป้าหมายที่ใช้จัดอันดับ ตามที่ config.ranking.objectives กำหนด
# BRAF อยู่ใน config ด้วยแต่การจัดอันดับไม่ได้ใช้ จึงไม่สร้างงานให้
RANKING_TARGETS = ("CRAF", "VEGFR2")


@dataclass
class AddParentReport:
    name: str = ""
    inchikey: str = ""
    molecule_id: int = -1
    added: bool = False
    already_present: bool = False
    jobs_created: int = 0
    jobs_already_present: int = 0
    receptors: list[str] = None            # type: ignore[assignment]

    def summary(self) -> str:
        lines = ["เติมสารตั้งต้นเข้าไลบรารี", ""]
        lines += [
            "  {:<34} {}".format("ชื่อ", self.name),
            "  {:<34} {}".format("InChIKey", self.inchikey),
            "  {:<34} {}".format(
                "สถานะ", "เพิ่มใหม่" if self.added else "มีอยู่แล้ว ไม่ได้เพิ่มซ้ำ"),
            "  {:<34} {}".format("ติดป้าย source", PARENT_SOURCE),
            "",
            "  {:<34} {}".format("receptor ที่สร้างคิวงาน", ", ".join(self.receptors or [])),
            "  {:<34} {:>4}".format("งานที่สร้างใหม่", self.jobs_created),
            "  {:<34} {:>4}".format("งานที่มีอยู่แล้ว", self.jobs_already_present),
        ]
        if self.jobs_created:
            lines += [
                "",
                "ขั้นต่อไป: python -m src.cli dock    (อีกไม่กี่นาทีก็เสร็จ)",
                "แล้วจึง:   python -m src.cli rank",
            ]
        return "\n".join(lines)


def add_parent_ligand(
    db,
    config: Mapping[str, Any],
    run_id: int,
) -> AddParentReport:
    """
    เติมสารตั้งต้นจาก config.chemistry.reference_ligand แล้วสร้างคิวงานให้

    ปรับมาตรฐานด้วยกระบวนการชุดเดียวกับไลบรารี เพื่อให้ InChIKey ตรงกับ
    ที่ขั้นจัดอันดับใช้ค้นหา ถ้าปรับคนละแบบจะหาไม่เจอทั้งที่อยู่ในฐานข้อมูลแล้ว
    """
    from .standardize import standardize_smiles
    from .worker import register_receptors

    ref = config["chemistry"]["reference_ligand"]
    std = standardize_smiles(ref["smiles"], config)

    report = AddParentReport(name=str(ref.get("name", "")), inchikey=std.inchikey)

    existing = db.conn.execute(
        "SELECT id FROM molecules WHERE inchikey = ?", (std.inchikey,)).fetchone()
    if existing is not None:
        report.molecule_id = int(existing["id"])
        report.already_present = True
    else:
        report.molecule_id = db.add_molecule(
            smiles=std.smiles, inchikey=std.inchikey,
            source=PARENT_SOURCE, run_id=run_id)
        report.added = True

    structure_id = db.add_structure(
        molecule_id=report.molecule_id, protonation_state="single_standard_form",
        smiles=std.smiles, inchikey=std.inchikey)

    names = [
        name for name, rec in (config.get("receptors") or {}).items()
        if rec.get("target") in RANKING_TARGETS
        and int(rec.get("set", 0)) == 1
        and rec.get("center") is not None
    ]
    report.receptors = sorted(names)
    receptor_ids = register_receptors(db, names, config)

    dcfg = config["docking"]
    for name in report.receptors:
        _job_id, created = db.enqueue_job(
            structure_id=structure_id,
            receptor_id=receptor_ids[name],
            exhaustiveness=int(dcfg["exhaustiveness"]),
            seed=int(dcfg["seed"]),
            vina_version=str(dcfg.get("vina_version", "1.2.7")),
            al_round=0,
            selected_by="parent_ligand",
        )
        report.jobs_created += int(created)
        report.jobs_already_present += int(not created)

    return report


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="เติมซอราเฟนิบเข้าไลบรารี เพื่อใช้เป็นจุดอ้างอิงของเกณฑ์")
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    run_id = db.start_run(
        command="add-parent",
        notes="เติมสารตั้งต้นจาก config.chemistry.reference_ligand "
              "ติดป้าย source={} เพื่อให้อยู่ในกลุ่มผู้สมัคร".format(PARENT_SOURCE))

    report = add_parent_ligand(db, config, run_id)
    db.finish_run(run_id)

    print("=" * 70)
    print(report.summary())
    print("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
