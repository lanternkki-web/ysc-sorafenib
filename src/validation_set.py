# -*- coding: utf-8 -*-
"""
validation_set.py — ชุดตรวจสมมติฐานจากฤทธิ์ที่วัดจริง

ปัญหาที่ไฟล์นี้แก้
---------------------------------------------------------------------------
ตอนที่ 9 เทียบวิธีต่าง ๆ ด้วยเกณฑ์ "ผ่านเกณฑ์เทียบซอราเฟนิบ" ซึ่งเป็นเกณฑ์
ที่**นิยามโดยวิธีของเราเอง** วิธีของเราจึงชนะโดยอัตโนมัติ ไม่ว่าจะดีจริงหรือไม่

การจะตอบว่าดีจริงไหม ต้องมีเกณฑ์ที่มาจากข้างนอก — ซึ่งก็คือ **ฤทธิ์ IC50
ที่วัดจริงในห้องปฏิบัติการ** และบันทึกไว้ใน ChEMBL

ชุดนี้คืออะไร
---------------------------------------------------------------------------
สารที่มีค่า IC50 วัดจริง **ทั้ง C-RAF และ VEGFR2** (ไฟล์ overlap ของตอนที่ 4)
สารกลุ่มนี้มีค่า `delta_pIC50 = pIC50(C-RAF) - pIC50(VEGFR2)` ซึ่งก็คือ
"ความเลือกจำเพาะที่วัดได้จริง" — สูง = เลือกจำเพาะ C-RAF มากกว่า

สมมติฐาน 3.1 ของโครงงานคือ **RSPI ที่เราคำนวณจาก docking ต้องสัมพันธ์
ทางบวกกับ delta_pIC50 ที่วัดจริง** ถ้าไม่สัมพันธ์ ก็แปลว่าการจัดอันดับ
ทั้งหมดไม่ได้สะท้อนความจริงทางชีวภาพ ซึ่งต้องรายงานตามตรง

🔴 ทำไมต้องแยก source เป็น 'validation'
---------------------------------------------------------------------------
สารกลุ่มนี้ต้อง **ไม่อยู่ในสองกลุ่มนี้**:

1. **ไม่ใช่สารอ้างอิง** — ถ้าปนเข้าไปในชุดที่ใช้สร้างสเกลเปอร์เซ็นไทล์
   เราจะเอาสารชุดเดียวกันมาสร้างสเกลแล้ววัดตัวมันเอง ผลจะดูดีเกินจริง

2. **ไม่ใช่ผู้สมัคร** — สารพวกนี้เป็นยาที่มีอยู่แล้ว ไม่ใช่อนุพันธ์ที่เราสร้าง
   ถ้าปนเข้าไปในตารางอันดับ จะกลายเป็นว่าเรา "ค้นพบ" ยาที่คนอื่นค้นพบแล้ว

จึงติดป้าย source = 'validation' และ rank_results ตัดออกจากทั้งสองทาง

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli validation-set          # เตรียมและสร้างคิวงาน
    python -m src.cli dock                    # ~86 งาน ไม่กี่นาที
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

# ป้ายที่ใช้แยกสารกลุ่มนี้ออกจากสารอ้างอิงและผู้สมัคร
VALIDATION_SOURCE = "validation"

# 🔴 a = C-RAF (RAF1) และ b = VEGFR2 (KDR) ตามลำดับที่ etl_chembl เรียก
# overlap_sets(results["RAF1"], results["KDR"]) — ถ้าสลับกัน เครื่องหมายของ
# delta จะกลับทิศ แล้วผลสหสัมพันธ์จะกลายเป็นลบทั้งที่ควรเป็นบวก
COLUMN_CRAF = "pIC50_a"
COLUMN_VEGFR2 = "pIC50_b"

DEFAULT_OVERLAP = "data/processed/chembl/overlap_craf_vegfr2.csv"

VALIDATION_FIELDS = [
    "ligand_id", "inchikey", "smiles", "molecule_chembl_id",
    "pIC50_craf", "pIC50_vegfr2", "delta_pIC50", "strict",
    "input_smiles",
]


@dataclass
class ValidationReport:
    n_rows: int = 0
    n_standardized: int = 0
    n_strict: int = 0
    dropped: list[str] = field(default_factory=list)
    receptors: list[str] = field(default_factory=list)
    jobs_created: int = 0
    jobs_already_present: int = 0
    written: list[str] = field(default_factory=list)


def read_overlap(path: str | Path) -> list[dict[str, Any]]:
    """อ่านไฟล์สารที่มี IC50 ทั้งสองเป้าหมาย ที่ตอนที่ 4 สร้างไว้"""
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบไฟล์ {}\n"
            "  ไฟล์นี้สร้างจาก: python -m src.cli etl-chembl\n"
            "  (ต้องดึงทั้ง RAF1 และ KDR ถึงจะมีไฟล์นี้)".format(p))

    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SetupError("ไฟล์ {} ว่าง — ไม่มีสารที่มีข้อมูลทั้งสองเป้าหมาย".format(p))

    missing = [c for c in (COLUMN_CRAF, COLUMN_VEGFR2, "canonical_smiles")
               if c not in rows[0]]
    if missing:
        raise SetupError(
            "ไฟล์ {} ขาดคอลัมน์ {}\n  คอลัมน์ที่มี: {}"
            .format(p, ", ".join(missing), ", ".join(rows[0].keys())))
    return rows


def prepare_rows(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    ปรับมาตรฐานด้วยชุดเดียวกับไลบรารี แล้วคืน (แถวที่ใช้ได้, ที่ตกไป)

    🔴 ต้องใช้ InChIKey หลังปรับมาตรฐานของเราเอง ไม่ใช่ของ ChEMBL
    เพราะคะแนน docking ในฐานข้อมูลผูกกับโมเลกุลที่ผ่านการปรับมาตรฐานแล้ว
    ถ้าใช้คีย์ของ ChEMBL ตรง ๆ จะจับคู่กับคะแนนไม่ได้ และตอนที่ 10
    จะได้ชุดว่างเปล่าโดยไม่มีข้อความผิดพลาดอะไรเลย
    """
    from .standardize import StandardizationError, standardize_smiles

    out: list[dict[str, Any]] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for i, r in enumerate(rows):
        raw = (r.get("canonical_smiles") or "").strip()
        chembl_id = (r.get("molecule_chembl_id") or "").strip()
        try:
            std = standardize_smiles(raw, config)
        except (StandardizationError, ValueError) as exc:
            dropped.append("{}: {}".format(chembl_id or i, exc))
            continue
        if std.inchikey in seen:
            continue
        seen.add(std.inchikey)

        try:
            craf = float(r[COLUMN_CRAF])
            vegfr2 = float(r[COLUMN_VEGFR2])
        except (TypeError, ValueError):
            dropped.append("{}: ค่า pIC50 อ่านไม่ได้".format(chembl_id or i))
            continue

        out.append({
            "ligand_id": "VAL_{}".format(chembl_id or "{:04d}".format(i)),
            "inchikey": std.inchikey,
            "smiles": std.smiles,
            "input_smiles": raw,
            "molecule_chembl_id": chembl_id,
            "pIC50_craf": craf,
            "pIC50_vegfr2": vegfr2,
            # คำนวณใหม่จากค่าดิบ ไม่อ่านคอลัมน์ delta ของไฟล์ต้นทาง
            # เพื่อให้ทิศของเครื่องหมายมาจากที่เดียว ตรวจสอบได้ที่เดียว
            "delta_pIC50": craf - vegfr2,
            "strict": str(r.get("strict", "")).strip().lower() in ("true", "1"),
        })
    out.sort(key=lambda r: -r["delta_pIC50"])
    return out, dropped


# เป้าหมายที่โครงงานนี้จัดอันดับจริง
# 🔴 B-RAF มี receptor อยู่ใน config ด้วย แต่ไม่ได้อยู่ในวัตถุประสงค์ทั้งสอง
# ถ้าไม่กรองออก จะสร้างงาน docking เพิ่มอีก 48 งานที่ไม่มีใครเอาผลไปใช้
RANKED_TARGETS = ("CRAF", "VEGFR2")


def usable_receptors(
    config: Mapping[str, Any],
    sets: Sequence[int],
    targets: Sequence[str] = RANKED_TARGETS,
) -> list[tuple[str, str]]:
    """
    คืน (ชื่อ receptor, เป้าหมาย) ของชุดที่ขอ เฉพาะตัวที่ใช้ dock ได้จริง
    และเฉพาะเป้าหมายที่ใช้จัดอันดับ

    ใช้เกณฑ์ความพร้อมเดียวกับ reference-set เพื่อไม่ให้สร้างงานที่จะล้มเหลวแน่ ๆ
    """
    from .reference_set import receptor_not_ready

    wanted = {t.upper() for t in targets}
    out: list[tuple[str, str]] = []
    for name, rec in (config.get("receptors") or {}).items():
        if int(rec.get("set", 0)) not in sets:
            continue
        if str(rec.get("target", "")).upper() not in wanted:
            continue
        if receptor_not_ready(name, rec):
            continue
        out.append((name, str(rec.get("target", ""))))
    return out


def write_ligand_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """ไฟล์ ligand_id + smiles ที่ load_reference_ligands อ่านได้"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=VALIDATION_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in VALIDATION_FIELDS})
    return p


def write_worklist(
    rows: Sequence[Mapping[str, Any]], receptor: str, path: str | Path
) -> Path:
    """
    worklist ที่จับสารทุกตัวเข้ากับ receptor หนึ่งตัว

    ต่างจากชุดอ้างอิงตรงที่สารกลุ่มนี้ต้อง dock **ทุกเป้าหมาย** เพราะต้องใช้
    คะแนนทั้งสองด้านมาคำนวณ RSPI แล้วเทียบกับ delta_pIC50 ที่วัดจริง
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "receptor"])
        for r in rows:
            w.writerow([r["ligand_id"], receptor])
    return p


def format_report(report: ValidationReport) -> str:
    lines = ["=" * 70,
             "ชุดตรวจสมมติฐาน — สารที่มีฤทธิ์วัดจริงทั้งสองเป้าหมาย",
             "=" * 70, "",
             "  {:<46}{:>8,}".format("อ่านจากไฟล์", report.n_rows),
             "  {:<46}{:>8,}".format("ปรับมาตรฐานผ่าน", report.n_standardized)]
    if report.dropped:
        lines.append("  {:<46}{:>8,}".format("ตกไป", len(report.dropped)))
    lines += [
        "  {:<46}{:>8,}".format("ข้อมูลไม่ขัดกันเอง (strict)", report.n_strict),
        "",
        "  {:<46}{:>8}".format("receptor ที่จะ dock", ", ".join(report.receptors)),
        "  {:<46}{:>8,}".format("งาน docking ที่สร้างใหม่", report.jobs_created),
        "  {:<46}{:>8,}".format("งานที่มีอยู่แล้ว", report.jobs_already_present),
    ]
    if report.n_strict < 20:
        lines += [
            "",
            "⚠️  สารที่ข้อมูลไม่ขัดกันเองมี {} ตัว ซึ่งน้อย".format(report.n_strict),
            "   ค่าสหสัมพันธ์จากกลุ่มเล็กขนาดนี้จะมีช่วงความเชื่อมั่นกว้างมาก",
            "   ต้องรายงานช่วงความเชื่อมั่นเสมอ ห้ามรายงานแต่ค่า rho เดี่ยว ๆ",
        ]
    lines.append("=" * 70)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .reference_db import load_reference_ligands

    ap = argparse.ArgumentParser(
        prog="python -m src.cli validation-set",
        description="เตรียมชุดตรวจสมมติฐานจากสารที่มี IC50 วัดจริงทั้งสองเป้าหมาย")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--overlap", default=DEFAULT_OVERLAP)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--worklist-dir", default="worklists")
    ap.add_argument("--sets", type=int, nargs="+", default=[1],
                    help="ชุดโครงสร้างที่จะ dock (เช่น --sets 1 2)")
    ap.add_argument("--targets", nargs="+", default=list(RANKED_TARGETS),
                    help="เป้าหมายที่จะ dock (ค่าเริ่มต้น CRAF VEGFR2)")
    ap.add_argument("--strict-only", action="store_true",
                    help="ใช้เฉพาะสารที่ข้อมูลจาก assay ต่าง ๆ ไม่ขัดกันเอง")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    try:
        raw = read_overlap(args.overlap)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1

    rows, dropped = prepare_rows(raw, config)
    report = ValidationReport(
        n_rows=len(raw), n_standardized=len(rows), dropped=dropped,
        n_strict=sum(1 for r in rows if r["strict"]))

    if args.strict_only:
        rows = [r for r in rows if r["strict"]]
    if not rows:
        print("ไม่มีสารที่ใช้ได้เลยหลังการคัดกรอง", file=sys.stderr)
        return 1

    receptors = usable_receptors(config, args.sets, args.targets)
    if not receptors:
        print("ไม่มี receptor ที่ใช้ได้ในชุด {}".format(args.sets), file=sys.stderr)
        return 1
    report.receptors = [name for name, _t in receptors]

    out_dir, wl_dir = Path(args.out_dir), Path(args.worklist_dir)
    lig_csv = write_ligand_csv(rows, out_dir / "validation_set.csv")
    worklists = [write_worklist(rows, name,
                                wl_dir / "validation_{}.csv".format(name))
                 for name, _t in receptors]
    report.written = [str(lig_csv)] + [str(w) for w in worklists]

    db = Database(config["paths"]["database"], config=config)
    try:
        run_id = db.start_run(command="validation-set {}".format(args.overlap))
        load_report = load_reference_ligands(
            db, lig_csv, config, run_id, worklists=worklists,
            source=VALIDATION_SOURCE, selected_by="validation_set")
        db.finish_run(run_id)
    finally:
        db.close()

    report.jobs_created = load_report.jobs_created
    report.jobs_already_present = load_report.jobs_already_present

    print(format_report(report))
    print()
    print("ไฟล์ที่เขียน")
    for path in report.written:
        print("  {}".format(path))
    print()
    print("ขั้นต่อไป: python -m src.cli dock")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
