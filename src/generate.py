# -*- coding: utf-8 -*-
"""
generate.py — ตอนที่ 1: สร้างไลบรารีอนุพันธ์ซอราเฟนิบ หรือนำเข้าไลบรารีที่สร้างไว้แล้ว

มีสองโหมด
---------------------------------------------------------------------------
  crem   สร้างใหม่ด้วย CReM  (ต้องมีไฟล์ chembl33_sa2_f5.db บนเครื่อง)
  import นำเข้าจาก library_filtered.csv ที่สร้างไว้แล้ว

ทำไมต้องมีโหมด import
---------------------------------------------------------------------------
ทีมสร้างไลบรารีไว้แล้ว 3,864 โมเลกุล (ผ่านกรองเหลือ 3,322) ด้วย
legacy/generate_library.py และกำลังจะส่งข้อมูลให้ผู้เชี่ยวชาญ
การสร้างใหม่แล้วได้ชุดที่ต่างออกไปจะทำให้ตัวเลขที่รายงานไว้ใช้ไม่ได้

โหมด import จึงนำของเดิมเข้าฐานข้อมูลตรง ๆ พร้อม "ตรวจสอบซ้ำ" ว่าโมดูลใหม่
ให้ผลตรงกับของเดิมจริง ส่วนโหมด crem มีไว้เพื่อพิสูจน์ว่าโค้ดใน repo
สร้างไลบรารีนั้นขึ้นมาได้จริง ซึ่งเป็นสิ่งที่กรรมการจะตรวจ

ใช้:
    # ดูว่าแกนครอบคลุมอะตอมไหนบ้าง (ไม่สร้างจริง)
    python -m src.generate --mode crem --dry-run

    # สร้างใหม่ด้วย CReM
    python -m src.generate --mode crem

    # นำเข้าไลบรารีเดิม
    python -m src.generate --mode import --csv ligands/library_filtered.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rdkit import Chem, RDLogger

from .db import Database, canonical_json, load_config
from .filters import apply_filters, reference_fingerprint, scaffold_atom_indices
from .funnel import Funnel, funnel_from_counts
from .standardize import (
    StandardizationError,
    enumerate_protonation_states,
    standardize_smiles,
)

RDLogger.DisableLog("rdApp.*")


# ===========================================================================
# แกนและตำแหน่งที่ดัดแปลงได้
# ===========================================================================

def scaffold_and_replace_ids(config: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """
    หาว่าอะตอมไหนของซอราเฟนิบเป็นแกนที่ต้องล็อก และอะตอมไหนดัดแปลงได้

    CReM รับ replace_ids = รายการอะตอมที่ "อนุญาตให้แทนที่"
    เราจึงส่งอะตอมทั้งหมดลบด้วยอะตอมของแกนเข้าไป
    ผลคือ CReM จะไม่แตะแกน diaryl urea เลย ซึ่งเป็นเงื่อนไขหลักของโครงงาน
    (แกนนี้คือส่วนที่ทำให้ซอราเฟนิบจับกับ kinase แบบ type II ในสภาวะ DFG-out ได้)
    """
    parent_smiles = config["chemistry"]["reference_ligand"]["smiles"]
    parent = Chem.MolFromSmiles(parent_smiles)
    if parent is None:                                     # pragma: no cover
        raise ValueError("SMILES ของสารอ้างอิงใน config ผิด")

    scaffold_ids = list(scaffold_atom_indices(parent, config))
    if not scaffold_ids:
        raise ValueError(
            "หาแกน diaryl urea ในซอราเฟนิบไม่เจอ — ตรวจ SMARTS ใน config"
        )

    expected = int(config["chemistry"]["scaffold"]["expected_atoms"])
    if len(scaffold_ids) != expected:
        raise ValueError(
            "แกนควรมี {} อะตอม แต่หาเจอ {} อะตอม — SMARTS อาจไม่ตรงกับที่ออกแบบไว้"
            .format(expected, len(scaffold_ids))
        )

    all_ids = set(range(parent.GetNumAtoms()))
    replace_ids = sorted(all_ids - set(scaffold_ids))
    return scaffold_ids, replace_ids


def describe_scaffold(config: Mapping[str, Any]) -> str:
    """สรุปให้อ่านว่าแกนคืออะไร ดัดแปลงตรงไหนได้ (ใช้ตอน --dry-run)"""
    parent_smiles = config["chemistry"]["reference_ligand"]["smiles"]
    parent = Chem.MolFromSmiles(parent_smiles)
    scaffold_ids, replace_ids = scaffold_and_replace_ids(config)

    symbols = ", ".join(
        "{}{}".format(parent.GetAtomWithIdx(i).GetSymbol(), i) for i in replace_ids
    )
    return "\n".join([
        "โมเลกุลตั้งต้น : ซอราเฟนิบ ({} อะตอมหนัก)".format(parent.GetNumHeavyAtoms()),
        "แกนที่คงไว้    : diaryl urea — {} อะตอม".format(len(scaffold_ids)),
        "               SMARTS: {}".format(config["chemistry"]["scaffold"]["smarts"]),
        "               อะตอม: {}".format(scaffold_ids),
        "ดัดแปลงได้     : {} อะตอม".format(len(replace_ids)),
        "               {}".format(symbols),
    ])


# ===========================================================================
# โหมด crem — สร้างใหม่
# ===========================================================================

def generate_with_crem(
    config: Mapping[str, Any],
    crem_db: str | Path | None = None,
    max_replacements: int | None = None,
    ncores: int | None = None,
) -> list[str]:
    """
    เรียก CReM สร้างอนุพันธ์จากซอราเฟนิบ

    พารามิเตอร์ทั้งหมดมาจาก config เพื่อให้ทำซ้ำได้ และตรงกับที่
    legacy/generate_library.py ใช้สร้างไลบรารีเดิม

    n_iterations = 1 หมายถึงดัดแปลงจากซอราเฟนิบโดยตรงรอบเดียว
    ถ้ามากกว่านั้น CReM จะเอาผลรอบก่อนมาดัดแปลงต่อ ทำให้โมเลกุลห่างจากต้นแบบ
    ไปเรื่อย ๆ และจำนวนบานปลายจนควบคุมขอบเขต chemical space ไม่ได้
    """
    from crem.crem import mutate_mol

    gcfg = config["generation"]
    db_path = Path(crem_db if crem_db is not None else gcfg["crem_db"])
    if not db_path.exists():
        raise FileNotFoundError(
            "ไม่พบฐานข้อมูลชิ้นส่วนของ CReM: {}\n"
            "ไฟล์นี้ใหญ่หลายร้อย MB จึงไม่ได้เก็บใน repo "
            "ต้องมีอยู่บนเครื่องที่รันเท่านั้น".format(db_path)
        )

    parent = Chem.MolFromSmiles(config["chemistry"]["reference_ligand"]["smiles"])
    _, replace_ids = scaffold_and_replace_ids(config)

    n_iter = int(gcfg.get("n_iterations", 1))
    if n_iter != 1:                                        # pragma: no cover
        raise NotImplementedError(
            "รองรับเฉพาะ n_iterations = 1 ตามที่ข้อเสนอโครงงานกำหนด"
        )

    smiles = list(mutate_mol(
        parent,
        db_name=str(db_path),
        radius=int(gcfg["radius"]),
        min_inc=int(gcfg["min_inc"]),
        max_inc=int(gcfg["max_inc"]),
        replace_ids=replace_ids,
        max_replacements=int(
            max_replacements if max_replacements is not None
            else gcfg["max_replacements"]
        ),
        ncores=int(ncores if ncores is not None else gcfg["ncores"]),
        seed=int(gcfg["seed"]),
    ))
    return smiles


# ===========================================================================
# โหมด import — นำเข้าของเดิม
# ===========================================================================

def read_library_csv(path: str | Path) -> list[dict[str, str]]:
    """
    อ่าน library_filtered.csv ที่สร้างไว้แล้ว

    รองรับทั้งไฟล์ที่มีและไม่มี BOM (utf-8-sig อ่านได้ทั้งสองแบบ)
    เพราะไฟล์เดิมเขียนด้วย pandas ส่วนไฟล์ใหม่ของเราเขียนแบบมี BOM ให้ Excel อ่านไทยออก
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("ไม่พบไฟล์ไลบรารี: {}".format(path))
    with io.open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("ไฟล์ {} ไม่มีข้อมูล".format(path))
    if "smiles" not in rows[0]:
        raise ValueError(
            "ไฟล์ {} ไม่มีคอลัมน์ 'smiles' (มี: {})".format(path, list(rows[0]))
        )
    return rows


# ===========================================================================
# ขั้นตอนร่วมของทั้งสองโหมด
# ===========================================================================

@dataclass
class LibraryResult:
    """ผลการสร้าง/นำเข้าไลบรารีหนึ่งครั้ง"""
    funnel: Funnel
    kept: list[dict[str, Any]] = field(default_factory=list)
    annotated: list[dict[str, Any]] = field(default_factory=list)
    reject_reasons: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_scaffolds(self) -> int:
        return len({r["murcko_scaffold"] for r in self.kept})


def build_library(
    smiles_list: Sequence[str],
    config: Mapping[str, Any],
    source_label: str = "สร้างได้",
    expected_smiles: Mapping[str, str] | None = None,
) -> LibraryResult:
    """
    ขั้นตอนการคัดกรองร่วม — เรียงตามข้อเสนอโครงงานตอนที่ 1 ข้อ 3 ถึง 5

      1. อ่าน SMILES
      2. ปรับมาตรฐาน (tautomer, เกลือ, ประจุ, valence)
      3. ตรวจว่าแกน diaryl urea ยังอยู่      <- ขั้นตรวจสอบคุณภาพ
      4. กันซ้ำด้วย InChIKey
      5. Lipinski (ผิดได้ไม่เกิน 1 ข้อ) -> PAINS -> Brenk

    ลำดับนี้ตรงกับ legacy/generate_library.py ทุกขั้น เพื่อให้ attrition table
    ที่ได้เทียบกับของเดิมได้ตรง ๆ

    expected_smiles (ถ้าส่งมา) ใช้ตรวจว่าการปรับมาตรฐานของโมดูลใหม่ให้ผลตรงกับ
    ค่าที่บันทึกไว้ในไฟล์เดิมหรือไม่ — ถ้าต่าง จะเตือน ไม่ใช่เงียบ ๆ ปล่อยผ่าน
    """
    ref_fp = reference_fingerprint(config)
    max_viol = int(config["filters"]["lipinski"]["max_violations"])

    annotated: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    warnings: list[str] = []
    n_badparse = n_badstd = n_noscaffold = n_dup = 0

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_badparse += 1
            continue

        try:
            std = standardize_smiles(smi, config)
        except StandardizationError:
            n_badstd += 1
            continue

        mol = Chem.MolFromSmiles(std.smiles)
        result = apply_filters(mol, config, ref_fp=ref_fp)

        # ขั้นตรวจสอบคุณภาพ: แกนต้องรอดจากการปรับมาตรฐาน
        from .filters import has_scaffold
        if not has_scaffold(mol, config):
            n_noscaffold += 1
            continue

        if std.inchikey in seen:
            n_dup += 1
            continue
        seen[std.inchikey] = std.smiles

        if expected_smiles is not None:
            want = expected_smiles.get(smi)
            if want is not None and want != std.smiles:
                warnings.append(
                    "SMILES หลังปรับมาตรฐานต่างจากไฟล์เดิม: {} -> ใหม่ {} / เดิม {}"
                    .format(smi, std.smiles, want)
                )

        p = result.properties
        annotated.append({
            "ligand_id": "",
            "smiles": std.smiles,
            "inchikey": std.inchikey,
            "input_smiles": smi,
            "MW": round(p.mw, 2),
            "cLogP": round(p.clogp, 2),
            "HBD": p.hbd,
            "HBA": p.hba,
            "TPSA": round(p.tpsa, 2),
            "RotB": p.n_rotatable,
            "QED": round(p.qed, 4),
            "SA_score": round(p.sa_score, 3),
            "tanimoto_to_sorafenib": round(p.tanimoto_to_reference, 4),
            "tanimoto_band": p.tanimoto_band,
            "lipinski_violations": len(result.lipinski_violations),
            "lipinski_detail": "|".join(result.lipinski_violations),
            "PAINS": bool(result.pains_alerts),
            "PAINS_detail": "|".join(result.pains_alerts),
            "Brenk": bool(result.brenk_alerts),
            "Brenk_detail": "|".join(result.brenk_alerts),
            "murcko_scaffold": p.murcko_scaffold,
            "passed": result.passed,
            "reject_reason": result.reject_reason or "",
        })

    n_in = len(smiles_list)
    n_parsed = n_in - n_badparse
    n_std = n_parsed - n_badstd
    n_scaffold = n_std - n_noscaffold
    n_unique = len(annotated)

    # คัดกรองตามลำดับเดียวกับโค้ดเดิม: Lipinski -> PAINS -> Brenk
    after_lipinski = [r for r in annotated if r["lipinski_violations"] <= max_viol]
    after_pains = [r for r in after_lipinski if not r["PAINS"]]
    kept = [r for r in after_pains if not r["Brenk"]]

    gcfg = config["generation"]
    prefix = gcfg["ligand_id_prefix"]
    digits = int(gcfg["ligand_id_digits"])
    for i, row in enumerate(kept):
        row["ligand_id"] = "{}{:0{}d}".format(prefix, i + 1, digits)

    funnel = funnel_from_counts("library", [
        (source_label, n_in),
        ("อ่าน SMILES ได้", n_parsed),
        ("ปรับมาตรฐานผ่าน", n_std),
        ("แกน diaryl urea ยังอยู่", n_scaffold),
        ("ไม่ซ้ำ (InChIKey)", n_unique),
        ("Lipinski (ผิดไม่เกิน {} ข้อ)".format(max_viol), len(after_lipinski)),
        ("ไม่ติด PAINS", len(after_pains)),
        ("ไม่ติด Brenk", len(kept)),
    ])

    reasons: dict[str, int] = {}
    for r in annotated:
        if not r["passed"]:
            key = r["reject_reason"].split(":")[0].strip()
            reasons[key] = reasons.get(key, 0) + 1

    return LibraryResult(funnel=funnel, kept=kept, annotated=annotated,
                         reject_reasons=reasons, warnings=warnings)


# ===========================================================================
# เขียนลงฐานข้อมูล
# ===========================================================================

def write_to_database(
    result: LibraryResult,
    config: Mapping[str, Any],
    db: Database,
    run_id: int,
    source: str,
) -> tuple[int, int]:
    """
    เขียนโมเลกุลและ protonation state ทุกรูปลงฐานข้อมูล

    คืน (จำนวนโมเลกุล, จำนวน structure)

    จำนวน structure มักมากกว่าจำนวนโมเลกุล เพราะโมเลกุลที่มีหมู่ซึ่งมี pKa
    ใกล้ 7.4 จะมีได้หลาย protonation state และเราต้อง dock ทุกรูป
    แล้วค่อยใช้คะแนนที่ดีที่สุดเป็นตัวแทน (ข้อเสนอตอนที่ 1 ข้อ 3)

    ห่อทั้งหมดไว้ใน transaction เดียว เพราะการ commit ทีละแถวกับข้อมูลหลักพัน
    จะช้ากว่ามาก และถ้าพังกลางทางจะไม่เหลือข้อมูลค้างครึ่ง ๆ กลาง ๆ
    """
    gen_params = {
        k: v for k, v in config["generation"].items() if k != "outputs"
    }
    n_mol = n_struct = 0

    with db.transaction():
        for row in result.kept:
            mol_id = db.add_molecule(
                smiles=row["smiles"],
                inchikey=row["inchikey"],
                parent_smiles=config["chemistry"]["reference_ligand"]["smiles"],
                generation_params=gen_params,
                source=source,
                run_id=run_id,
            )
            n_mol += 1
            for state in enumerate_protonation_states(row["smiles"], config):
                db.add_structure(
                    molecule_id=mol_id,
                    protonation_state=state.label,
                    smiles=state.smiles,
                    inchikey=state.inchikey,
                    net_charge=state.net_charge,
                )
                n_struct += 1
    return n_mol, n_struct


# ===========================================================================
# เขียนไฟล์ผลลัพธ์
# ===========================================================================

def _write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """เขียน CSV ด้วย utf-8-sig เพื่อให้ Excel บน Windows อ่านภาษาไทยออก"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return path
    with io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_outputs(
    result: LibraryResult,
    config: Mapping[str, Any],
    raw_smiles: Sequence[str] | None = None,
    extra_log: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """เขียนไฟล์ผลลัพธ์ทั้งหมด คืน dict ของ path ที่เขียนไป"""
    out = config["generation"]["outputs"]
    written: dict[str, Path] = {}

    if raw_smiles is not None:
        p = Path(out["raw_csv"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("smiles\n" + "\n".join(raw_smiles), encoding="utf-8")
        written["raw_csv"] = p

    written["annotated_csv"] = _write_csv(out["annotated_csv"], result.annotated)
    written["filtered_csv"] = _write_csv(out["filtered_csv"], result.kept)
    written["funnel_csv"] = result.funnel.write_csv(out["funnel_csv"])

    scaffold_ids, replace_ids = scaffold_and_replace_ids(config)
    log: dict[str, Any] = {
        "date": date.today().isoformat(),
        "parent_smiles": config["chemistry"]["reference_ligand"]["smiles"],
        "scaffold_smarts": config["chemistry"]["scaffold"]["smarts"],
        "scaffold_atom_ids": scaffold_ids,
        "replace_ids": replace_ids,
        "generation": {k: v for k, v in config["generation"].items() if k != "outputs"},
        "standardize": dict(config["standardize"]),
        "filters": {
            "lipinski": dict(config["filters"]["lipinski"]),
            "use_pains": config["filters"]["use_pains"],
            "use_brenk": config["filters"]["use_brenk"],
        },
        "attrition": result.funnel.to_rows(),
        "n_final": result.n_kept,
        "n_scaffolds": result.n_scaffolds,
        "warnings": result.warnings,
    }
    if extra_log:
        log.update(extra_log)

    p = Path(out["log_json"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    written["log_json"] = p
    return written


def summarize(result: LibraryResult) -> str:
    """สรุปผลให้อ่านบนหน้าจอ"""
    lines = [result.funnel.summary_text(), ""]
    if result.kept:
        import statistics as st
        lines.append("คุณสมบัติของชุดที่ผ่าน (มัธยฐาน / ช่วง)")
        lines.append("-" * 62)
        for col in ["MW", "cLogP", "HBD", "HBA", "TPSA", "RotB", "QED", "SA_score"]:
            vals = [float(r[col]) for r in result.kept]
            lines.append("  {:<10} {:>9.2f}   {:.2f} – {:.2f}".format(
                col, st.median(vals), min(vals), max(vals)))
        lines.append("  {:<10} {:>9}".format("scaffold", result.n_scaffolds))
    if result.reject_reasons:
        lines.append("")
        lines.append("เหตุผลที่ถูกตัดออก")
        lines.append("-" * 62)
        for reason, n in sorted(result.reject_reasons.items(), key=lambda x: -x[1]):
            lines.append("  {:<44} {:>7,}".format(reason[:44], n))
    if result.warnings:
        lines.append("")
        lines.append("คำเตือน {} รายการ (ดูรายละเอียดใน generation_log.json)".format(
            len(result.warnings)))
        for w in result.warnings[:5]:
            lines.append("  - {}".format(w[:100]))
    return "\n".join(lines)


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ตอนที่ 1: สร้างไลบรารีอนุพันธ์ซอราเฟนิบ หรือนำเข้าของเดิม")
    ap.add_argument("--mode", choices=["crem", "import"], required=True)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--csv", help="โหมด import: path ของ library_filtered.csv เดิม")
    ap.add_argument("--crem-db", help="โหมด crem: path ของ chembl33_sa2_f5.db")
    ap.add_argument("--n", type=int, help="โหมด crem: จำนวนสูงสุดที่ CReM สร้าง")
    ap.add_argument("--ncores", type=int)
    ap.add_argument("--dry-run", action="store_true",
                    help="แสดงแกนและตำแหน่งที่ดัดแปลงได้ แล้วหยุด ไม่สร้างจริง")
    ap.add_argument("--no-db", action="store_true",
                    help="ไม่เขียนลงฐานข้อมูล (เขียนแต่ไฟล์ CSV)")
    args = ap.parse_args(argv)

    config = load_config(args.config)

    print("=" * 62)
    print("ตอนที่ 1 — ไลบรารีอนุพันธ์จากโครงสร้างแกน (โหมด {})".format(args.mode))
    print("=" * 62)
    print(describe_scaffold(config))

    if args.dry_run:
        print("\n(โหมด dry-run — ยังไม่สร้างโมเลกุล)")
        return 0

    expected: dict[str, str] | None = None
    raw_smiles: list[str] | None = None
    extra_log: dict[str, Any] = {}

    if args.mode == "crem":
        print("\nกำลังสร้างโมเลกุลด้วย CReM ...")
        t0 = time.time()
        smiles_list = generate_with_crem(
            config, crem_db=args.crem_db, max_replacements=args.n, ncores=args.ncores)
        print("CReM สร้างได้ {:,} โมเลกุล ใน {:.0f} วินาที".format(
            len(smiles_list), time.time() - t0))
        raw_smiles = smiles_list
        source_label = "CReM สร้างได้"
        source = "crem"
    else:
        if not args.csv:
            ap.error("โหมด import ต้องระบุ --csv")
        rows = read_library_csv(args.csv)
        smiles_list = [r["smiles"] for r in rows]
        # ตรวจสอบซ้ำ: SMILES ในไฟล์เดิมต้องไม่เปลี่ยนเมื่อปรับมาตรฐานด้วยโมดูลใหม่
        expected = {r["smiles"]: r["smiles"] for r in rows}
        print("\nนำเข้า {:,} โมเลกุลจาก {}".format(len(smiles_list), args.csv))
        source_label = "นำเข้าจากไฟล์เดิม"
        source = "imported"
        extra_log["imported_from"] = str(args.csv)

    result = build_library(smiles_list, config,
                           source_label=source_label, expected_smiles=expected)

    print()
    print(summarize(result))

    n_mol = n_struct = 0
    if not args.no_db:
        db = Database(config["paths"]["database"], config=config)
        db.init_schema()
        run_id = db.start_run(command="generate --mode {}".format(args.mode))
        n_mol, n_struct = write_to_database(result, config, db, run_id, source)
        db.finish_run(run_id)
        extra_log["run_id"] = run_id
        print()
        print("เขียนลงฐานข้อมูล: {:,} โมเลกุล / {:,} protonation state".format(
            n_mol, n_struct))
        if n_struct > n_mol:
            print("  (state มากกว่าโมเลกุลเพราะบางตัวมี pKa ใกล้ 7.4 จึงมีได้หลายรูป)")

    written = write_outputs(result, config, raw_smiles=raw_smiles, extra_log=extra_log)
    print()
    print("ไฟล์ผลลัพธ์")
    for name, path in written.items():
        print("  {:<14} {}".format(name, path))

    if result.warnings:
        print("\n⚠️  มีคำเตือน {} รายการ — ตรวจก่อนนำไปใช้".format(len(result.warnings)))
        return 1
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
