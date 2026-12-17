# -*- coding: utf-8 -*-
"""เปรียบเทียบการสร้างอนุพันธ์แบบล็อกแกนกับแบบเปิดทุกตำแหน่ง.

ทั้งสองชุดใช้คลังชิ้นส่วน CReM และพารามิเตอร์เดียวกัน
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError


def _mutate_mol():
    """คืนฟังก์ชัน mutate_mol ของ CReM — แยกไว้ให้เทสต์แทนที่ได้"""
    from crem.crem import mutate_mol
    return mutate_mol


# ===========================================================================
# ตรวจว่าแกนยังอยู่ไหม
# ===========================================================================

def has_scaffold(smiles: str, config: Mapping[str, Any]) -> bool:
    """
    โมเลกุลนี้ยังมีแกน diaryl urea อยู่หรือไม่

    เรียก filters.has_scaffold ซึ่งเป็นตัวที่ขั้นคัดกรองใช้อยู่แล้ว
    เพื่อให้คำว่า "ยังมีแกน" มีความหมายเดียวกันทั้งโครงงาน
    ถ้านิยามต่างกันคนละที่ ตัวเลขที่รายงานจะเทียบกันไม่ได้
    """
    from rdkit import RDLogger

    from .filters import has_scaffold as _has

    RDLogger.DisableLog("rdApp.*")
    return _has(smiles or "", config)


def scaffold_retention(
    smiles_list: Sequence[str], config: Mapping[str, Any]
) -> tuple[int, int]:
    """คืน (จำนวนที่ยังมีแกน, จำนวนทั้งหมด)"""
    total = len(smiles_list)
    kept = sum(1 for s in smiles_list if has_scaffold(s, config))
    return kept, total


# ===========================================================================
# การสร้างแบบไม่คุมแกน
# ===========================================================================

def _missing_db_message(db_path: Path) -> str:
    """
    ข้อความตอนหาฐานข้อมูลชิ้นส่วนไม่เจอ — ช่วยหาให้ด้วย

    เคสจริง 1 ธ.ค. 2569: ไฟล์อยู่ที่ C:\\YSC-sorafenib\\crem_db\\... ซึ่งอยู่
    นอกโฟลเดอร์โปรเจกต์หนึ่งชั้น ส่วน config ระบุ path แบบสัมพัทธ์
    ผู้ใช้ต้องรันคำสั่งค้นหาเองสองรอบกว่าจะเจอ

    🔴 ห้ามแนะนำให้แก้ config.yaml เพื่อเรื่องนี้
    config hash คือค่าที่ใช้ยืนยันว่าสองเครื่องใช้พารามิเตอร์ชุดเดียวกัน
    ไฟล์นี้อยู่นอก repo และอยู่คนละที่ในแต่ละเครื่อง จึงไม่ควรอยู่ใน
    สิ่งที่ถูก hash ตั้งแต่แรก ทางที่ถูกคือส่ง path ทางบรรทัดคำสั่ง
    """
    lines = ["ไม่พบฐานข้อมูลชิ้นส่วนของ CReM: {}".format(db_path),
             "ไฟล์นี้ใหญ่หลายร้อย MB จึงไม่ได้เก็บใน repo"]

    name = db_path.name
    found: list[Path] = []
    base = db_path.parent.parent if db_path.parent.name else db_path.parent
    for folder in (base, base.parent, Path.cwd().parent):
        try:
            if not folder.is_dir():
                continue
            for cand in (folder / name, folder / "crem_db" / name):
                if cand.is_file() and cand not in found:
                    found.append(cand)
        except OSError:                                    # pragma: no cover
            continue

    if found:
        lines += ["", "เจอไฟล์ชื่อเดียวกันที่นี่:"]
        lines += ["    {}".format(f) for f in found[:5]]
        lines += ["", "ใช้ไฟล์นั้นด้วยคำสั่ง",
                  '    python -m src.cli scaffold-baseline --crem-db "{}"'.format(found[0]),
                  "",
                  "🔴 อย่าแก้ค่า crem_db ใน config.yaml เพราะ config hash จะเปลี่ยน",
                  "   แล้วไม่ตรงกับอีกเครื่อง ซึ่งเป็นค่าที่ใช้ยืนยันว่าทั้งสองเครื่อง",
                  "   ใช้พารามิเตอร์ชุดเดียวกัน"]
    else:
        lines += ["", "ค้นหาไฟล์ในเครื่องด้วย",
                  "    dir /s /b C:\\*.db | findstr /i chembl",
                  "แล้วส่ง path ที่เจอด้วย --crem-db"]
    return "\n".join(lines)


def generate_unconstrained(
    config: Mapping[str, Any],
    crem_db: str | Path | None = None,
    max_replacements: int | None = None,
    ncores: int | None = None,
) -> list[str]:
    """
    สร้างอนุพันธ์โดยปล่อยให้ CReM แทนที่ได้ทุกตำแหน่ง รวมทั้งแกน

    🔴 ต้องไม่ส่ง replace_ids ไปเด็ดขาด
    replace_ids คือรายการอะตอมที่อนุญาตให้แทนที่ การส่งค่าไปคือการคุมแกน
    ถ้าเผลอส่งไปด้วย การทดลองจะกลายเป็นเทียบของเหมือนกันสองฝั่ง แล้วได้
    ข้อสรุปว่า "การคุมแกนไม่มีผล" ซึ่งผิดและตรวจจับยากมาก เพราะทุกอย่าง
    ดูทำงานปกติ

    พารามิเตอร์อื่นทุกตัวใช้ค่าเดียวกับฝั่งที่คุมแกน เพื่อให้ต่างกันข้อเดียว
    """
    from rdkit import Chem

    gcfg = config["generation"]
    db_path = Path(crem_db if crem_db is not None else gcfg["crem_db"])
    if not db_path.exists():
        raise SetupError(_missing_db_message(db_path))

    parent = Chem.MolFromSmiles(config["chemistry"]["reference_ligand"]["smiles"])
    mutate = _mutate_mol()
    return list(mutate(
        parent,
        db_name=str(db_path),
        radius=int(gcfg["radius"]),
        min_inc=int(gcfg["min_inc"]),
        max_inc=int(gcfg["max_inc"]),
        max_replacements=int(
            max_replacements if max_replacements is not None
            else gcfg["max_replacements"]),
        ncores=int(ncores if ncores is not None else gcfg["ncores"]),
        seed=int(gcfg["seed"]),
    ))


# ===========================================================================
# การเทียบ
# ===========================================================================

@dataclass
class SideReport:
    label: str
    n: int = 0
    scaffold_kept: int = 0
    passed_filters: int = 0

    @property
    def scaffold_fraction(self) -> float:
        return self.scaffold_kept / self.n if self.n else 0.0

    @property
    def filter_fraction(self) -> float:
        return self.passed_filters / self.n if self.n else 0.0


@dataclass
class BaselineReport:
    constrained: SideReport
    unconstrained: SideReport
    # ฝั่งคุมแกนโหลดมาจากไลบรารีที่ผ่านตัวกรองมาแล้วหรือไม่
    constrained_prefiltered: bool = False

    @property
    def retention_gap(self) -> float:
        """ผลต่างของสัดส่วนที่ยังมีแกน — ตัวเลขที่ต้องขึ้นสไลด์"""
        return self.constrained.scaffold_fraction - self.unconstrained.scaffold_fraction

    def summary(self) -> str:
        L = ["การคุมโครงสร้างแกนมีผลจริงแค่ไหน", "",
             "  สร้างจากคลังชิ้นส่วนเดียวกัน พารามิเตอร์เดียวกัน",
             "  ต่างกันข้อเดียวคือส่ง replace_ids ให้ CReM หรือไม่", ""]
        L.append("  {:<22}{:>10}{:>16}{:>18}".format(
            "", "จำนวน", "ยังมีแกน", "ผ่านตัวกรองเคมี"))
        L.append("")
        for side, name in ((self.constrained, "คุมแกน (วิธีเรา)"),
                           (self.unconstrained, "ไม่คุมแกน")):
            L.append("  {:<22}{:>10,}{:>15.1%}{:>18.1%}".format(
                name, side.n, side.scaffold_fraction, side.filter_fraction))

        if self.constrained_prefiltered:
            L += ["",
                  "  🔴 คอลัมน์ 'ผ่านตัวกรองเคมี' เทียบกันไม่ได้",
                  "     ฝั่งคุมแกนโหลดจากไลบรารีที่ผ่านตัวกรองมาแล้ว ตัวเลข 100%",
                  "     จึงเป็นการวนกลับไปหาตัวเอง ไม่ใช่ผลการทดลอง",
                  "     ให้รายงานเฉพาะคอลัมน์ 'ยังมีแกน' ซึ่งคือสิ่งที่วัดจริง"]

        L += ["", "  {:<22}{:>41.1%}".format("ผลต่างของการคงแกน", self.retention_gap)]
        if self.retention_gap > 0:
            L += ["",
                  "  การคุมแกนทำให้สัดส่วนโมเลกุลที่ยังมีแกน diaryl urea",
                  "  สูงกว่าการปล่อยอิสระอยู่ {:.1f} จุดเปอร์เซ็นต์"
                  .format(self.retention_gap * 100)]
        else:
            L += ["",
                  "  🔴 การคุมแกนไม่ได้ทำให้คงแกนได้มากกว่า",
                  "     ต้องตรวจว่าโหมดไม่คุมแกนส่ง replace_ids ไปด้วยหรือเปล่า"]
        return "\n".join(L)


def _passes_filters(smiles_list: Sequence[str], config: Mapping[str, Any]) -> int:
    """
    นับจำนวนที่ผ่านตัวกรองคุณสมบัติทางเคมีเบื้องต้น

    ใช้ apply_filters ตัวเดียวกับที่ขั้นสร้างไลบรารีใช้ เพื่อให้ "ผ่านเกณฑ์"
    หมายถึงสิ่งเดียวกันทั้งสองฝั่งของการเปรียบเทียบ
    """
    from .filters import apply_filters, reference_fingerprint

    ref_fp = reference_fingerprint(config)
    n = 0
    for s in smiles_list:
        try:
            if apply_filters(s, config, ref_fp=ref_fp).passed:
                n += 1
        except ValueError:            # อ่าน SMILES ไม่ได้ = ไม่ผ่าน
            continue
    return n


def compare_libraries(
    constrained: Sequence[str],
    unconstrained: Sequence[str],
    config: Mapping[str, Any],
    constrained_prefiltered: bool = False,
) -> BaselineReport:
    """เทียบสองไลบรารีด้วยการคงแกนและการผ่านตัวกรอง"""
    if not constrained and not unconstrained:
        raise SetupError(
            "ไม่มีโมเลกุลให้เทียบ\n"
            "ขั้นตอนก่อนหน้า: python -m src.cli generate")

    out = []
    for lst, label in ((constrained, "คุมแกน"), (unconstrained, "ไม่คุมแกน")):
        kept, total = scaffold_retention(lst, config)
        out.append(SideReport(label=label, n=total, scaffold_kept=kept,
                              passed_filters=_passes_filters(lst, config)))
    return BaselineReport(constrained=out[0], unconstrained=out[1],
                          constrained_prefiltered=constrained_prefiltered)


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config
    from .generate import generate_with_crem, read_library_csv

    ap = argparse.ArgumentParser(
        description="วัดว่าการคุมโครงสร้างแกนมีผลจริงแค่ไหน")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--n", type=int, default=None,
                    help="จำนวนโมเลกุลที่สร้างต่อฝั่ง (ไม่ระบุ = ตาม config)")
    ap.add_argument("--library", default="data/processed/library_filtered.csv",
                    help="ไลบรารีที่คุมแกนซึ่งมีอยู่แล้ว ไม่ต้องสร้างใหม่")
    ap.add_argument("--crem-db", default=None,
                    help="path ของฐานข้อมูลชิ้นส่วน CReM "
                         "(ไฟล์นี้อยู่นอก repo และอยู่คนละที่ในแต่ละเครื่อง)")
    ap.add_argument("--out", default="data/processed/scaffold_baseline.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)

    prefiltered = False
    lib = Path(args.library)
    if lib.exists():
        prefiltered = True            # ไลบรารีที่เก็บไว้คือฝั่งที่ผ่านตัวกรองแล้ว
        rows = read_library_csv(lib)
        key = "smiles" if rows and "smiles" in rows[0] else list(rows[0])[0]
        constrained = [r[key] for r in rows]
        if args.n:
            constrained = constrained[:args.n]
        print("ใช้ไลบรารีที่คุมแกนซึ่งมีอยู่แล้ว {:,} โมเลกุล".format(len(constrained)))
    else:
        print("สร้างไลบรารีที่คุมแกนใหม่ ...")
        constrained = generate_with_crem(config, max_replacements=args.n)

    print("สร้างไลบรารีแบบไม่คุมแกน ...")
    unconstrained = generate_unconstrained(
        config, crem_db=args.crem_db, max_replacements=args.n)

    rep = compare_libraries(constrained, unconstrained, config,
                            constrained_prefiltered=prefiltered)

    print("=" * 74)
    print(rep.summary())
    print("=" * 74)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "constrained": asdict(rep.constrained),
        "unconstrained": asdict(rep.unconstrained),
        "retention_gap": rep.retention_gap,
        "constrained_prefiltered": rep.constrained_prefiltered,
        "scaffold_smarts": config["chemistry"]["scaffold"]["smarts"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
