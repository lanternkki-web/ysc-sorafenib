# -*- coding: utf-8 -*-
"""
novelty.py — อนุพันธ์ที่สร้างขึ้นเป็นของใหม่จริงหรือไม่

คำถามที่ไฟล์นี้ตอบ
---------------------------------------------------------------------------
กรรมการถามแน่ว่า "โมเลกุลที่หามาได้ มีคนทำไว้แล้วหรือเปล่า"
ถ้าตอบไม่ได้ ผลทั้งหมดก็ไม่มีน้ำหนัก เพราะการ "ค้นพบ" สารที่คนอื่น
สังเคราะห์และทดสอบไปแล้วไม่ใช่ผลงาน

แผนปรับงาน 30 พ.ย. 2569 เสนอข้อนี้เป็นหนึ่งใน baseline ของขั้นสร้างโมเลกุล
และข้อเสนอโครงการวางไว้แล้วในข้อ 6.3 ข้อ 8 ว่าจะวัด "ความใหม่เมื่อเทียบกับ
ChEMBL" เป็นตัวชี้วัดเสริม

วัดสองอย่าง
---------------------------------------------------------------------------
1. **ซ้ำแบบตรงตัว** — InChIKey ตรงกับสารที่มีใน ChEMBL หรือไม่
2. **ความคล้ายกับตัวที่ใกล้ที่สุด** — Tanimoto สูงสุดเทียบกับทุกสารใน ChEMBL
   แล้วแบ่งระดับด้วยเกณฑ์เดียวกับที่ใช้ตอนคัดกรองไลบรารี

🔴 ต้องเทียบด้วย InChIKey ที่ปรับมาตรฐานแล้วเท่านั้น
---------------------------------------------------------------------------
SMILES เดียวกันเขียนได้หลายแบบ การเทียบด้วยข้อความตรง ๆ จะบอกว่า "ไม่ซ้ำ"
ทั้งที่เป็นโมเลกุลเดียวกัน ทำให้รายงานความใหม่สูงเกินจริง ซึ่งเป็นความ
ผิดพลาดที่เข้าข้างตัวเอง จึงอันตรายเป็นพิเศษ

ข้อนี้ไม่ต้องใช้ฐานข้อมูลชิ้นส่วนของ CReM จึงรันได้ทุกเครื่อง
ต่างจาก scaffold-baseline ที่ต้องมีไฟล์ขนาดหลายร้อย MB

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli novelty
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

CHEMBL_DIR = "data/processed/chembl"
LIBRARY_CSV = "data/processed/library_filtered.csv"


# ===========================================================================
# ซ้ำแบบตรงตัว
# ===========================================================================

def exact_overlap(
    library_keys: Sequence[str], known_keys: set[str]
) -> tuple[int, int]:
    """
    คืน (จำนวนที่มีอยู่แล้วใน ChEMBL, จำนวนโมเลกุลไม่ซ้ำในไลบรารี)

    นับโมเลกุลที่ซ้ำกันเองในไลบรารีเพียงครั้งเดียว ไม่งั้นสัดส่วนจะเพี้ยน
    """
    unique = {k for k in library_keys if k}
    return len(unique & set(known_keys)), len(unique)


# ===========================================================================
# ความคล้ายกับตัวที่ใกล้ที่สุด
# ===========================================================================

def nearest_similarity(
    library_smiles: Sequence[str],
    known_smiles: Sequence[str],
    config: Mapping[str, Any],
) -> list[float]:
    """
    Tanimoto สูงสุดของแต่ละโมเลกุล เทียบกับทุกสารที่รู้จัก

    ใช้ fingerprint ตัวเดียวกับที่ filters.py ใช้ เพื่อให้คำว่า "คล้าย"
    มีความหมายเดียวกันทั้งโครงงาน

    โมเลกุลที่อ่านไม่ได้คืน 0.0 แทนที่จะหยุดทั้งคำสั่ง เพราะการเสียผลของ
    อีกสามพันตัวเพราะหนึ่งตัวเสียไม่คุ้ม — และ 0.0 อ่านได้ตรงตัวว่า
    "ไม่มีอะไรใกล้เคียง" ซึ่งปลอดภัยกว่าการเดาค่าสูง
    """
    from rdkit import Chem, DataStructs, RDLogger

    from .filters import _morgan_generator

    RDLogger.DisableLog("rdApp.*")
    fcfg = config["filters"]
    gen = _morgan_generator(int(fcfg["morgan_radius"]), int(fcfg["morgan_bits"]))

    known_fps = []
    for s in known_smiles:
        mol = Chem.MolFromSmiles(s or "")
        if mol is not None:
            known_fps.append(gen.GetFingerprint(mol))

    out: list[float] = []
    for s in library_smiles:
        mol = Chem.MolFromSmiles(s or "")
        if mol is None or not known_fps:
            out.append(0.0)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), known_fps)
        out.append(float(max(sims)) if sims else 0.0)
    return out


def novelty_bands(
    similarities: Sequence[float], config: Mapping[str, Any]
) -> dict[str, int]:
    """แบ่งระดับความคล้ายด้วยเกณฑ์เดียวกับตอนคัดกรองไลบรารี"""
    bands = config["filters"]["tanimoto_bands"]
    low = float(bands["low_below"])
    mid = float(bands["medium_below"])

    out = {"คล้ายน้อย": 0, "คล้ายปานกลาง": 0, "คล้ายมาก": 0}
    for v in similarities:
        if v < low:
            out["คล้ายน้อย"] += 1
        elif v < mid:
            out["คล้ายปานกลาง"] += 1
        else:
            out["คล้ายมาก"] += 1
    return out


# ===========================================================================
# รายงาน
# ===========================================================================

@dataclass
class NoveltyReport:
    n_library: int = 0
    n_known: int = 0
    n_exact: int = 0
    bands: dict[str, int] = field(default_factory=dict)
    max_similarity: float = 0.0
    median_similarity: float = 0.0

    @property
    def exact_fraction(self) -> float:
        return self.n_exact / self.n_library if self.n_library else 0.0

    def summary(self) -> str:
        L = ["ความใหม่ของอนุพันธ์ เทียบกับสารที่มีใน ChEMBL", ""]
        L += ["  {:<34}{:>10,}".format("อนุพันธ์ที่สร้างขึ้น", self.n_library),
              "  {:<34}{:>10,}".format("สารใน ChEMBL ที่ใช้เทียบ", self.n_known), ""]

        L += ["  {:<34}{:>10,}  ({:.1%})".format(
            "ซ้ำแบบตรงตัว (InChIKey ตรงกัน)", self.n_exact, self.exact_fraction), ""]

        if self.bands:
            L += ["  ความคล้ายกับสารที่ใกล้ที่สุดใน ChEMBL", ""]
            total = sum(self.bands.values()) or 1
            for name in ("คล้ายน้อย", "คล้ายปานกลาง", "คล้ายมาก"):
                n = self.bands.get(name, 0)
                L.append("    {:<32}{:>8,}  ({:.1%})".format(name, n, n / total))
            L += ["",
                  "  {:<34}{:>10.3f}".format("ค่ามัธยฐาน", self.median_similarity),
                  "  {:<34}{:>10.3f}".format("ค่าสูงสุด", self.max_similarity)]

        L.append("")
        if self.exact_fraction > 0.05:
            L += ["  🔴 มีโมเลกุลที่คนทำไว้แล้วเกิน 5% ของไลบรารี",
                  "     ต้องรายงานตัวเลขนี้บนเวที ไม่ใช่ซ่อนไว้ในตาราง",
                  "     และต้องตัดออกก่อนอ้างว่าเป็นสารที่ค้นพบใหม่"]
        elif self.n_exact == 0:
            L += ["  ไม่มีโมเลกุลใดที่ตรงกับสารใน ChEMBL แบบตรงตัว",
                  "  ทุกตัวจึงเป็นโครงสร้างที่ยังไม่มีรายงานในฐานข้อมูลนี้"]
        else:
            L.append("  มีโมเลกุลที่คนทำไว้แล้ว {} ตัว ต้องระบุไว้ในรายงาน"
                     .format(self.n_exact))

        L += ["",
              "  🔴 ฐานข้อมูลนี้ครอบคลุมเฉพาะสารที่มีรายงานฤทธิ์ต่อ C-RAF,",
              "     VEGFR2 หรือ B-RAF ใน ChEMBL เท่านั้น การไม่พบใน ChEMBL",
              "     จึงไม่ได้แปลว่าไม่เคยมีใครสังเคราะห์"]
        return "\n".join(L)


# ===========================================================================
# การอ่านข้อมูล
# ===========================================================================

def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_known(chembl_dir: str | Path = CHEMBL_DIR) -> tuple[set[str], list[str]]:
    """รวมสารทั้งหมดจากไฟล์ IC50 ของทุกเป้าหมาย คืน (InChIKeys, SMILES)"""
    folder = Path(chembl_dir)
    files = sorted(folder.glob("*_ic50.csv"))
    if not files:
        raise SetupError(
            "ไม่พบไฟล์ IC50 ใน {}\n"
            "ขั้นตอนก่อนหน้า: python -m src.cli etl-chembl".format(folder))

    keys: set[str] = set()
    smiles: list[str] = []
    seen: set[str] = set()
    for f in files:
        for r in _read_csv(f):
            k = (r.get("inchikey") or "").strip()
            s = (r.get("canonical_smiles") or "").strip()
            if k:
                keys.add(k)
            if s and k not in seen:
                seen.add(k)
                smiles.append(s)
    return keys, smiles


def build_report(
    library_csv: str | Path = LIBRARY_CSV,
    chembl_dir: str | Path = CHEMBL_DIR,
    config: Mapping[str, Any] | None = None,
) -> NoveltyReport:
    if config is None:                                     # pragma: no cover
        from .db import load_config
        config = load_config("config/config.yaml")

    lib = Path(library_csv)
    if not lib.exists():
        raise SetupError(
            "ไม่พบไลบรารี: {}\n"
            "ขั้นตอนก่อนหน้า: python -m src.cli generate".format(lib))

    rows = _read_csv(lib)
    lib_keys = [(r.get("inchikey") or "").strip() for r in rows]
    lib_smiles = [(r.get("smiles") or r.get("canonical_smiles") or "").strip()
                  for r in rows]

    known_keys, known_smiles = load_known(chembl_dir)
    n_exact, n_unique = exact_overlap(lib_keys, known_keys)

    sims = nearest_similarity(lib_smiles, known_smiles, config)
    return NoveltyReport(
        n_library=n_unique, n_known=len(known_keys), n_exact=n_exact,
        bands=novelty_bands(sims, config),
        max_similarity=max(sims) if sims else 0.0,
        median_similarity=statistics.median(sims) if sims else 0.0)


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        description="วัดความใหม่ของอนุพันธ์เทียบกับสารที่มีใน ChEMBL")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--library", default=LIBRARY_CSV)
    ap.add_argument("--chembl", default=CHEMBL_DIR)
    ap.add_argument("--out", default="data/processed/novelty.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    print("กำลังเทียบกับสารใน ChEMBL ...")
    rep = build_report(args.library, args.chembl, config)

    print("=" * 70)
    print(rep.summary())
    print("=" * 70)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(rep), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
