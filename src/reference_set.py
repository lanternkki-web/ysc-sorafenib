# -*- coding: utf-8 -*-
"""
reference_set.py — เตรียมชุดสารอ้างอิงจาก ChEMBL ให้พร้อม dock

ทำไมต้องมีไฟล์นี้
---------------------------------------------------------------------------
คะแนน Vina ดิบ (kcal/mol) เทียบข้ามเป้าหมายไม่ได้ เพราะ C-RAF กับ VEGFR2
มีขนาดโพรงและลักษณะกรดอ่างต่างกัน คะแนน -10 ที่ VEGFR2 จึงไม่ได้ "ดีเท่า"
คะแนน -10 ที่ C-RAF

วิธีแก้ตามข้อเสนอ: แปลงคะแนนดิบเป็น **เปอร์เซ็นไทล์เทียบกับสารที่รู้ฤทธิ์จริง**
ของเป้าหมายนั้น ๆ แล้วจึงนำเปอร์เซ็นไทล์สองค่ามารวมเป็น RSPI และหา Pareto front

ผลที่ตามมา: ถ้าไม่มีชุดสารอ้างอิงที่ dock แล้ว **ตอนที่ 3 ทั้งตอนทำไม่ได้เลย**
(percentile -> RSPI -> Pareto -> ranking -> baselines -> evaluate)
ไฟล์นี้คือตัวเชื่อมจากตาราง IC50 ของ ChEMBL ไปเป็น worklist ที่ dock ได้

🔴 ประเด็นความถูกต้องที่สำคัญที่สุดของไฟล์นี้
---------------------------------------------------------------------------
สารอ้างอิงต้องผ่าน **กระบวนการปรับมาตรฐานชุดเดียวกับไลบรารี** เป๊ะ
(keep largest fragment -> uncharge -> canonical tautomer ที่ pH 7.4)

ถ้าไลบรารีถูกปรับมาตรฐานแบบหนึ่งแต่สารอ้างอิงอีกแบบหนึ่ง เปอร์เซ็นไทล์ที่ได้
จะมีอคติที่มองไม่เห็น เช่นถ้าสารอ้างอิงยังติดเกลืออยู่ โมเลกุลจะใหญ่กว่าจริง
คะแนน Vina จะดูดีกว่าจริง (Vina ให้คะแนนโมเลกุลใหญ่ดีกว่าโดยธรรมชาติ)
เพดานเปอร์เซ็นไทล์จึงสูงเกินจริง และอนุพันธ์ของเราจะดูแย่กว่าที่ควรทั้งชุด
— เป็นความผิดพลาดที่ไม่มีอะไรในผลลัพธ์ฟ้องให้เห็น จึงต้องกันไว้ที่นี่

🔴 สิ่งที่ตั้งใจ *ไม่* ทำ
---------------------------------------------------------------------------
**ไม่คัดกรอง Lipinski / PAINS / Brenk กับสารอ้างอิง**

สารอ้างอิงมีหน้าที่นิยาม "สเกลของฤทธิ์ที่เกิดขึ้นจริง" ไม่ใช่เป็นสารที่เราจะพัฒนา
ถ้าตัดสารที่ผิดกฎ Lipinski ออก เราจะตัดสารฤทธิ์แรงจริงหลายตัวทิ้ง
(ซอราเฟนิบเองก็ผิด 1 ข้อ) การกระจายจะแคบลงและเปอร์เซ็นไทล์จะเพี้ยน
คุณสมบัติยังคำนวณและบันทึกไว้ครบ แต่ไม่ใช้ตัดออก — หลักเดียวกับ QED/SA/Tanimoto

เรื่อง protonation state
---------------------------------------------------------------------------
ไลบรารี 3,322 ตัวที่ dock ไปแล้ว ใช้ **SMILES มาตรฐานหนึ่งรูปต่อโมเลกุล**
(ไฟล์ library_filtered.csv มีหนึ่งแถวต่อโมเลกุล) ไม่ได้แตกเป็นหลาย state
ไฟล์นี้จึงทำแบบเดียวกันเพื่อให้เทียบกันได้ — ความสม่ำเสมอสำคัญกว่าความสมบูรณ์
ในจุดนี้ เพราะเปอร์เซ็นไทล์คือการเทียบสองชุดนี้เข้าหากันโดยตรง
(ตาราง structures ในฐานข้อมูลยังเก็บทุก state ไว้ตามสเปก ไม่ได้หายไป)

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli reference-set --craf data/chembl/RAF1_ic50.csv \
                                    --vegfr2 data/chembl/KDR_ic50.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .db import load_config
from .etl_chembl import stratified_reference_set
from .funnel import Funnel
from .standardize import StandardizationError, standardize_smiles

# 🔴 มีสองโมดูลที่ผลิตตาราง IC50 และทั้งสองใช้ชื่อคอลัมน์คนละชุด
#
#   legacy/chembl_fetch.py  ->  smiles, pAct,  mol_id,              scaffold
#   src/etl_chembl.py       ->  canonical_smiles, pIC50,
#                               molecule_chembl_id, murcko_scaffold
#
# ทั้งสองไฟล์ชื่อ {gene}_ic50.csv เหมือนกัน แต่ข้างในไม่เหมือนกัน
# ถ้ารับแค่ชุดเดียว ผู้ใช้จะเจอ error ตอนรันจริงโดยไม่รู้ว่าทำไม
# ทั้งที่ไฟล์ "ถูกต้อง" ในสายตาเขา -> รับทั้งสองชุดและบอกว่าเจอแบบไหน
#
# src/etl_chembl.py เป็นโมดูลตามสเปก (คัด wild-type จากฟิลด์ variant_sequence
# ไม่ใช่เดาจากข้อความ) จึงควรใช้ตัวนั้นเป็นหลัก แต่ของเดิมก็ยังต้องอ่านได้
# เพราะอาจมีไฟล์ที่ดึงไว้แล้วก่อนหน้านี้
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "smiles":   ("smiles", "canonical_smiles"),
    "pAct":     ("pAct", "pIC50", "pchembl_value"),
    "mol_id":   ("mol_id", "molecule_chembl_id"),
    "scaffold": ("scaffold", "murcko_scaffold"),
    "inchikey": ("inchikey",),
    "n_assays": ("n_assays",),
    "spread":   ("pAct_spread", "pIC50_spread"),
}

# คอลัมน์ที่ขาดไม่ได้ — ไม่มีแล้วทำอะไรต่อไม่ได้เลย
REQUIRED_COLUMNS = ("smiles", "pAct")

# โฟลเดอร์ที่จะไปหาไฟล์ให้อัตโนมัติ เรียงตามลำดับความน่าเชื่อถือ
# (ผลจากโมดูลตามสเปกมาก่อนผลจากสคริปต์เดิม)
DEFAULT_SEARCH_DIRS = ("data/processed/chembl", "data/chembl")

# 🔴 ลำดับความสำคัญของไฟล์ — เรื่องนี้เป็นประเด็นเชิงวิธีการ ไม่ใช่แค่ความสะดวก
#
# src/etl_chembl.py แบ่งสารด้วย Bemis-Murcko scaffold split 80/20 ก่อน
# แล้วเลือกชุดอ้างอิง **จากฝั่ง calibration เท่านั้น** กันฝั่ง held-out ไว้
# สำหรับทดสอบว่าวิธีจัดอันดับของเราทำนายฤทธิ์จริงได้ไหม
#
# ถ้าเราอ่าน {gene}_ic50.csv (สารทั้งหมด) แล้วเลือกใหม่เอง สารจากฝั่ง held-out
# จะหลุดเข้ามาอยู่ในสเกลเปอร์เซ็นไทล์ แปลว่าเราสร้างสเกลจากสารที่จะใช้ทดสอบ
# แล้วเอาสเกลนั้นไปวัดสารตัวเดียวกัน -> ผลการตรวจสอบจะดูดีเกินจริง
# และกรรมการที่อ่านรายงานอย่างละเอียดจะจับได้
#
# จึงใช้ {gene}_reference_set.csv ที่แบ่งมาถูกต้องแล้วเป็นหลัก
# ถ้าไม่มี ค่อยถอยไปใช้ {gene}_ic50.csv แล้วตัดสาร held-out ออกเองก่อนเลือก
TABLE_PREFERENCE = ("{gene}_reference_set.csv", "{gene}_ic50.csv")
HELDOUT_TEMPLATE = "{gene}_heldout.csv"

# ชื่อ ligand_id ของสารอ้างอิงต้องไม่ชนกับไลบรารี (SOR00001 ...)
# ใช้รหัส ChEMBL ตรง ๆ เพื่อให้ตามรอยกลับไปหาแหล่งข้อมูลได้ทันที
LIBRARY_PREFIX = "SOR"
FALLBACK_PREFIX = "REF"

# อักขระที่ปลอดภัยสำหรับใช้เป็นชื่อไฟล์บน Windows
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")


class ReferenceSetError(ValueError):
    """เตรียมชุดอ้างอิงไม่ได้ พร้อมเหตุผลที่อ่านเข้าใจได้"""


@dataclass
class TargetReference:
    """ชุดสารอ้างอิงของเป้าหมายหนึ่งตัว"""
    target: str                       # 'CRAF' / 'VEGFR2'
    receptor: str                     # คีย์ใน config.receptors
    compounds: list[dict[str, Any]] = field(default_factory=list)
    funnel: Funnel | None = None
    dropped: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.compounds)

    def pact_range(self) -> tuple[float, float]:
        if not self.compounds:
            return (float("nan"), float("nan"))
        vals = [c["pAct"] for c in self.compounds]
        return (min(vals), max(vals))


# ===========================================================================
# อ่านตาราง IC50
# ===========================================================================

def resolve_columns(header: Sequence[str]) -> dict[str, str]:
    """
    จับคู่ชื่อคอลัมน์ในไฟล์กับชื่อที่โค้ดนี้ใช้

    คืน {ชื่อที่โค้ดใช้: ชื่อจริงในไฟล์} เฉพาะคอลัมน์ที่หาเจอ
    คอลัมน์ที่ขาดไม่ได้แล้วไม่เจอ -> โยน ReferenceSetError พร้อมบอกว่า
    ไฟล์มีคอลัมน์อะไรบ้าง เพราะข้อความที่บอกแค่ "ขาดคอลัมน์ smiles"
    ไม่ช่วยให้รู้ว่าไฟล์นี้เป็นผลจากโมดูลไหน
    """
    present = {h.strip(): h for h in header}
    resolved: dict[str, str] = {}
    for canonical, candidates in COLUMN_ALIASES.items():
        for c in candidates:
            if c in present:
                resolved[canonical] = present[c]
                break

    missing = [c for c in REQUIRED_COLUMNS if c not in resolved]
    if missing:
        wanted = {c: " หรือ ".join(COLUMN_ALIASES[c]) for c in missing}
        raise ReferenceSetError(
            "ไฟล์ขาดคอลัมน์ที่จำเป็น\n"
            "  ต้องมี     : {}\n"
            "  ไฟล์นี้มี  : {}\n"
            "  ไฟล์นี้ควรเป็นผลจาก python -m src.cli etl-chembl"
            .format("; ".join("{} ({})".format(k, v) for k, v in wanted.items()),
                    ", ".join(header)))
    return resolved


@dataclass
class TableChoice:
    """ไฟล์ที่เลือกใช้ พร้อมข้อมูลว่ามันถูกแบ่ง scaffold split มาแล้วหรือยัง"""
    path: Path
    preselected: bool          # True = เลือกจากฝั่ง calibration มาแล้ว
    heldout_path: Path | None = None


def find_target_table(gene: str, explicit: str | None = None) -> TableChoice:
    """
    หาตารางของเป้าหมายนี้ให้อัตโนมัติ โดยเลือกไฟล์ที่ถูกต้องเชิงวิธีการก่อน

    ลำดับ: {gene}_reference_set.csv (แบ่งมาแล้ว) -> {gene}_ic50.csv (ทั้งหมด)
    """
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise ReferenceSetError("ไม่พบไฟล์ที่ระบุ: {}".format(p))
        pre = p.name.endswith("_reference_set.csv")
        return TableChoice(p, pre, _heldout_beside(p, gene))

    tried = []
    for d in DEFAULT_SEARCH_DIRS:
        for i, template in enumerate(TABLE_PREFERENCE):
            p = Path(d) / template.format(gene=gene)
            tried.append(str(p))
            if p.exists():
                return TableChoice(p, i == 0, _heldout_beside(p, gene))
    raise ReferenceSetError(
        "ไม่พบตารางของ {}\n"
        "  หาแล้วที่: {}\n"
        "  สร้างด้วย: python -m src.cli etl-chembl"
        .format(gene, ", ".join(tried)))


def _heldout_beside(table: Path, gene: str) -> Path | None:
    p = table.parent / HELDOUT_TEMPLATE.format(gene=gene)
    return p if p.exists() else None


def heldout_keys(path: str | Path) -> set[str]:
    """
    อ่านรหัสของสารฝั่ง held-out เพื่อกันไม่ให้หลุดเข้าชุดอ้างอิง

    ใช้ทั้ง molecule_chembl_id และ InChIKey เพราะ InChIKey ในไฟล์นั้น
    มาจากการปรับมาตรฐานของ etl_chembl ซึ่งคนละชุดกับของเรา (เราเพิ่ม
    Uncharger + canonical tautomer) จึงอาจไม่ตรงกัน แต่รหัส ChEMBL ตรงเสมอ
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return set()
    cols = resolve_columns(list(rows[0].keys()))
    keys: set[str] = set()
    for r in rows:
        for name in ("mol_id", "inchikey"):
            key = cols.get(name)
            if key and (r.get(key) or "").strip():
                keys.add(r[key].strip())
    return keys


def read_chembl_table(path: str | Path) -> list[dict[str, Any]]:
    """
    อ่าน {gene}_ic50.csv ที่ legacy/chembl_fetch.py เขียนไว้

    ตรวจคอลัมน์ที่จำเป็นทันทีและบอกชื่อคอลัมน์ที่มีอยู่จริงถ้าขาด
    เพราะข้อความ KeyError เปล่า ๆ ไม่ช่วยให้รู้ว่าไฟล์ผิดรูปแบบตรงไหน
    """
    p = Path(path)
    if not p.exists():
        raise ReferenceSetError(
            "ไม่พบไฟล์ {}\n"
            "  ไฟล์นี้สร้างจาก: python legacy/chembl_fetch.py --outdir data/chembl"
            .format(p))

    # utf-8-sig เผื่อไฟล์ถูกเปิดแก้ด้วย Excel แล้วบันทึกกลับมาพร้อม BOM
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ReferenceSetError("ไฟล์ {} ว่าง ไม่มีข้อมูลสักแถว".format(p))

    try:
        cols = resolve_columns(list(rows[0].keys()))
    except ReferenceSetError as exc:
        raise ReferenceSetError("ไฟล์ {}\n{}".format(p, exc)) from None

    def get(row: Mapping[str, Any], name: str) -> str:
        key = cols.get(name)
        return (row.get(key) or "").strip() if key else ""

    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        smi = get(r, "smiles")
        raw_pact = get(r, "pAct")
        if not smi or not raw_pact:
            continue
        try:
            pact = float(raw_pact)
        except ValueError:
            continue
        out.append({
            "row": i,
            "smiles": smi,
            "pAct": pact,
            "mol_id": get(r, "mol_id"),
            "source_inchikey": get(r, "inchikey"),
            "scaffold": get(r, "scaffold"),
            "n_assays": get(r, "n_assays"),
            "pAct_spread": get(r, "spread"),
        })
    return out


# ===========================================================================
# ปรับมาตรฐาน — ชุดเดียวกับไลบรารีเป๊ะ
# ===========================================================================

def standardize_rows(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    ปรับมาตรฐานทุกแถวด้วย config ชุดเดียวกับที่ใช้กับไลบรารี

    คืน (ที่ผ่าน, ที่ตกพร้อมเหตุผล) — ไม่เงียบ ๆ ทิ้ง เพราะจำนวนที่ตก
    เป็นตัวเลขที่ต้องรายงานในตารางการสูญเสีย (attrition table)
    """
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for r in rows:
        try:
            std = standardize_smiles(r["smiles"], config)
        except StandardizationError as exc:
            dropped.append({**r, "reason": str(exc)})
            continue
        kept.append({
            **r,
            "input_smiles": r["smiles"],
            "smiles": std.smiles,
            "inchikey": std.inchikey,
            "net_charge": std.net_charge,
            "n_heavy_atoms": std.n_heavy_atoms,
            "formula": std.formula,
            "standardize_changes": "|".join(std.changes),
        })
    return kept, dropped


def collapse_by_inchikey(
    rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """
    รวมแถวที่ปรับมาตรฐานแล้วได้โมเลกุลเดียวกัน

    เกิดขึ้นจริงกับเกลือ: CHEMBL-A เป็นเกลือโซเดียม CHEMBL-B เป็นกรดอิสระ
    ของสารตัวเดียวกัน ChEMBL แยกเป็นสองรหัส แต่หลังตัดเกลือแล้วเหลือโมเลกุลเดียว
    ถ้าไม่รวม สารตัวนั้นจะถูกนับสองครั้งในชุดอ้างอิง ทำให้มันถ่วงสเกล
    เปอร์เซ็นไทล์มากกว่าสารอื่นโดยไม่มีเหตุผล

    ใช้ median ของ pAct (ไม่ใช่ค่าเฉลี่ย) ตามหลักเดียวกับที่รวมข้าม assay
    """
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["inchikey"], []).append(r)

    out: list[dict[str, Any]] = []
    for key, members in groups.items():
        first = dict(members[0])
        pacts = [m["pAct"] for m in members]
        first["pAct"] = statistics.median(pacts)
        first["n_chembl_entries"] = len(members)
        if len(members) > 1:
            ids = sorted({m["mol_id"] for m in members if m["mol_id"]})
            first["merged_mol_ids"] = "|".join(ids)
        else:
            first["merged_mol_ids"] = ""
        out.append(first)

    # เรียงตาม inchikey เพื่อให้ลำดับคงที่ทุกครั้งที่รัน ไม่ขึ้นกับ dict ordering
    out.sort(key=lambda r: r["inchikey"])
    return out


# ===========================================================================
# ตั้งชื่อ ligand_id
# ===========================================================================

def safe_ligand_id(raw: str) -> str:
    """ทำให้ใช้เป็นชื่อไฟล์ได้บน Windows โดยไม่เปลี่ยนความหมาย"""
    return _SAFE_ID.sub("_", raw.strip())


def assign_ligand_ids(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    ตั้ง ligand_id จากรหัส ChEMBL เพื่อให้ตามรอยกลับไปหาแหล่งข้อมูลได้ทันที

    🔴 ต้องไม่ชนกับ ligand_id ของไลบรารี (SOR00001 ...) เพราะทั้งสองชุด
    จะอยู่ในโฟลเดอร์ pdbqt และตาราง results เดียวกัน ถ้าชนกันไฟล์จะถูกเขียนทับ
    และคะแนนของสารอ้างอิงจะกลายเป็นคะแนนของอนุพันธ์โดยไม่มีใครรู้
    รหัส ChEMBL ขึ้นต้นด้วย CHEMBL จึงไม่ชนกับ SOR โดยธรรมชาติ
    แต่ก็ยังตรวจไว้ เพราะข้อมูลนำเข้าอาจมาจากแหล่งอื่นในอนาคต
    """
    out: list[dict[str, Any]] = []
    used: set[str] = set()
    for i, r in enumerate(rows):
        base = safe_ligand_id(r.get("mol_id") or "")
        if not base:
            base = "{}{:05d}".format(FALLBACK_PREFIX, i + 1)
        if base.upper().startswith(LIBRARY_PREFIX):
            raise ReferenceSetError(
                "ligand_id '{}' ชนกับรูปแบบของไลบรารี ({}xxxxx) "
                "ถ้าใช้ต่อไฟล์ pdbqt จะถูกเขียนทับ".format(base, LIBRARY_PREFIX))
        lig_id = base
        n = 2
        while lig_id in used:                 # กันซ้ำแบบคงที่ ไม่สุ่ม
            lig_id = "{}_{}".format(base, n)
            n += 1
        used.add(lig_id)
        out.append({**r, "ligand_id": lig_id})
    return out


# ===========================================================================
# เลือกชุดอ้างอิงแบบแบ่งชั้น
# ===========================================================================

def select_reference(
    rows: Sequence[Mapping[str, Any]],
    target_size: int,
    n_strata: int,
    seed: int,
) -> list[dict[str, Any]]:
    """
    เลือกสารอ้างอิงโดยแบ่งชั้นตามช่วงฤทธิ์ (ใช้ฟังก์ชันเดียวกับ etl_chembl)

    stratified_reference_set ต้องการคีย์ชื่อ 'pIC50' แต่ไฟล์ของ chembl_fetch
    ใช้ชื่อ 'pAct' (เพราะรองรับทั้ง IC50 และ Ki) จึงเติมคีย์ให้ตรงกันก่อนเรียก
    """
    prepared = [{**r, "pIC50": r["pAct"]} for r in rows]
    idx = stratified_reference_set(prepared, target_size, n_strata, seed)
    return [dict(rows[i]) for i in idx]


def build_target_reference(
    path: str | Path,
    target: str,
    receptor: str,
    config: Mapping[str, Any],
    target_size: int,
    n_strata: int,
    seed: int,
    exclude_keys: set[str] | None = None,
) -> TargetReference:
    """
    ไล่ทุกชั้นของเป้าหมายหนึ่งตัว พร้อมบันทึก funnel ทุกชั้น

    exclude_keys = รหัสของสารฝั่ง held-out ที่ต้องกันออก เพื่อไม่ให้สเกล
    เปอร์เซ็นไทล์ถูกสร้างจากสารชุดเดียวกับที่จะใช้ทดสอบ (ดู TABLE_PREFERENCE)
    """
    raw = read_chembl_table(path)
    f = Funnel("reference_{}".format(target.lower()))
    f.record("read_chembl", n_in=len(raw), n_out=len(raw),
             description="อ่านจาก {}".format(Path(path).name))

    if exclude_keys:
        before = len(raw)
        raw = [r for r in raw
               if r["mol_id"] not in exclude_keys
               and r["source_inchikey"] not in exclude_keys]
        f.record("exclude_heldout", n_in=before, n_out=len(raw),
                 description="กันสารฝั่ง held-out ออกจากสเกลเปอร์เซ็นไทล์",
                 reason="อยู่ในชุดทดสอบ")

    kept, dropped = standardize_rows(raw, config)
    f.record("standardize", n_in=len(raw), n_out=len(kept),
             description="ชุดเดียวกับไลบรารี (pH 7.4, uncharge, canonical tautomer)",
             reason="ปรับมาตรฐานไม่ผ่าน")

    collapsed = collapse_by_inchikey(kept)
    f.record("dedupe_inchikey", n_in=len(kept), n_out=len(collapsed),
             description="รวมเกลือ/รูปประจุต่างกันของสารเดียวกัน",
             reason="โมเลกุลซ้ำหลังปรับมาตรฐาน")

    with_ids = assign_ligand_ids(collapsed)
    picked = select_reference(with_ids, target_size, n_strata, seed)
    f.record("stratified_sample", n_in=len(with_ids), n_out=len(picked),
             description="แบ่ง {} ชั้นตามช่วง pAct (seed={})".format(n_strata, seed),
             reason="ไม่ถูกเลือกในโควตา")
    f.validate()

    for r in picked:
        r["target"] = target
        r["receptor"] = receptor
    return TargetReference(target=target, receptor=receptor,
                           compounds=picked, funnel=f, dropped=dropped)


# ===========================================================================
# เขียนไฟล์ที่สคริปต์เดิมรับได้
# ===========================================================================

LIGAND_FIELDS = [
    "ligand_id", "smiles", "target", "receptor", "pAct", "mol_id",
    "inchikey", "scaffold", "n_assays", "pAct_spread", "n_chembl_entries",
    "merged_mol_ids", "net_charge", "n_heavy_atoms", "formula",
    "input_smiles", "standardize_changes",
]

WORKLIST_FIELDS = ["ligand_id", "ligand_pdbqt", "receptor", "seed"]


def write_ligand_csv(
    rows: Sequence[Mapping[str, Any]], path: str | Path
) -> Path:
    """
    เขียนไฟล์ที่ legacy/prepare_ligands.py รับได้

    สคริปต์นั้นต้องการคอลัมน์ ligand_id และ smiles เท่านั้น (ใช้ DictReader)
    คอลัมน์อื่นติดไปด้วยได้และมีประโยชน์ เพราะเก็บ pAct ไว้ในไฟล์เดียวกับ
    SMILES ที่ dock จริง ทำให้ตอนคำนวณเปอร์เซ็นไทล์ไม่ต้องไปตามหาแหล่งอ้างอิงอีก
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig เพื่อให้ Excel บน Windows ภาษาไทยอ่านไม่เพี้ยน
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=LIGAND_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LIGAND_FIELDS})
    return p


def write_worklist(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    pdbqt_dir: str,
    seed: int,
) -> Path:
    """
    เขียน worklist ที่ legacy/dock_runner.py รับได้

    คอลัมน์ที่สคริปต์นั้นต้องการ: ligand_id, ligand_pdbqt, receptor (+ seed)

    ใช้ / เป็นตัวคั่น path แม้บน Windows เพราะ pathlib รับได้ทั้งสองแบบ
    และทำให้ไฟล์ worklist เหมือนกันทุกเครื่อง -> เทียบกันได้ตรง ๆ
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    base = pdbqt_dir.rstrip("/\\").replace("\\", "/")
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=WORKLIST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "ligand_id": r["ligand_id"],
                "ligand_pdbqt": "{}/{}.pdbqt".format(base, r["ligand_id"]),
                "receptor": r["receptor"],
                "seed": seed,
            })
    return p


def shared_compounds(
    a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]
) -> list[str]:
    """
    InChIKey ที่อยู่ในชุดอ้างอิงของทั้งสองเป้าหมาย

    สารกลุ่มนี้มีค่าเป็นพิเศษ เพราะมีฤทธิ์วัดจริงทั้งสองเป้าหมาย
    ใช้ทดสอบสมมติฐานได้โดยตรงว่า RSPI ที่เราคำนวณสัมพันธ์กับ
    ผลต่าง IC50 ที่วัดจริงหรือไม่ (ข้อ 10: Spearman RSPI vs ChEMBL ΔIC50)
    """
    keys_b = {r["inchikey"] for r in b}
    return sorted({r["inchikey"] for r in a} & keys_b)


# ===========================================================================
# CLI
# ===========================================================================

def receptor_not_ready(name: str, rec: Mapping[str, Any]) -> str | None:
    """
    บอกว่า receptor ตัวนี้ยังใช้ dock ไม่ได้เพราะอะไร คืน None ถ้าพร้อม

    🔴 มีอยู่ใน config ไม่ได้แปลว่าใช้ได้
    craf_9o0v ถูกเขียนไว้ใน config ตั้งแต่ต้นเพื่อวางแผน แต่ยังไม่มีไฟล์
    และยังไม่ได้คำนวณกล่อง ถ้าปล่อยให้สร้าง worklist ไปด้วย งานทุกชิ้น
    จะล้มเหลวตอน dock หลังจากผู้ใช้สั่งรันทิ้งไว้ไปแล้ว ซึ่งรู้ตัวช้าเกินไป
    """
    if rec.get("center") is None or rec.get("size") is None:
        return "ยังไม่ได้คำนวณกล่อง docking (center/size เป็น null)"
    pdbqt = rec.get("pdbqt")
    if not pdbqt:
        return "config ไม่ได้ระบุไฟล์ pdbqt"
    if not Path(pdbqt).exists():
        return "ไม่พบไฟล์ {}".format(pdbqt)
    return None


def format_summary(
    refs: Sequence[TargetReference], shared: Sequence[str], n_jobs: int
) -> str:
    lines = ["=" * 70, "ชุดสารอ้างอิงสำหรับแปลงคะแนนเป็นเปอร์เซ็นไทล์", "=" * 70]
    for ref in refs:
        lo, hi = ref.pact_range()
        lines.append("")
        lines.append("{} (receptor: {})".format(ref.target, ref.receptor))
        lines.append("  จำนวนที่เลือก : {:,} สาร".format(ref.n))
        lines.append("  ช่วง pAct     : {:.2f} ถึง {:.2f}".format(lo, hi))
        lines.append("                  (= IC50 {:.1f} nM ถึง {:.3f} nM)".format(
            10 ** (9 - lo), 10 ** (9 - hi)))
        if ref.dropped:
            lines.append("  ปรับมาตรฐานไม่ผ่าน: {} สาร".format(len(ref.dropped)))
        if ref.funnel is not None:
            lines.append("")
            lines.append(ref.funnel.summary_text())
    lines += [
        "",
        "-" * 70,
        "สารที่มีข้อมูลทั้งสองเป้าหมาย: {:,} ตัว".format(len(shared)),
        "  กลุ่มนี้ใช้ทดสอบสมมติฐานโดยตรง (Spearman RSPI vs ΔIC50 ที่วัดจริง)",
        "",
        "งาน docking ที่ต้องรันทั้งหมด: {:,} งาน".format(n_jobs),
        "=" * 70,
    ]
    return "\n".join(lines)


#: ยีนใน ChEMBL ของแต่ละเป้าหมาย ใช้หาไฟล์ตาราง IC50
TARGET_GENES = {
    "CRAF": "RAF1",
    "VEGFR2": "KDR",
    "BRAF": "BRAF",
}

TARGET_LABELS = {"CRAF": "C-RAF ", "VEGFR2": "VEGFR2", "BRAF": "B-RAF "}

#: 🔴 ค่าเริ่มต้นต้องไม่รวม B-RAF
#:
#: ชุดสารอ้างอิงของ C-RAF และ VEGFR2 ถูก dock ไปแล้ว 394 CPU-hours
#: ถ้าค่าเริ่มต้นเปลี่ยนไปรวม B-RAF ด้วย การรัน reference-set ซ้ำจะเขียนทับ
#: ไฟล์เดิม แล้วไม่มีใครรู้ว่าของเดิมเปลี่ยนไปหรือไม่
#:
#: B-RAF เป็นตัวชี้วัดเสริมตามข้อเสนอ 6.3 ข้อ 6 และ 8 ไม่ได้อยู่ในเกณฑ์
#: คัดเลือก จึงแยกรันต่างหากด้วย --targets BRAF
DEFAULT_TARGETS = ("CRAF", "VEGFR2")


def resolve_targets(targets: Sequence[str] | None) -> list[str]:
    """ตรวจชื่อเป้าหมาย คืนรายการตามลำดับที่ให้มา"""
    if not targets:
        return list(DEFAULT_TARGETS)
    out = []
    for t in targets:
        key = str(t).upper()
        if key not in TARGET_GENES:
            raise ReferenceSetError(
                "ไม่รู้จักเป้าหมาย {!r}\n  ที่ใช้ได้: {}"
                .format(t, ", ".join(sorted(TARGET_GENES))))
        if key not in out:
            out.append(key)
    return out


def per_target_suffix(structure_set: int) -> str:
    """
    ส่วนต่อท้ายของไฟล์ที่แยกตามเป้าหมายอยู่แล้ว

    ไฟล์พวกนี้มีชื่อเป้าหมายอยู่ในชื่อไฟล์แล้ว จึงไม่ต้องเติมชื่อเป้าหมายซ้ำ
    ไม่งั้นจะได้ชื่ออย่าง reference_braf_braf.csv ซึ่งอ่านแล้วสับสน
    ว่าเป็นไฟล์ของอะไรกันแน่ ต้องเติมเฉพาะเลขชุดโครงสร้าง
    """
    return "" if int(structure_set) == 1 else "_set{}".format(int(structure_set))


def output_suffix(structure_set: int, targets: Sequence[str]) -> str:
    """
    ส่วนต่อท้ายชื่อไฟล์ผล

    🔴 รันเฉพาะบางเป้าหมายต้องไม่เขียนทับไฟล์ของค่าเริ่มต้น
    ถ้าเขียนชื่อเดียวกัน reference_ligands.csv ที่ใช้อยู่จะหาย
    แล้ว load-reference รอบถัดไปจะไม่เห็นสารอ้างอิงของ C-RAF เลย
    """
    parts = []
    if int(structure_set) != 1:
        parts.append("set{}".format(int(structure_set)))
    if list(targets) != list(DEFAULT_TARGETS):
        parts.extend(sorted(str(t).lower() for t in targets))
    return ("_" + "_".join(parts)) if parts else ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.cli reference-set",
        description="เตรียมชุดสารอ้างอิงจาก ChEMBL ให้พร้อม dock",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "ลำดับการใช้งาน:\n"
            "  1) python -m src.cli reference-set\n"
            "  2) python legacy/prepare_ligands.py --in data/processed/"
            "reference_ligands.csv --outdir ligands/pdbqt_ref\n"
            "  3) python legacy/dock_runner.py --config config.yaml "
            "--worklist worklists/reference_craf.csv --out results/ref_craf\n"
        ),
    )
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--craf", default=None,
                    help="ตาราง IC50 ของ C-RAF (ไม่ระบุ = หา RAF1_ic50.csv ให้เอง)")
    ap.add_argument("--vegfr2", default=None,
                    help="ตาราง IC50 ของ VEGFR2 (ไม่ระบุ = หา KDR_ic50.csv ให้เอง)")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--worklist-dir", default="worklists")
    ap.add_argument("--pdbqt-dir", default="ligands/pdbqt_ref",
                    help="โฟลเดอร์ที่ prepare_ligands.py จะเขียน pdbqt ลงไป")
    ap.add_argument("--size", type=int, default=None,
                    help="จำนวนสารอ้างอิงต่อเป้าหมาย (ค่าเริ่มต้นจาก config)")
    ap.add_argument("--strata", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", dest="structure_set", type=int, default=1,
                    help="ชุดโครงสร้าง (1 = ชุดหลักที่ใช้คัดเลือก, "
                         "2 = ชุดตรวจความสม่ำเสมอ CRR)")
    ap.add_argument("--craf-receptor", default=None)
    ap.add_argument("--vegfr2-receptor", default=None)
    ap.add_argument("--braf", default=None,
                    help="ตาราง IC50 ของ B-RAF (ไม่ระบุ = หา BRAF_ic50.csv ให้เอง)")
    ap.add_argument("--braf-receptor", default=None)
    ap.add_argument("--targets", nargs="*", default=None,
                    help="เป้าหมายที่จะเตรียม (ไม่ระบุ = CRAF VEGFR2) "
                         "B-RAF เป็นตัวชี้วัดเสริม ให้รันแยกด้วย --targets BRAF")
    args = ap.parse_args(list(argv) if argv is not None else None)

    cfg = load_config(args.config)

    # ค่าทั้งสามอยู่ใน config อยู่แล้วที่ chembl.reference_set
    # 🔴 ห้ามใส่ค่าเริ่มต้นเป็นตัวเลขในโค้ด เพราะถ้า config หายไปเงียบ ๆ
    # แล้วโค้ดใช้ค่าสำรองของตัวเอง เราจะได้ชุดอ้างอิงคนละชุดกับที่รายงานไว้
    # โดยไม่มีอะไรฟ้อง — ให้พังตรง ๆ ดีกว่า
    try:
        ref_cfg = cfg["chembl"]["reference_set"]
        size = args.size or int(ref_cfg["target_size"])
        strata = args.strata or int(ref_cfg["n_strata"])
        seed = args.seed if args.seed is not None else int(
            ref_cfg["random_seed"])
    except KeyError as exc:
        print("ผิดพลาด: config ขาดคีย์ chembl.reference_set.{}"
              .format(str(exc).strip("'")), file=sys.stderr)
        return 1

    # หา receptor ชุดที่ 1 จาก config เพื่อไม่ต้องฝังชื่อไว้ในโค้ด
    receptors = cfg.get("receptors", {}) or {}

    def default_receptor(target: str, explicit: str | None) -> str | None:
        """
        หา receptor ของเป้าหมายนี้ในชุดโครงสร้างที่ขอ

        คืน None ถ้าชุดนั้นไม่มี receptor ของเป้าหมายนี้ ซึ่งเป็นเรื่องปกติ:
        โครงงานนี้มี C-RAF แค่ homology model ตัวเดียว (ชุดที่ 1) ไม่มีชุดที่ 2
        จึงทำ CRR ได้เฉพาะ VEGFR2 ที่มีโครงสร้างผลึกสองตัว

        ถ้าโยน error แทนการคืน None คำสั่ง --set 2 จะใช้ไม่ได้เลย
        ทั้งที่ทำได้ครึ่งหนึ่ง ซึ่งเป็นครึ่งที่มีความหมายทางวิทยาศาสตร์
        """
        if explicit:
            return explicit
        for key, rec in receptors.items():
            if rec.get("target") != target:
                continue
            if int(rec.get("set", 0)) != which_set:
                continue
            why = receptor_not_ready(key, rec)
            if why:
                not_ready.append((key, why))
                continue
            return key
        return None

    which_set = int(args.structure_set)
    not_ready: list[tuple[str, str]] = []

    try:
        targets = resolve_targets(args.targets)
        explicit_receptor = {"CRAF": args.craf_receptor,
                             "VEGFR2": args.vegfr2_receptor,
                             "BRAF": args.braf_receptor}
        explicit_table = {"CRAF": args.craf, "VEGFR2": args.vegfr2,
                          "BRAF": args.braf}
        chosen = {t: default_receptor(t, explicit_receptor[t]) for t in targets}

        if all(v is None for v in chosen.values()):
            raise ReferenceSetError(
                "ไม่พบ receptor ของชุดที่ {} เลยใน config สำหรับ {}"
                .format(which_set, ", ".join(targets)))

        # 🔴 ชุดที่ 2 ต้องใช้ "สารอ้างอิงชุดเดียวกับชุดที่ 1" เป๊ะ
        #
        # ถ้าเลือกสารคนละชุด ค่า CRR ที่ได้จะปนกันสองเรื่อง คือ
        # "โครงสร้างโปรตีนต่างกัน" กับ "ชุดสารอ้างอิงต่างกัน"
        # แล้วแยกไม่ออกว่าอันดับที่เปลี่ยนไปเกิดจากอะไร
        #
        # ที่นี่ปลอดภัยโดยอัตโนมัติ เพราะการเลือกใช้ seed และวิธีเดียวกัน
        # กับชุดที่ 1 ทุกประการ ต่างกันแค่ชื่อ receptor ที่เขียนลง worklist

        # เป้าหมายที่ชุดนี้มี receptor ให้ใช้จริงเท่านั้น
        wanted = [(TARGET_LABELS[t], t, TARGET_GENES[t], chosen[t],
                   explicit_table[t]) for t in targets]
        skipped = [lbl.strip() for lbl, _t, _g, rec, _p in wanted if rec is None]

        print("ชุดโครงสร้างที่ {}".format(which_set))
        for key, why in not_ready:
            print("  ข้าม {} — {}".format(key, why))
        if skipped:
            print("  จึงไม่มี receptor ให้ใช้สำหรับ {}".format(", ".join(skipped)))
        print()
        print("ตารางที่ใช้")

        plans = []
        for label, target, gene, receptor, explicit_path in wanted:
            if receptor is None:
                continue
            choice = find_target_table(gene, explicit_path)
            if choice.preselected:
                note = "เลือกจากฝั่ง calibration มาแล้ว (เคารพ scaffold split)"
                exclude = None
            elif choice.heldout_path is not None:
                exclude = heldout_keys(choice.heldout_path)
                note = "สารทั้งหมด — จะกัน held-out {:,} ตัวออกให้".format(
                    len(exclude))
            else:
                exclude = None
                note = ("⚠️  สารทั้งหมด และไม่พบไฟล์ held-out "
                        "-> สเกลเปอร์เซ็นไทล์อาจมีสารที่ใช้ทดสอบปนอยู่")
            print("  {} : {}  ({})".format(label, choice.path, receptor))
            print("           {}".format(note))
            plans.append((target, receptor, choice, exclude))
        print()

        refs = [build_target_reference(choice.path, target, receptor,
                                       cfg, size, strata, seed, exclude)
                for target, receptor, choice, exclude in plans]
    except ReferenceSetError as exc:
        print("ผิดพลาด: {}".format(exc), file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    wl_dir = Path(args.worklist_dir)
    # ชุดที่ 1 ใช้ชื่อไฟล์เดิมเพื่อไม่ให้ของที่ทำไว้แล้วพัง
    # ชุดอื่นเติมท้ายชื่อ เพื่อไม่ให้เขียนทับกัน
    suffix = output_suffix(which_set, targets)

    # ลิแกนด์ที่ต้องเตรียม pdbqt = ทุกชุดรวมกันแบบไม่ซ้ำ
    by_id: dict[str, dict[str, Any]] = {}
    for ref in refs:
        for r in ref.compounds:
            by_id.setdefault(r["ligand_id"], r)
    ligands = [by_id[k] for k in sorted(by_id)]

    written: list[tuple[str, int]] = []
    lig_path = write_ligand_csv(
        ligands, out_dir / "reference_ligands{}.csv".format(suffix))
    for ref in refs:
        wl = write_worklist(
            ref.compounds,
            wl_dir / "reference_{}{}.csv".format(ref.target.lower(),
                                                 per_target_suffix(which_set)),
            args.pdbqt_dir, seed)
        written.append((str(wl), ref.n))
        if ref.funnel is not None:
            ref.funnel.write_csv(
                out_dir / "funnel_reference_{}{}.csv".format(
                    ref.target.lower(), per_target_suffix(which_set)))

    shared = (shared_compounds(refs[0].compounds, refs[1].compounds)
              if len(refs) == 2 else [])
    if shared:
        with open(out_dir / "reference_shared{}.csv".format(suffix), "w",
                  newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["inchikey"])
            w.writerows([[k] for k in shared])

    n_jobs = sum(r.n for r in refs)
    print(format_summary(refs, shared, n_jobs))
    print()
    print("ไฟล์ที่เขียน")
    print("  {}  ({:,} ลิแกนด์ที่ต้องเตรียม pdbqt)".format(lig_path, len(ligands)))
    for path, n in written:
        print("  {}  ({:,} งาน)".format(path, n))
    if which_set != 1:
        print()
        print("นำเข้าฐานข้อมูลด้วย")
        print("  python -m src.cli load-reference \\")
        print("      --ligands {} \\".format(lig_path))
        print("      --worklists {}".format(" ".join(p for p, _n in written)))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
