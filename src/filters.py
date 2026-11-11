# -*- coding: utf-8 -*-
"""
filters.py — คัดกรองคุณสมบัติทางเคมีเบื้องต้นของโมเลกุลที่สร้างขึ้น

แบ่งเป็นสองกลุ่มชัดเจน ห้ามปนกัน
---------------------------------------------------------------------------
กลุ่มที่ 1 "ใช้ตัดออกจริง"  - Lipinski (ผิดได้ไม่เกิน 1 ข้อ), PAINS, Brenk
กลุ่มที่ 2 "คำนวณเก็บไว้เฉย ๆ" - QED, SA score, Tanimoto เทียบซอราเฟนิบ

ทำไมกลุ่มที่ 2 ถึงไม่ใช้ตัดออก
---------------------------------------------------------------------------
เพราะค่าเหล่านี้ไม่มีเกณฑ์ตายตัวที่ยอมรับกันเป็นสากล การตั้งเส้นแบ่งเองแล้วตัด
โมเลกุลทิ้งจะเป็นการใส่อคติของเราเข้าไปในผลลัพธ์ เราจึงเก็บค่าไว้เป็นข้อมูล
ประกอบการวิเคราะห์ในขั้นจัดอันดับแทน (ตามที่ข้อเสนอโครงงานกำหนดไว้)

เหตุผลของเกณฑ์ Lipinski "ผิดได้ไม่เกิน 1 ข้อ"
---------------------------------------------------------------------------
Rule of Five ดั้งเดิมของ Lipinski เองก็ระบุว่ายอมให้ผิดได้ 1 ข้อ และกรณีนี้
สำคัญมากกับโครงงานนี้โดยเฉพาะ เพราะ **ซอราเฟนิบเองมี cLogP = 5.55 ซึ่งเกิน 5**
ถ้าใช้เกณฑ์เข้มว่าห้ามผิดเลย สารตั้งต้นของเราเองก็จะตกเกณฑ์ไปด้วย
ซึ่งไม่สมเหตุสมผล เพราะซอราเฟนิบเป็นยาที่ใช้รักษาคนจริง

ผลข้างเคียงที่ต้องรายงานตรง ๆ ในรายงาน: อนุพันธ์ที่สร้างได้มี cLogP มัธยฐาน 6.28
ซึ่งสูงกว่าซอราเฟนิบอีก นี่เป็นข้อจำกัดของงาน ไม่ใช่สิ่งที่ควรซ่อน
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Mapping

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator
from rdkit.Chem import FilterCatalog
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


@dataclass
class MolecularProperties:
    """คุณสมบัติทั้งหมดที่คำนวณได้ของโมเลกุลหนึ่งตัว"""
    mw: float
    clogp: float
    hbd: int
    hba: int
    tpsa: float
    n_rotatable: int
    n_rings: int
    n_heavy_atoms: int
    formula: str
    # โครงสร้างแกนแบบ Bemis-Murcko = เอาหมู่แทนที่ออกเหลือแต่วงและสะพานเชื่อม
    # ใช้แบ่งชุด calibration/test 80/20 ในข้อ 4 โดยไม่ให้ scaffold เดียวกัน
    # อยู่ทั้งสองชุด (ไม่งั้นโมเดลจะเหมือนเคยเห็นข้อสอบมาก่อน = ประเมินเกินจริง)
    murcko_scaffold: str
    # กลุ่มที่คำนวณเก็บไว้ ไม่ใช้ตัดออก
    qed: float
    sa_score: float
    tanimoto_to_reference: float
    tanimoto_band: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FilterResult:
    """ผลการคัดกรองของโมเลกุลหนึ่งตัว"""
    passed: bool
    properties: MolecularProperties
    lipinski_violations: list[str]
    pains_alerts: list[str]
    brenk_alerts: list[str]
    reject_reason: str | None = None


# ===========================================================================
# เครื่องมือที่สร้างครั้งเดียวแล้วใช้ซ้ำ (แพงเกินกว่าจะสร้างใหม่ทุกโมเลกุล)
# ===========================================================================

@lru_cache(maxsize=1)
def _sascorer():
    """
    SA score (synthetic accessibility) อยู่ในโฟลเดอร์ Contrib ของ RDKit
    ไม่ได้ติดตั้งเป็นโมดูลปกติ จึงต้องเพิ่ม path เข้าไปเองก่อน import
    """
    from rdkit.Chem import RDConfig
    path = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if path not in sys.path:
        sys.path.append(path)
    import sascorer  # type: ignore
    return sascorer


@lru_cache(maxsize=4)
def _filter_catalog(kind: str) -> FilterCatalog.FilterCatalog:
    """
    สร้างชุดตัวกรองโครงสร้าง

    PAINS = Pan-Assay INterference compoundS โครงสร้างที่มักให้ "ผลบวกลวง"
            ในการทดสอบทางชีวภาพ คือดูเหมือนออกฤทธิ์แต่จริง ๆ ไปรบกวนการวัด
    Brenk = หมู่ฟังก์ชันที่ไวเกินไป ไม่เสถียร หรือมีแนวโน้มเป็นพิษ
    """
    params = FilterCatalog.FilterCatalogParams()
    cats = FilterCatalog.FilterCatalogParams.FilterCatalogs
    if kind == "pains":
        params.AddCatalog(cats.PAINS)
    elif kind == "brenk":
        params.AddCatalog(cats.BRENK)
    else:                                          # pragma: no cover
        raise ValueError("ไม่รู้จักชุดตัวกรอง: {}".format(kind))
    return FilterCatalog.FilterCatalog(params)


@lru_cache(maxsize=8)
def _morgan_generator(radius: int, n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def reference_fingerprint(config: Mapping[str, Any]):
    """ลายนิ้วมือโมเลกุลของซอราเฟนิบ ใช้เป็นตัวตั้งในการวัดความคล้าย"""
    fcfg = config["filters"]
    smiles = config["chemistry"]["reference_ligand"]["smiles"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:                                # pragma: no cover
        raise ValueError("SMILES ของสารอ้างอิงใน config ผิด")
    gen = _morgan_generator(int(fcfg["morgan_radius"]), int(fcfg["morgan_bits"]))
    return gen.GetFingerprint(mol)


# ===========================================================================
# การคำนวณคุณสมบัติ
# ===========================================================================

def compute_properties(
    mol: Chem.Mol, config: Mapping[str, Any], ref_fp=None
) -> MolecularProperties:
    """คำนวณคุณสมบัติทั้งหมดของโมเลกุลหนึ่งตัว"""
    fcfg = config["filters"]
    if ref_fp is None:
        ref_fp = reference_fingerprint(config)

    gen = _morgan_generator(int(fcfg["morgan_radius"]), int(fcfg["morgan_bits"]))
    tanimoto = DataStructs.TanimotoSimilarity(ref_fp, gen.GetFingerprint(mol))

    return MolecularProperties(
        mw=Descriptors.MolWt(mol),
        clogp=Crippen.MolLogP(mol),
        hbd=Lipinski.NumHDonors(mol),
        hba=Lipinski.NumHAcceptors(mol),
        tpsa=Descriptors.TPSA(mol),
        n_rotatable=Lipinski.NumRotatableBonds(mol),
        n_rings=rdMolDescriptors.CalcNumRings(mol),
        n_heavy_atoms=mol.GetNumHeavyAtoms(),
        formula=rdMolDescriptors.CalcMolFormula(mol),
        murcko_scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
        qed=QED.qed(mol),
        sa_score=_sascorer().calculateScore(mol),
        tanimoto_to_reference=tanimoto,
        tanimoto_band=tanimoto_band(tanimoto, config),
    )


def tanimoto_band(value: float, config: Mapping[str, Any]) -> str:
    """
    แบ่งความคล้ายกับซอราเฟนิบเป็น 3 ระดับตามข้อเสนอโครงงาน

    ใช้ประกอบการวิเคราะห์ว่า "อนุพันธ์ที่คล้ายต้นแบบมาก กับคล้ายน้อย
    ให้ผลการจัดอันดับต่างกันไหม" ไม่ได้ใช้ตัดโมเลกุลออก
    """
    bands = config["filters"]["tanimoto_bands"]
    if value < float(bands["low_below"]):
        return "low"
    if value < float(bands["medium_below"]):
        return "medium"
    return "high"


# ===========================================================================
# ตัวกรองที่ใช้ตัดออกจริง
# ===========================================================================

def lipinski_violations(props: MolecularProperties, config: Mapping[str, Any]) -> list[str]:
    """คืนรายชื่อข้อที่ละเมิด Rule of Five (ว่าง = ไม่ผิดเลย)"""
    lp = config["filters"]["lipinski"]
    checks = [
        ("MW>{:g}".format(float(lp["max_mw"])), props.mw > float(lp["max_mw"])),
        ("logP>{:g}".format(float(lp["max_logp"])), props.clogp > float(lp["max_logp"])),
        ("HBD>{:d}".format(int(lp["max_hbd"])), props.hbd > int(lp["max_hbd"])),
        ("HBA>{:d}".format(int(lp["max_hba"])), props.hba > int(lp["max_hba"])),
    ]
    return [name for name, violated in checks if violated]


def structural_alerts(mol: Chem.Mol, kind: str) -> list[str]:
    """คืนชื่อ alert ที่ตรวจพบจากชุดตัวกรองที่ระบุ"""
    catalog = _filter_catalog(kind)
    return sorted({m.GetDescription() for m in catalog.GetMatches(mol)})


def apply_filters(
    mol_or_smiles: Chem.Mol | str,
    config: Mapping[str, Any],
    ref_fp=None,
) -> FilterResult:
    """
    คัดกรองโมเลกุลหนึ่งตัวแบบครบวงจร

    ลำดับการตัด: Lipinski -> PAINS -> Brenk
    เหตุผลที่เรียงแบบนี้: Lipinski คำนวณเร็วที่สุด (แค่นับอะตอม) ส่วนการค้นหา
    โครงสร้างย่อยของ PAINS/Brenk ต้องเทียบ pattern หลายร้อยแบบ ช้ากว่ามาก
    ตัดตัวที่ตกง่าย ๆ ออกก่อนจึงประหยัดเวลารวมได้มาก

    reject_reason บันทึกเหตุผลข้อแรกที่ทำให้ตก เพื่อนำไปสรุปใน attrition table
    """
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        raise ValueError("อ่านโมเลกุลไม่ได้: {!r}".format(mol_or_smiles))

    fcfg = config["filters"]
    props = compute_properties(mol, config, ref_fp=ref_fp)

    violations = lipinski_violations(props, config)
    max_viol = int(fcfg["lipinski"]["max_violations"])

    pains = structural_alerts(mol, "pains") if fcfg.get("use_pains", True) else []
    brenk = structural_alerts(mol, "brenk") if fcfg.get("use_brenk", True) else []

    reason: str | None = None
    if len(violations) > max_viol:
        reason = "ละเมิด Lipinski {} ข้อ (ยอมได้ {}): {}".format(
            len(violations), max_viol, ", ".join(violations))
    elif pains:
        reason = "ติด PAINS: {}".format(", ".join(pains))
    elif brenk:
        reason = "ติด Brenk: {}".format(", ".join(brenk))

    return FilterResult(
        passed=reason is None,
        properties=props,
        lipinski_violations=violations,
        pains_alerts=pains,
        brenk_alerts=brenk,
        reject_reason=reason,
    )


def has_scaffold(mol_or_smiles: Chem.Mol | str, config: Mapping[str, Any]) -> bool:
    """
    ตรวจว่าโมเลกุลยังมีแกน diaryl urea ครบอยู่ไหม

    สำคัญมาก เพราะทั้งโครงงานตั้งอยู่บนสมมติฐานว่าอนุพันธ์ทุกตัว "คงแกนเดิมไว้"
    ถ้าแกนหายไป โมเลกุลนั้นไม่ใช่อนุพันธ์ของซอราเฟนิบอีกต่อไป
    และผลการเปรียบเทียบทั้งหมดก็ใช้ไม่ได้
    """
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        return False
    patt = _scaffold_pattern(config["chemistry"]["scaffold"]["smarts"])
    return mol.HasSubstructMatch(patt)


@lru_cache(maxsize=4)
def _scaffold_pattern(smarts: str) -> Chem.Mol:
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:                               # pragma: no cover
        raise ValueError("SMARTS ของแกนใน config ผิด: {}".format(smarts))
    return patt


def scaffold_atom_indices(
    mol_or_smiles: Chem.Mol | str, config: Mapping[str, Any]
) -> tuple[int, ...]:
    """
    คืนดัชนีอะตอมที่เป็นส่วนของแกน

    ใช้ส่งให้ CReM เป็น protected_ids เพื่อสั่งว่า "ห้ามแตะอะตอมเหล่านี้"
    คืน tuple ว่างถ้าไม่พบแกน
    """
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        return ()
    patt = _scaffold_pattern(config["chemistry"]["scaffold"]["smarts"])
    match = mol.GetSubstructMatch(patt)
    return tuple(sorted(match))
