# -*- coding: utf-8 -*-
"""
standardize.py — ปรับมาตรฐานโครงสร้างโมเลกุล และกำหนด protonation state ที่ pH 7.4

ทำไมต้องปรับมาตรฐานก่อนทำอย่างอื่น
---------------------------------------------------------------------------
โมเลกุลตัวเดียวกันเขียนเป็น SMILES ได้หลายแบบ และมีรูปแบบที่ "เป็นโมเลกุลเดียวกัน
ในทางเคมี" แต่เขียนต่างกันอยู่หลายกรณี เช่น

  1. tautomer  - ไฮโดรเจนย้ายตำแหน่งได้ เช่น keto ⇄ enol เป็นสารเดียวกัน
                 ถ้าไม่จัดให้เป็นรูปเดียว เราจะนับโมเลกุลเดียวกันเป็นคนละตัว
                 ทำให้ไลบรารีมีของซ้ำโดยไม่รู้ตัว และ cache ก็จะ miss ทั้งที่ควร hit
  2. เกลือ      - สารบางตัวมาพร้อมไอออนคู่ เช่น .HCl ซึ่งไม่ใช่ส่วนที่จับกับโปรตีน
                 ต้องตัดทิ้งเหลือเฉพาะตัวยาจริง
  3. ประจุ      - รูปแบบการเขียนประจุที่ต่างกันแต่หมายถึงสิ่งเดียวกัน

การปรับมาตรฐานทำให้ "โมเลกุลเดียวกัน = SMILES เดียวกัน = InChIKey เดียวกัน" เสมอ
ซึ่งเป็นรากฐานของทั้งการกันข้อมูลซ้ำและ content-addressed cache ในฐานข้อมูล

ทำไมต้องกำหนด protonation state
---------------------------------------------------------------------------
ในร่างกายคนที่ pH 7.4 โมเลกุลไม่ได้อยู่ในรูปเป็นกลางเสมอไป หมู่กรดอาจเสียโปรตอน
เป็นประจุลบ หมู่เบสอาจรับโปรตอนเป็นประจุบวก ประจุมีผลโดยตรงต่อการจับกับโปรตีน
เพราะแรงดึงดูดไฟฟ้าสถิตเป็นองค์ประกอบสำคัญของพลังงานการจับ

ถ้า dock ในรูปที่ผิดจากความจริง คะแนนที่ได้ก็ไม่สะท้อนความเป็นจริง
โมเลกุลที่มี pKa ใกล้ 7.4 อาจอยู่ได้ทั้งสองรูปพร้อมกันในสัดส่วนใกล้เคียงกัน
กรณีนี้เราเก็บไว้ทุกรูป แล้ว dock ทั้งหมด สุดท้ายใช้คะแนนที่ดีที่สุด
เป็นตัวแทนของโมเลกุลนั้น (ตามข้อเสนอโครงงานตอนที่ 1 ข้อ 3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.inchi import MolToInchiKey

# RDKit พ่นคำเตือนเยอะมากเวลาเจอโมเลกุลแปลก ๆ ซึ่งเราจัดการเองอยู่แล้ว
# ปิดไว้เพื่อให้ log ของเราอ่านออก แต่ "ไม่ปิดการตรวจสอบ" ใด ๆ ทั้งสิ้น
RDLogger.DisableLog("rdApp.*")


@dataclass
class StandardizedMolecule:
    """โมเลกุลที่ผ่านการปรับมาตรฐานแล้ว"""
    input_smiles: str
    smiles: str          # canonical SMILES หลังปรับมาตรฐาน
    inchikey: str        # รหัสมาตรฐานสากล ใช้เป็นคีย์กันซ้ำข้ามเครื่อง
    net_charge: int
    n_heavy_atoms: int
    formula: str
    changes: list[str] = field(default_factory=list)   # บันทึกว่าแก้อะไรไปบ้าง


@dataclass
class ProtonationState:
    """protonation state หนึ่งรูปของโมเลกุลหนึ่งตัว"""
    label: str           # 'pH7.4_s0', 'pH7.4_s1', ...
    smiles: str
    inchikey: str
    net_charge: int


class StandardizationError(ValueError):
    """โมเลกุลนี้ปรับมาตรฐานไม่ได้ พร้อมเหตุผลที่อ่านเข้าใจได้"""


# ===========================================================================
# การปรับมาตรฐาน
# ===========================================================================

def standardize_smiles(smiles: str, config: Mapping[str, Any]) -> StandardizedMolecule:
    """
    ปรับ SMILES หนึ่งตัวให้อยู่ในรูปมาตรฐาน

    ขั้นตอนเรียงตามข้อเสนอโครงงานตอนที่ 1 ข้อ 3:
      1. อ่านและตรวจความถูกต้องทางเคมี (valence, อะตอม, พันธะ)
      2. Cleanup ของ RDKit - จัดรูปแบบหมู่ฟังก์ชันให้เป็นมาตรฐาน แยกโลหะ จัด stereo
      3. เลือกชิ้นส่วนใหญ่ที่สุด - ตัดเกลือและไอออนคู่ทิ้ง
      4. เลือก canonical tautomer - ให้ tautomer ทุกแบบยุบเหลือรูปเดียว
      5. สร้าง canonical SMILES + InChIKey

    โยน StandardizationError พร้อมเหตุผล ถ้าโมเลกุลใช้ไม่ได้
    (ไม่คืน None เฉย ๆ เพราะเราต้องบันทึกลง attrition table ว่าตกเพราะอะไร)
    """
    cfg = config["standardize"]
    changes: list[str] = []

    if not smiles or not smiles.strip():
        raise StandardizationError("SMILES ว่าง")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise StandardizationError("RDKit อ่าน SMILES ไม่ได้ หรือโครงสร้างผิดกฎเคมี")
    if mol.GetNumHeavyAtoms() == 0:
        raise StandardizationError("ไม่มีอะตอมหนักเลย")

    try:
        mol = rdMolStandardize.Cleanup(mol)
    except Exception as exc:                      # pragma: no cover
        raise StandardizationError("Cleanup ล้มเหลว: {}".format(exc)) from exc
    if mol is None:
        raise StandardizationError("Cleanup คืนค่าว่าง")

    if cfg.get("keep_largest_fragment", True):
        n_frags_before = len(Chem.GetMolFrags(mol))
        # ใช้ FragmentParent ตัวเดียวกับ legacy/generate_library.py
        # (ทำงานครบกว่า LargestFragmentChooser เพราะ cleanup ซ้ำให้ด้วยหลังตัดชิ้นส่วน)
        mol = rdMolStandardize.FragmentParent(mol)
        if mol is None:
            raise StandardizationError("เลือกชิ้นส่วนหลักไม่สำเร็จ")
        if n_frags_before > 1:
            changes.append("ตัดเกลือ/ไอออนคู่ออก {} ชิ้น".format(n_frags_before - 1))

    if cfg.get("uncharge", True):
        # ทำให้เป็นกลางก่อน แล้วค่อยให้ Dimorphite-DL ตัดสินประจุตาม pH 7.4
        #
        # ทำไมลำดับนี้ถึงสำคัญ
        # ------------------------------------------------------------------
        # ถ้าไม่ทำให้เป็นกลางก่อน ประจุที่ติดมากับอินพุตจะกลายเป็นส่วนหนึ่งของ
        # "รูปมาตรฐาน" ไปด้วย กรดอะซิติกที่เขียนมาเป็น CC(=O)O กับที่เขียนมาเป็น
        # CC(=O)[O-] จะได้ InChIKey คนละตัว ทั้งที่เป็นสารเดียวกัน
        # => กันข้อมูลซ้ำไม่ได้ และ content-addressed cache ก็ miss ทั้งที่ควร hit
        #
        # การทำให้เป็นกลางก่อนจึงให้จุดตั้งต้นที่คงที่เสมอ ไม่ว่าแหล่งข้อมูลจะ
        # เขียนประจุมาแบบไหน แล้วค่อยให้ pH 7.4 เป็นตัวตัดสินประจุจริงในขั้นถัดไป
        #
        # ตรงกับ legacy/generate_library.py ซึ่งเป็นโค้ดที่สร้างไลบรารี 3,864 ตัว
        before_charge = Chem.GetFormalCharge(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        if mol is None:
            raise StandardizationError("ทำให้เป็นกลางไม่สำเร็จ")
        if Chem.GetFormalCharge(mol) != before_charge:
            changes.append("ทำให้เป็นกลาง (ประจุ {:+d} -> {:+d})".format(
                before_charge, Chem.GetFormalCharge(mol)))

    if cfg.get("canonical_tautomer", True):
        before = Chem.MolToSmiles(mol)
        try:
            mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        except Exception as exc:                  # pragma: no cover
            raise StandardizationError("จัด tautomer ล้มเหลว: {}".format(exc)) from exc
        if mol is None:
            raise StandardizationError("จัด tautomer คืนค่าว่าง")
        if Chem.MolToSmiles(mol) != before:
            changes.append("เปลี่ยนเป็น canonical tautomer")

    problems = validate_molecule(mol)
    if problems:
        raise StandardizationError("; ".join(problems))

    return StandardizedMolecule(
        input_smiles=smiles,
        smiles=Chem.MolToSmiles(mol),
        inchikey=MolToInchiKey(mol),
        net_charge=Chem.GetFormalCharge(mol),
        n_heavy_atoms=mol.GetNumHeavyAtoms(),
        formula=rdMolDescriptors.CalcMolFormula(mol),
        changes=changes,
    )


def validate_molecule(mol: Chem.Mol) -> list[str]:
    """
    ตรวจความถูกต้องทางเคมีขั้นพื้นฐาน คืนรายการปัญหาที่พบ (ว่าง = ผ่าน)

    ตรวจ valence เป็นหลัก เพราะ CReM ต่อชิ้นส่วนเข้าด้วยกันโดยอัตโนมัติ
    จึงมีโอกาสสร้างโครงสร้างที่พันธะเกินกว่าที่อะตอมนั้นรับได้
    เช่น คาร์บอนที่มี 5 พันธะ ซึ่งไม่มีอยู่จริงในธรรมชาติ
    """
    problems: list[str] = []
    try:
        Chem.SanitizeMol(Chem.Mol(mol))
    except Exception as exc:
        problems.append("sanitize ไม่ผ่าน: {}".format(exc))

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            problems.append("มีอะตอมว่าง (dummy atom) ที่ตำแหน่ง {}".format(atom.GetIdx()))
            break

    if mol.GetNumHeavyAtoms() == 0:
        problems.append("ไม่มีอะตอมหนัก")
    return problems


# ===========================================================================
# protonation state ที่ pH 7.4
# ===========================================================================

def enumerate_protonation_states(
    smiles: str, config: Mapping[str, Any]
) -> list[ProtonationState]:
    """
    หา protonation state ทุกรูปที่เป็นไปได้ที่ pH ตาม config

    🔴 ค่า ph_min / ph_max ต้องมาจาก config เท่านั้น และตั้งไว้ที่ 7.4 ทั้งคู่
    ค่าเริ่มต้นของ Dimorphite-DL เองคือ 6.4-8.4 ซึ่ง "กว้างเกินไป" และให้ผลผิด
    ทางเคมี เช่น ซอราเฟนิบจะแตกเป็น 8 รูป รวมถึงรูปที่ urea เสียโปรตอนเป็น [N-]
    ทั้งที่ NH ของ urea มี pKa สูงกว่า 15 จึงไม่มีทางเสียโปรตอนที่ pH 7.4
    นอกจากผิดทางเคมีแล้วยังทำให้จำนวนงาน docking เพิ่มขึ้น 8 เท่าโดยเปล่าประโยชน์

    เรียงผลลัพธ์ตาม SMILES เสมอ เพื่อให้ป้าย s0, s1, ... คงที่ทุกครั้งที่รัน
    ถ้าไม่เรียง ป้ายอาจสลับกันระหว่างการรันสองครั้ง ทำให้ตรวจสอบย้อนหลังไม่ได้
    """
    from dimorphite_dl import protonate_smiles

    cfg = config["standardize"]
    ph_min = float(cfg["ph_min"])
    ph_max = float(cfg["ph_max"])

    raw = protonate_smiles(
        smiles,
        ph_min=ph_min,
        ph_max=ph_max,
        precision=float(cfg.get("dimorphite_precision", 1.0)),
        max_variants=int(cfg.get("max_protonation_variants", 128)),
        validate_output=True,
    )

    # ยุบรูปที่ซ้ำกันหลังแปลงเป็น canonical SMILES แล้วเรียงให้คงที่
    seen: dict[str, Chem.Mol] = {}
    for s in raw:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        seen.setdefault(Chem.MolToSmiles(m), m)

    if not seen:
        raise StandardizationError("หา protonation state ไม่ได้เลยสำหรับ {}".format(smiles))

    label_ph = ("{:g}".format(ph_min) if ph_min == ph_max
                else "{:g}-{:g}".format(ph_min, ph_max))

    states: list[ProtonationState] = []
    for i, canon in enumerate(sorted(seen)):
        m = seen[canon]
        states.append(ProtonationState(
            label="pH{}_s{}".format(label_ph, i),
            smiles=canon,
            inchikey=MolToInchiKey(m),
            net_charge=Chem.GetFormalCharge(m),
        ))
    return states


def standardize_and_protonate(
    smiles: str, config: Mapping[str, Any]
) -> tuple[StandardizedMolecule, list[ProtonationState]]:
    """
    ทำครบทั้งสองขั้นในฟังก์ชันเดียว: ปรับมาตรฐาน -> หา protonation state

    ลำดับสำคัญ: ต้องปรับมาตรฐาน "ก่อน" หา protonation state เสมอ
    เพราะถ้าโมเลกุลยังมีเกลือติดอยู่ Dimorphite-DL จะไปจัดการโปรตอนของเกลือด้วย
    ทำให้ได้ state ที่ไม่เกี่ยวข้องเต็มไปหมด
    """
    std = standardize_smiles(smiles, config)
    states = enumerate_protonation_states(std.smiles, config)
    return std, states
