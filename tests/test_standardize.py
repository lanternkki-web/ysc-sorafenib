# -*- coding: utf-8 -*-
"""ชุดทดสอบ src/standardize.py"""

from __future__ import annotations

import copy

import pytest

from src.standardize import (
    StandardizationError,
    enumerate_protonation_states,
    standardize_and_protonate,
    standardize_smiles,
    validate_molecule,
)
from rdkit import Chem


@pytest.fixture
def sorafenib(base_config) -> str:
    return base_config["chemistry"]["reference_ligand"]["smiles"]


# ===========================================================================
# การปรับมาตรฐาน
# ===========================================================================

def test_sorafenib_inchikey_matches_recorded(base_config, sorafenib):
    """InChIKey ต้องตรงกับค่ามาตรฐานสากลของซอราเฟนิบ"""
    std = standardize_smiles(sorafenib, base_config)
    assert std.inchikey == base_config["chemistry"]["reference_ligand"]["expected_inchikey"]
    assert std.n_heavy_atoms == 32
    assert std.net_charge == 0


def test_standardization_is_idempotent(base_config, sorafenib):
    """
    ปรับมาตรฐานซ้ำต้องได้ผลเดิม

    สำคัญเพราะข้อมูลอาจถูกปรับมาตรฐานหลายรอบระหว่าง pipeline
    ถ้าผลเปลี่ยนทุกรอบ InChIKey ก็เปลี่ยน -> กันข้อมูลซ้ำไม่ได้ และ cache พัง
    """
    once = standardize_smiles(sorafenib, base_config)
    twice = standardize_smiles(once.smiles, base_config)
    assert once.smiles == twice.smiles
    assert once.inchikey == twice.inchikey


def test_standardization_is_deterministic(base_config, sorafenib):
    """รัน 5 ครั้งต้องได้ผลเดียวกันเป๊ะทุกครั้ง"""
    results = {standardize_smiles(sorafenib, base_config).smiles for _ in range(5)}
    assert len(results) == 1


@pytest.mark.parametrize("raw,expected", [
    ("CCO.Cl", "CCO"),
    ("CC(=O)O.[Na+]", "CC(=O)O"),
    ("c1ccccc1N.Cl.Cl", "Nc1ccccc1"),
])
def test_salts_are_removed(base_config, raw, expected):
    """
    ตัดเกลือและไอออนคู่ออก เหลือเฉพาะตัวยาจริง

    ไอออนคู่ไม่ได้เข้าไปจับกับโปรตีน ถ้าไม่ตัดออก Dimorphite-DL จะไปจัดการ
    โปรตอนของไอออนคู่ด้วย ทำให้ได้ protonation state ที่ไม่เกี่ยวข้องเต็มไปหมด
    """
    std = standardize_smiles(raw, base_config)
    assert std.smiles == expected
    assert any("ตัดเกลือ" in c for c in std.changes)


@pytest.mark.parametrize("a,b", [
    ("O=c1cccc[nH]1", "Oc1ccccn1"),          # 2-pyridone / 2-hydroxypyridine
    ("CC(=O)CC(C)=O", "CC(O)=CC(C)=O"),      # keto / enol
])
def test_tautomers_collapse_to_one_form(base_config, a, b):
    """
    tautomer ที่เป็นสารเดียวกันต้องยุบเหลือรูปเดียว

    ถ้าไม่ยุบ โมเลกุลเดียวกันจะถูกนับเป็นสองตัวในไลบรารี ทำให้จำนวนที่รายงานผิด
    และต้อง dock ซ้ำโดยไม่จำเป็น
    """
    assert standardize_smiles(a, base_config).smiles == standardize_smiles(b, base_config).smiles


@pytest.mark.parametrize("bad", ["", "   ", "ไม่ใช่ SMILES", "C(C)(C)(C)(C)C"])
def test_invalid_input_raises_with_reason(base_config, bad):
    """
    อินพุตที่ใช้ไม่ได้ต้องโยน error พร้อมเหตุผล ไม่ใช่คืน None เงียบ ๆ

    เพราะเราต้องบันทึกลง attrition table ว่าโมเลกุลตกเพราะอะไร
    ('C(C)(C)(C)(C)C' คือคาร์บอนที่มี 5 พันธะ ซึ่งผิดกฎเคมี)
    """
    with pytest.raises(StandardizationError) as exc:
        standardize_smiles(bad, base_config)
    assert str(exc.value)


def test_validate_catches_dummy_atoms():
    """อะตอมว่าง (*) ที่หลงมาจากการต่อชิ้นส่วนของ CReM ต้องถูกจับได้"""
    mol = Chem.MolFromSmiles("*CCO")
    assert mol is not None
    assert any("อะตอมว่าง" in p for p in validate_molecule(mol))


# ===========================================================================
# protonation state ที่ pH 7.4
# ===========================================================================

def test_config_uses_ph_7_4_not_library_default(base_config):
    """
    🔴 เทสต์ล็อกการตัดสินใจ: ค่า pH ใน config ต้องเป็น 7.4 ทั้ง min และ max

    ค่าเริ่มต้นของ Dimorphite-DL เองคือ 6.4-8.4 ซึ่งกว้างเกินไปและให้ผลผิด
    ทางเคมี (ซอราเฟนิบแตกเป็น 8 state รวมถึง urea ที่เสียโปรตอน ทั้งที่
    NH ของ urea มี pKa > 15) อีกทั้งทำให้งาน docking เพิ่มขึ้น 8 เท่า
    จาก 6,644 เป็น 53,152 job

    ถ้าใครมาแก้ค่านี้ในอนาคต เทสต์นี้จะ fail ทันทีพร้อมคำอธิบาย
    """
    cfg = base_config["standardize"]
    assert cfg["ph_min"] == 7.4
    assert cfg["ph_max"] == 7.4


def test_sorafenib_has_single_state_at_ph_7_4(base_config, sorafenib):
    """
    ซอราเฟนิบที่ pH 7.4 ต้องมี state เดียว คือรูปเป็นกลาง

    ถ้าได้มากกว่านี้ แปลว่าช่วง pH ถูกตั้งกว้างเกินไปแล้ว
    """
    states = enumerate_protonation_states(sorafenib, base_config)
    assert len(states) == 1
    assert states[0].net_charge == 0
    assert states[0].label == "pH7.4_s0"


def test_wide_ph_range_would_produce_wrong_chemistry(base_config, sorafenib):
    """
    เอกสารประกอบการตัดสินใจ: แสดงให้เห็นว่าช่วง pH กว้างให้ผลผิดจริง

    พิสูจน์ว่าถ้าใช้ค่าเริ่มต้นของไลบรารี จะได้ state ที่มี urea เสียโปรตอน
    ซึ่งเป็นเคมีที่เป็นไปไม่ได้ที่ pH 7.4
    """
    wide = copy.deepcopy(base_config)
    wide["standardize"]["ph_min"] = 6.4
    wide["standardize"]["ph_max"] = 8.4

    states = enumerate_protonation_states(sorafenib, wide)
    assert len(states) > 1, "ควรแตกหลาย state เมื่อช่วง pH กว้าง"
    # ต้องมีอย่างน้อยหนึ่ง state ที่ไนโตรเจนมีประจุลบ (urea เสียโปรตอน = ผิด)
    assert any("[N-]" in s.smiles for s in states)
    assert any(s.net_charge < 0 for s in states)


@pytest.mark.parametrize("smiles,label,expect_charge", [
    ("CC(=O)O", "กรดอะซิติก pKa~4.8 ที่ pH 7.4 ต้องเสียโปรตอน", -1),
    ("CCN", "เอมีน pKa~10.6 ที่ pH 7.4 ต้องรับโปรตอน", +1),
])
def test_ionisable_groups_get_correct_charge(base_config, smiles, label, expect_charge):
    """หมู่ที่แตกตัวได้ต้องได้ประจุถูกต้องตาม pKa เทียบกับ pH 7.4"""
    states = enumerate_protonation_states(smiles, base_config)
    assert any(s.net_charge == expect_charge for s in states), \
        "{}: ได้ {}".format(label, [(s.smiles, s.net_charge) for s in states])


def test_protonation_labels_are_stable_across_runs(base_config):
    """
    ป้าย s0, s1, ... ต้องคงที่ทุกครั้งที่รัน

    เพราะป้ายนี้ถูกใช้เป็นคีย์ในตาราง structures (molecule_id, protonation_state)
    ถ้าป้ายสลับกันระหว่างการรัน ข้อมูลเดิมกับข้อมูลใหม่จะชี้คนละ state กัน
    ทำให้ตรวจสอบย้อนหลังไม่ได้
    """
    runs = [
        [(s.label, s.smiles) for s in enumerate_protonation_states("c1cnc[nH]1", base_config)]
        for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]
    labels = [lbl for lbl, _ in runs[0]]
    assert labels == sorted(labels)


def test_standardize_and_protonate_together(base_config):
    """ตรวจว่าทำครบทั้งสองขั้นตามลำดับที่ถูกต้อง: ปรับมาตรฐานก่อน แล้วค่อย protonate"""
    std, states = standardize_and_protonate("CC(=O)O.[Na+]", base_config)
    assert std.smiles == "CC(=O)O"          # ตัดโซเดียมออกแล้ว
    assert len(states) >= 1
    # ทุก state ต้องมี InChIKey และป้ายที่ไม่ซ้ำกัน
    assert len({s.label for s in states}) == len(states)
    assert all(s.inchikey for s in states)


# ===========================================================================
# ความเข้ากันได้กับโค้ดเดิมที่สร้างไลบรารีจริง
# ===========================================================================

def _legacy_standardize(smiles: str) -> str:
    """
    ทำซ้ำขั้นตอนการปรับมาตรฐานของ legacy/generate_library.py แบบบรรทัดต่อบรรทัด

    นี่คือโค้ดที่สร้างไลบรารี 3,864 โมเลกุล (ผ่านกรองเหลือ 3,322) ที่ตรวจแล้ว
    และกำลังจะส่งให้ผู้เชี่ยวชาญ ถ้าโมดูลใหม่ให้ผลต่างจากนี้แม้แต่โมเลกุลเดียว
    แปลว่าไลบรารีที่ import เข้ามาจะมีความหมายเปลี่ยนไปโดยไม่มีใครรู้
    """
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    mol = rdMolStandardize.Cleanup(mol)
    mol = rdMolStandardize.FragmentParent(mol)
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


@pytest.mark.parametrize("smiles", [
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",  # ซอราเฟนิบ
    "COc1ccc(NC(=O)Nc2ccc(Cl)c(C(F)(F)F)c2)cc1",                  # อนุพันธ์ diaryl urea
    "CCO.Cl",                     # เกลือ
    "CC(=O)[O-]",                 # กรดที่แตกตัวมาแล้ว
    "CC[NH3+]",                   # เอมีนที่รับโปรตอนมาแล้ว
    "[NH3+]CC(=O)[O-]",           # zwitterion
    "Oc1ccccn1",                  # tautomer
    "c1ccccc1N.Cl.Cl",            # เกลือหลายชิ้น
])
def test_matches_legacy_standardization(base_config, smiles):
    """
    🔴 เทสต์ความเข้ากันได้: ผลของโมดูลใหม่ต้องตรงกับโค้ดเดิมทุกกรณี

    โมดูลใหม่เขียนขึ้นใหม่ทั้งหมด แต่ต้องให้ผลเหมือนเดิมเป๊ะ เพื่อให้
    ไลบรารีที่สร้างไว้แล้วกับที่จะสร้างใหม่เทียบกันได้อย่างมีความหมาย
    """
    assert standardize_smiles(smiles, base_config).smiles == _legacy_standardize(smiles)


def test_uncharge_gives_same_key_for_same_substance(base_config):
    """
    ทำให้เป็นกลางก่อน -> สารเดียวกันที่เขียนประจุมาคนละแบบได้ InChIKey เดียวกัน

    ถ้าไม่มีขั้นนี้ กรดอะซิติกที่เขียนมาเป็น CC(=O)O กับ CC(=O)[O-] จะถูกนับ
    เป็นคนละโมเลกุล ทำให้กันข้อมูลซ้ำไม่ได้ และ content-addressed cache
    ก็ miss ทั้งที่ควร hit (ต้อง dock ซ้ำโดยไม่จำเป็น)
    """
    neutral = standardize_smiles("CC(=O)O", base_config)
    anion = standardize_smiles("CC(=O)[O-]", base_config)
    assert neutral.smiles == anion.smiles
    assert neutral.inchikey == anion.inchikey
    assert neutral.net_charge == 0


def test_uncharge_then_protonate_is_the_right_order(base_config):
    """
    ลำดับที่ถูกคือ ทำให้เป็นกลางก่อน แล้วค่อยให้ pH ตัดสินประจุ

    ไม่ว่าอินพุตจะเขียนประจุมาแบบไหน ผลสุดท้ายที่ pH 7.4 ต้องเหมือนกัน
    เพราะ pH เป็นตัวตัดสิน ไม่ใช่วิธีเขียนของแหล่งข้อมูล
    """
    from_neutral = standardize_and_protonate("CC(=O)O", base_config)[1]
    from_anion = standardize_and_protonate("CC(=O)[O-]", base_config)[1]

    assert [s.smiles for s in from_neutral] == [s.smiles for s in from_anion]
    # ที่ pH 7.4 กรดอะซิติก (pKa ~4.8) ต้องอยู่ในรูปเสียโปรตอน
    assert any(s.net_charge == -1 for s in from_neutral)
