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
