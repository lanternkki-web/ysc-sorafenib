# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/filters.py

หัวใจของชุดนี้คือ **known-answer test จากซอราเฟนิบ**
ซอราเฟนิบเป็นยาจริงที่มีค่าคุณสมบัติตีพิมพ์ไว้แล้ว และทีมได้คำนวณไว้เองบนเครื่อง
จนได้ cLogP = 5.55 บันทึกไว้ใน CLAUDE.md ถ้าโค้ดเราคำนวณได้ตรงกับค่านั้น
แปลว่าชุดคำนวณ descriptor ของเราเชื่อถือได้ และผลที่คำนวณบนคลาวด์กับบนเครื่อง
ของทีมจะตรงกัน ซึ่งจำเป็นมากเพราะงานนี้รันข้ามเครื่อง
"""

from __future__ import annotations

import pytest
from rdkit import Chem

from src.filters import (
    MolecularProperties,
    apply_filters,
    compute_properties,
    has_scaffold,
    lipinski_violations,
    scaffold_atom_indices,
    structural_alerts,
    tanimoto_band,
)


@pytest.fixture
def sorafenib(base_config) -> str:
    return base_config["chemistry"]["reference_ligand"]["smiles"]


# ===========================================================================
# known-answer: ซอราเฟนิบ
# ===========================================================================

def test_sorafenib_descriptors_match_recorded_values(base_config, sorafenib):
    """
    ค่าที่คำนวณได้ต้องตรงกับที่บันทึกไว้ใน CLAUDE.md

    ถ้าเทสต์นี้ fail บนเครื่องใดเครื่องหนึ่ง แปลว่า RDKit คนละเวอร์ชันกัน
    หรือติดตั้งไม่สมบูรณ์ => ผลการคัดกรองข้ามเครื่องจะเทียบกันไม่ได้
    """
    ref = base_config["chemistry"]["reference_ligand"]
    props = compute_properties(Chem.MolFromSmiles(sorafenib), base_config)

    assert props.mw == pytest.approx(float(ref["expected_mw"]), abs=0.05)
    assert props.clogp == pytest.approx(float(ref["expected_clogp"]), abs=0.01)
    assert props.formula == "C21H16ClF3N4O3"
    assert props.hbd == 3
    assert props.hba == 4


def test_sorafenib_passes_all_filters(base_config, sorafenib):
    """
    สารตั้งต้นของโครงงานต้องผ่านตัวกรองของตัวเอง

    ถ้าซอราเฟนิบตกเกณฑ์ที่เราตั้งเอง แปลว่าเกณฑ์นั้นเข้มเกินจริง
    เพราะซอราเฟนิบเป็นยาที่ใช้รักษาผู้ป่วยมะเร็งตับจริง ๆ
    """
    result = apply_filters(sorafenib, base_config)
    assert result.passed, "ซอราเฟนิบตกเกณฑ์: {}".format(result.reject_reason)
    assert result.pains_alerts == []
    assert result.brenk_alerts == []


def test_sorafenib_has_exactly_one_lipinski_violation(base_config, sorafenib):
    """
    ซอราเฟนิบผิด Lipinski พอดี 1 ข้อ คือ cLogP 5.55 > 5

    นี่คือเหตุผลทั้งหมดที่ต้องตั้ง max_violations = 1
    เทสต์นี้จึงเป็นเอกสารประกอบการตัดสินใจไปในตัว ไม่ใช่แค่การตรวจโค้ด
    """
    props = compute_properties(Chem.MolFromSmiles(sorafenib), base_config)
    violations = lipinski_violations(props, base_config)
    assert violations == ["logP>5"]


def test_strict_lipinski_would_reject_sorafenib(base_config, sorafenib):
    """
    พิสูจน์ว่าถ้าใช้เกณฑ์เข้ม (ห้ามผิดเลย) ซอราเฟนิบจะตกเกณฑ์

    เทสต์นี้มีไว้เพื่อ "ล็อกการตัดสินใจ" ไม่ให้ใครมาเปลี่ยน max_violations
    เป็น 0 ในอนาคตโดยไม่รู้ผลกระทบ
    """
    import copy
    strict = copy.deepcopy(base_config)
    strict["filters"]["lipinski"]["max_violations"] = 0

    assert apply_filters(sorafenib, strict).passed is False
    assert apply_filters(sorafenib, base_config).passed is True


def test_sorafenib_tanimoto_to_itself_is_one(base_config, sorafenib):
    props = compute_properties(Chem.MolFromSmiles(sorafenib), base_config)
    assert props.tanimoto_to_reference == pytest.approx(1.0)
    assert props.tanimoto_band == "high"


# ===========================================================================
# แกน diaryl urea
# ===========================================================================

def test_scaffold_matches_sorafenib_with_16_atoms(base_config, sorafenib):
    """
    แกนต้อง match ซอราเฟนิบได้ 16 อะตอมพอดี เหลือ 16 อะตอมให้ดัดแปลง

    ตรงกับที่ออกแบบไว้ใน CLAUDE.md ว่า "แกน diaryl urea 16 อะตอม ล็อกไว้,
    ดัดแปลงได้ 16 อะตอม" ตัวเลขนี้จะถูกส่งให้ CReM เป็น protected_ids
    """
    assert has_scaffold(sorafenib, base_config)
    idx = scaffold_atom_indices(sorafenib, base_config)
    assert len(idx) == int(base_config["chemistry"]["scaffold"]["expected_atoms"]) == 16

    mol = Chem.MolFromSmiles(sorafenib)
    assert mol.GetNumHeavyAtoms() == 32
    assert mol.GetNumHeavyAtoms() - len(idx) == 16


def test_molecule_without_scaffold_is_detected(base_config):
    """โมเลกุลที่ไม่มีแกนต้องถูกตรวจจับได้ — กันอนุพันธ์ที่แกนหลุดไประหว่างสร้าง"""
    assert has_scaffold("CCO", base_config) is False
    assert scaffold_atom_indices("CCO", base_config) == ()
    # urea ธรรมดาที่ไม่มีวงอะโรมาติกสองข้างก็ต้องไม่นับว่ามีแกน
    assert has_scaffold("CNC(=O)NC", base_config) is False


# ===========================================================================
# ตัวกรองโครงสร้าง
# ===========================================================================

def test_pains_catches_catechol(base_config):
    """catechol เป็น PAINS ที่รู้จักกันดี ต้องถูกจับได้และถูกตัดออก"""
    alerts = structural_alerts(Chem.MolFromSmiles("Oc1ccccc1O"), "pains")
    assert any("catechol" in a for a in alerts), alerts

    result = apply_filters("Oc1ccccc1O", base_config)
    assert result.passed is False
    assert "PAINS" in result.reject_reason


def test_brenk_catches_aldehyde(base_config):
    """
    เบนซาลดีไฮด์ไม่ติด PAINS แต่ติด Brenk (หมู่อัลดีไฮด์ไวเกินไป)
    ใช้ทดสอบว่าตัวกรอง Brenk ทำงานแยกจาก PAINS ได้จริง
    """
    mol = Chem.MolFromSmiles("O=Cc1ccccc1")
    assert structural_alerts(mol, "pains") == []
    assert "aldehyde" in structural_alerts(mol, "brenk")

    result = apply_filters("O=Cc1ccccc1", base_config)
    assert result.passed is False
    assert "Brenk" in result.reject_reason


def test_filters_can_be_switched_off(base_config):
    """ปิดตัวกรองได้จาก config — ใช้ตอนอยากดูว่าตัดอะไรทิ้งไปบ้าง"""
    import copy
    off = copy.deepcopy(base_config)
    off["filters"]["use_pains"] = False
    off["filters"]["use_brenk"] = False

    result = apply_filters("Oc1ccccc1O", off)
    assert result.pains_alerts == []
    assert result.brenk_alerts == []
    assert result.passed is True


# ===========================================================================
# ตรรกะการนับการละเมิด Lipinski
# ===========================================================================

def _props(mw=300.0, clogp=3.0, hbd=2, hba=4) -> MolecularProperties:
    """สร้างชุดคุณสมบัติปลอมสำหรับทดสอบตรรกะการนับโดยเฉพาะ"""
    return MolecularProperties(
        mw=mw, clogp=clogp, hbd=hbd, hba=hba, tpsa=50.0, n_rotatable=3,
        n_rings=2, n_heavy_atoms=20, formula="C1", murcko_scaffold="c1ccccc1",
        qed=0.5, sa_score=2.0,
        tanimoto_to_reference=0.3, tanimoto_band="low",
    )


@pytest.mark.parametrize("kwargs,expected", [
    ({}, []),
    ({"mw": 600.0}, ["MW>500"]),
    ({"clogp": 6.0}, ["logP>5"]),
    ({"hbd": 7}, ["HBD>5"]),
    ({"hba": 12}, ["HBA>10"]),
    ({"mw": 600.0, "clogp": 6.0}, ["MW>500", "logP>5"]),
    ({"mw": 600.0, "clogp": 6.0, "hbd": 7, "hba": 12},
     ["MW>500", "logP>5", "HBD>5", "HBA>10"]),
    # ค่าที่อยู่บนเส้นพอดีต้องไม่นับว่าละเมิด (เกณฑ์เป็น "มากกว่า" ไม่ใช่ "ตั้งแต่")
    ({"mw": 500.0, "clogp": 5.0, "hbd": 5, "hba": 10}, []),
])
def test_lipinski_violation_counting(base_config, kwargs, expected):
    assert lipinski_violations(_props(**kwargs), base_config) == expected


# ===========================================================================
# ระดับความคล้าย
# ===========================================================================

@pytest.mark.parametrize("value,expected", [
    (0.0, "low"), (0.39, "low"),
    (0.4, "medium"), (0.59, "medium"),
    (0.6, "high"), (1.0, "high"),
])
def test_tanimoto_bands(base_config, value, expected):
    """แบ่ง 3 ระดับตามข้อเสนอ: <0.4 น้อย, 0.4-0.6 ปานกลาง, >=0.6 มาก"""
    assert tanimoto_band(value, base_config) == expected


def test_compute_only_values_are_recorded_not_filtered(base_config, sorafenib):
    """
    QED / SA score / Tanimoto ต้องถูกคำนวณและเก็บไว้ แต่ต้องไม่ถูกใช้ตัดออก

    ตรวจโดยสร้างโมเลกุลที่ QED แย่มาก แล้วดูว่ายังผ่านได้ถ้าไม่ผิดเกณฑ์อื่น
    """
    result = apply_filters(sorafenib, base_config)
    p = result.properties
    assert 0.0 <= p.qed <= 1.0
    assert p.sa_score > 0
    assert p.tanimoto_band in {"low", "medium", "high"}

    # มีเทนมี QED ต่ำมากและไม่คล้ายซอราเฟนิบเลย แต่ไม่ผิดเกณฑ์ที่ใช้ตัด
    simple = apply_filters("C", base_config)
    assert simple.passed is True
    assert simple.properties.tanimoto_band == "low"


def test_brenk_catechol_alert_is_broader_than_its_name(base_config):
    """
    บันทึกพฤติกรรมที่ต้องรู้: Brenk alert ชื่อ "catechol" จับกว้างกว่าชื่อของมัน

    โมเลกุลนี้ไม่ใช่ catechol จริง (แต่ละวงมี OH แค่ตัวเดียว ไม่ได้อยู่ติดกัน)
    แต่ Brenk ยังจับได้เพราะ SMARTS ของมันครอบคลุมรูปแบบ OH ที่อยู่ติดกับ N ด้วย
    ขณะที่ PAINS ซึ่งเจาะจงกว่า ไม่จับ

    ผลที่ตามมาต่อโครงงาน: อนุพันธ์ที่เติม OH ในตำแหน่ง ortho กับ NH ของ urea
    จะถูกตัดออกด้วย Brenk ต้องรู้ไว้เวลาอธิบาย attrition table ว่าทำไมโมเลกุล
    กลุ่มนี้หายไป ไม่ใช่บั๊กของเรา แต่เป็นนิยามของชุดตัวกรองที่เลือกใช้

    ถ้า RDKit เปลี่ยนนิยามในอนาคต เทสต์นี้จะ fail แล้วเราจะรู้ทันที
    """
    ortho_aminophenol_urea = "Oc1ccccc1NC(=O)Nc1ccccc1O"
    mol = Chem.MolFromSmiles(ortho_aminophenol_urea)

    assert structural_alerts(mol, "pains") == [], "PAINS ไม่ควรจับ เพราะไม่ใช่ catechol จริง"
    assert "catechol" in structural_alerts(mol, "brenk")

    result = apply_filters(ortho_aminophenol_urea, base_config)
    assert result.passed is False
    assert "Brenk" in result.reject_reason


def test_ionisable_substituents_can_give_several_protonation_states(base_config):
    """
    บันทึกไว้เพื่อการประมาณภาระการคำนวณ

    โมเลกุลส่วนใหญ่ที่คล้ายซอราเฟนิบได้ 1 protonation state ที่ pH 7.4
    แต่ตัวที่มีหมู่ฟีนอลอยู่ติดกับ NH จะมี pKa ต่ำลงจนได้ 2-3 state
    => จำนวนงาน docking จริงจะมากกว่าจำนวนโมเลกุลอยู่บ้าง
       ต้องวัดจากไลบรารีจริงก่อนวางแผนเวลา ไม่ใช่สมมติว่า 1 ต่อ 1
    """
    from src.standardize import enumerate_protonation_states

    ref = base_config["chemistry"]["reference_ligand"]["smiles"]
    assert len(enumerate_protonation_states(ref, base_config)) == 1
    assert len(enumerate_protonation_states("Oc1ccccc1", base_config)) == 1

    many = enumerate_protonation_states("Oc1ccccc1NC(=O)Nc1ccccc1O", base_config)
    assert len(many) >= 2
    assert {s.net_charge for s in many} >= {0, -1}


def test_murcko_scaffold_matches_legacy(base_config, sorafenib):
    """
    Murcko scaffold ต้องตรงกับที่ legacy/generate_library.py คำนวณ

    ค่านี้ใช้แบ่งชุด calibration/test แบบ 80/20 ในข้อ 4 ถ้าคำนวณไม่ตรงกัน
    การแบ่งชุดจะไม่ตรงกับที่รายงานไว้ (ไลบรารีเดิมมี 1,036 scaffold)
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(sorafenib)
    expected = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    props = compute_properties(mol, base_config)

    assert props.murcko_scaffold == expected
    assert props.murcko_scaffold == "O=C(Nc1ccccc1)Nc1ccc(Oc2ccncc2)cc1"
    # scaffold ต้องเล็กกว่าโมเลกุลเต็ม เพราะตัดหมู่แทนที่ออกแล้ว
    assert Chem.MolFromSmiles(props.murcko_scaffold).GetNumHeavyAtoms() < mol.GetNumHeavyAtoms()
