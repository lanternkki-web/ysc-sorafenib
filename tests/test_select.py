# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/select.py

คุณสมบัติที่ต้องรับประกัน
  1. สามส่วนไม่ทับกันเด็ดขาด (ถ้าทับ = วัดผลด้วยข้อมูลที่โมเดลเคยเห็น)
  2. ทำซ้ำได้ (seed ตรึง -> ได้ชุดเดิมทุกครั้ง)
  3. MaxMinPicker กระจายกว่าการสุ่มจริง ไม่ใช่แค่อ้างตามทฤษฎี
"""

from __future__ import annotations

import copy
import random

import pytest
from rdkit import Chem

from conftest import seed_jobs  # noqa: F401
from src.select import (
    Selection,
    compare_against_random,
    fingerprints_for,
    load_library_from_db,
    mean_nearest_neighbour_distance,
    pick_diverse_indices,
    split_library,
)


@pytest.fixture
def fake_library() -> list[str]:
    """
    ไลบรารีจำลอง: diaryl urea ที่มีหมู่แทนที่ต่างกันสองตำแหน่ง

    ตรวจความถูกต้องของ SMILES ทุกตัวก่อนใช้ เพื่อให้เทสต์ล้มเหลวเพราะโค้ดผิดจริง
    ไม่ใช่เพราะข้อมูลทดสอบเขียนผิด
    """
    subs = ["C", "CC", "CCC", "CCCC", "F", "Cl", "Br", "I", "OC", "OCC",
            "N", "CN", "C#N", "CO", "CCO", "C(C)C", "SC", "c1ccccc1",
            "C(=O)C", "C(=O)OC"]
    lib = []
    for a in subs:
        for b in subs:
            smi = "{}c1ccc(NC(=O)Nc2ccc({})cc2)cc1".format(a, b)
            if Chem.MolFromSmiles(smi) is not None:
                lib.append(smi)
    return sorted(set(lib))[:300]


@pytest.fixture
def small_config(base_config):
    cfg = copy.deepcopy(base_config)
    cfg["select"]["ground_truth_size"] = 50
    cfg["select"]["seed_set_size"] = 60
    return cfg


# ===========================================================================
# การแบ่งสามส่วน
# ===========================================================================

def test_three_parts_do_not_overlap(fake_library, small_config):
    """
    🔴 คุณสมบัติที่สำคัญที่สุด: ground truth ต้องไม่ปนกับ seed set

    ถ้าปนกัน โมเดลจะถูกวัดด้วยโมเลกุลที่มันเคยเห็นตอนเทรน
    ค่า Recall ที่รายงานจะสูงเกินจริง ซึ่งเป็นความผิดพลาดที่ร้ายแรงที่สุด
    ของงานที่มี machine learning และกรรมการจะถามแน่นอน
    """
    sel = split_library(fake_library, small_config)

    gt, seed, rest = set(sel.ground_truth), set(sel.seed_set), set(sel.remaining)
    assert gt & seed == set()
    assert gt & rest == set()
    assert seed & rest == set()
    assert len(gt | seed | rest) == len(fake_library)


def test_counts_follow_config(fake_library, small_config):
    sel = split_library(fake_library, small_config)
    assert len(sel.ground_truth) == 50
    assert len(sel.seed_set) == 60
    assert sel.n_total == len(fake_library)
    assert len(sel.remaining) == len(fake_library) - 110


def test_split_is_reproducible(fake_library, small_config):
    """seed ตรึงไว้ -> รันกี่ครั้งก็ต้องได้ชุดเดิมเป๊ะ"""
    runs = [split_library(fake_library, small_config) for _ in range(3)]
    assert runs[0].ground_truth == runs[1].ground_truth == runs[2].ground_truth
    assert runs[0].seed_set == runs[1].seed_set == runs[2].seed_set


def test_different_seed_gives_different_split(fake_library, small_config):
    """เปลี่ยน seed แล้วต้องได้คนละชุด (ไม่งั้นแปลว่า seed ไม่มีผล)"""
    other = copy.deepcopy(small_config)
    other["select"]["random_seed"] = 12345

    a = split_library(fake_library, small_config)
    b = split_library(fake_library, other)
    assert a.ground_truth != b.ground_truth


def test_requesting_more_than_library_is_rejected(fake_library, small_config):
    cfg = copy.deepcopy(small_config)
    cfg["select"]["ground_truth_size"] = len(fake_library)
    cfg["select"]["seed_set_size"] = 10

    with pytest.raises(ValueError) as exc:
        split_library(fake_library, cfg)
    assert "ไลบรารีมีแค่" in str(exc.value)


def test_invalid_smiles_gives_clear_error(small_config):
    """SMILES ที่ผิดต้องบอกตำแหน่งและค่าที่ผิด ไม่ใช่พังเฉย ๆ"""
    bad = ["c1ccccc1NC(=O)Nc1ccccc1", "ไม่ใช่ SMILES", "CCO"]
    with pytest.raises(ValueError) as exc:
        fingerprints_for(bad, small_config)
    assert "ตำแหน่ง 1" in str(exc.value)


# ===========================================================================
# การตรวจความถูกต้องของ Selection
# ===========================================================================

def test_validate_catches_overlap():
    sel = Selection(ground_truth=[1, 2, 3], seed_set=[3, 4], remaining=[5])
    with pytest.raises(ValueError) as exc:
        sel.validate(6)
    assert "ทับกัน" in str(exc.value)


def test_validate_catches_missing_molecules():
    sel = Selection(ground_truth=[0], seed_set=[1], remaining=[2])
    with pytest.raises(ValueError) as exc:
        sel.validate(10)       # บอกว่าไลบรารีมี 10 แต่แบ่งได้แค่ 3
    assert "หายหรือซ้ำ" in str(exc.value)


# ===========================================================================
# MaxMinPicker
# ===========================================================================

def test_maxmin_is_more_diverse_than_random(fake_library, small_config):
    """
    🔴 พิสูจน์ด้วยตัวเลขว่าทำไมต้องใช้ MaxMinPicker ไม่ใช่สุ่มเอา

    ถ้าชุดเทรนกระจุกตัว โมเดลจะทำนายโมเลกุลนอกบริเวณนั้นไม่ได้
    ซึ่งอันตรายกับ active learning เป็นพิเศษ เพราะรอบถัดไปจะเลือกผิดต่อเนื่อง

    เทสต์นี้ให้ตัวเลขที่เอาไปใส่รายงานและตอบกรรมการได้ตรง ๆ
    """
    stats = compare_against_random(fake_library, small_config, n_pick=60, n_repeats=5)

    assert stats["maxmin_diversity"] > stats["random_diversity_max"], (
        "MaxMin ({:.4f}) ควรกระจายกว่าการสุ่มทุกครั้ง (สูงสุด {:.4f})".format(
            stats["maxmin_diversity"], stats["random_diversity_max"]))
    assert stats["improvement"] > 0


def test_pick_order_is_most_diverse_first(fake_library, small_config):
    """
    ลำดับที่เลือกมีความหมาย: ตัวต้น ๆ กระจายดีกว่าตัวท้าย ๆ

    ทำให้ถ้าภายหลังอยากได้ชุดเล็กลง ตัดท้ายทิ้งได้เลยโดยยังได้ชุดที่กระจายดี
    """
    fps = fingerprints_for(fake_library, small_config)
    picked = pick_diverse_indices(fps, 40, seed=42)

    first_half = mean_nearest_neighbour_distance(fps, picked[:20])
    second_half = mean_nearest_neighbour_distance(fps, picked[20:])
    assert first_half > second_half


def test_first_picks_are_honoured(fake_library, small_config):
    """ตัวที่สั่งให้เลือกแน่นอน (เช่นซอราเฟนิบ) ต้องอยู่ในชุดเสมอ"""
    fps = fingerprints_for(fake_library, small_config)
    picked = pick_diverse_indices(fps, 20, seed=42, first_picks=[7])
    assert 7 in picked


def test_pick_more_than_available_is_rejected(fake_library, small_config):
    fps = fingerprints_for(fake_library[:10], small_config)
    with pytest.raises(ValueError) as exc:
        pick_diverse_indices(fps, 50, seed=42)
    assert "มีให้เลือกแค่" in str(exc.value)


def test_pick_zero_returns_empty(fake_library, small_config):
    fps = fingerprints_for(fake_library[:10], small_config)
    assert pick_diverse_indices(fps, 0, seed=42) == []


# ===========================================================================
# ground truth ต้องเป็นตัวแทนที่ไม่เอนเอียง
# ===========================================================================

def test_ground_truth_is_a_plain_random_sample(fake_library, small_config):
    """
    ground truth ต้องเลือกแบบสุ่ม ไม่ใช่แบบกระจาย

    ตรวจโดยเทียบความกระจายของ ground truth กับค่าที่คาดจากการสุ่ม
    ถ้าเผลอไปใช้ MaxMinPicker ค่าจะสูงผิดปกติ ซึ่งแปลว่าชุดวัดผลเอนเอียง
    ไปทางโมเลกุลแปลก ๆ ที่ขอบ chemical space แล้วค่า Recall ที่วัดได้
    จะไม่สะท้อนความเป็นจริงของไลบรารี
    """
    sel = split_library(fake_library, small_config)
    fps = fingerprints_for(fake_library, small_config)

    gt_div = mean_nearest_neighbour_distance(fps, sel.ground_truth)

    rng = random.Random(999)
    random_divs = [
        mean_nearest_neighbour_distance(
            fps, rng.sample(range(len(fps)), len(sel.ground_truth)))
        for _ in range(5)
    ]
    assert min(random_divs) <= gt_div <= max(random_divs) * 1.3, (
        "ความกระจายของ ground truth ({:.4f}) ควรอยู่ในระดับเดียวกับการสุ่ม "
        "({:.4f} – {:.4f})".format(gt_div, min(random_divs), max(random_divs)))


def test_ground_truth_chosen_before_seed_set(fake_library, small_config):
    """
    ต้องกัน ground truth ออกก่อน แล้วค่อยเลือก seed set จากที่เหลือ

    ถ้าทำกลับกัน โมเลกุลที่กระจายดีจะถูก seed set หยิบไปหมดก่อน
    ทำให้ ground truth เหลือแต่ตัวที่คล้าย ๆ กัน = ชุดวัดผลเอนเอียง

    ตรวจโดยดูว่า ground truth กระจายอยู่ทั่วช่วงดัชนี ไม่ได้กระจุกท้าย ๆ
    """
    sel = split_library(fake_library, small_config)
    n = len(fake_library)
    in_first_half = sum(1 for i in sel.ground_truth if i < n / 2)
    frac = in_first_half / len(sel.ground_truth)
    assert 0.3 < frac < 0.7, "ground truth ควรกระจายทั่วไลบรารี ได้ {:.0%}".format(frac)


# ===========================================================================
# อ่านจากฐานข้อมูล
# ===========================================================================

def test_load_library_from_db(make_db):
    db = make_db()
    ids = []
    for i in range(5):
        ids.append(db.add_molecule(
            smiles="C" * (i + 1) + "O",
            inchikey="LIBMOL{:06d}-AAAAAAAAAA-N".format(i)))

    mol_ids, smiles = load_library_from_db(db)
    assert mol_ids == ids
    assert len(smiles) == 5


def test_load_library_from_empty_db_gives_clear_error(make_db):
    db = make_db()
    with pytest.raises(ValueError) as exc:
        load_library_from_db(db)
    assert "src.generate" in str(exc.value)
