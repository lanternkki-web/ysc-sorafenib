# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/ml_benchmark.py — เทียบโมเดลเรียนรู้ของเครื่องหลายตัวบนข้อมูลชุดเดียวกัน

ที่มา — คอมเมนต์อาจารย์ที่ปรึกษา 30 พ.ย. 2569
---------------------------------------------------------------------------
อาจารย์เสนอให้เพิ่ม XGBoost เพราะ benchmark ขนาดใหญ่ของ gradient boosting
สำหรับงาน QSAR พบว่า XGBoost มักให้ผลการทำนายดีที่สุด

ข้อเสนอโครงการข้อ 6.4.1 ประกาศไว้ว่าใช้ LightGBM เป็นแบบจำลองหลัก พร้อม
เปรียบเทียบกับ ridge regression และ random forest เป็นแบบจำลองอ้างอิง
แต่โค้ดที่รันจริงใช้ random forest ตัวเดียว ซึ่งต้องแก้ให้ตรงกัน

🔴 กฎที่ห้ามพลาด — ทุกโมเดลต้องใช้การแบ่งข้อมูลชุดเดียวกัน
---------------------------------------------------------------------------
ถ้าแต่ละโมเดลแบ่งข้อมูลคนละแบบ ความต่างที่วัดได้จะปนความต่างของการแบ่ง
เข้าไปด้วย แล้วสรุปไม่ได้ว่าโมเดลไหนดีกว่าจริง

และต้องแบ่งแบบจัดกลุ่มตาม Bemis-Murcko scaffold ตามข้อเสนอข้อ 6.4.1
เพราะอนุพันธ์ที่สร้างจากโครงหลักเดียวกันแทบจะเป็นโมเลกุลเดียวกัน
ถ้าแบ่งแบบสุ่มธรรมดา โมเดลจะเหมือนเคยเห็นข้อสอบมาก่อน
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.ml_benchmark import (
    MODEL_ORDER,
    available_models,
    metrics_with_ci,
    scaffold_folds,
    top_k_overlap,
)


# ===========================================================================
# 1. การแบ่งข้อมูล
# ===========================================================================

def test_molecules_sharing_a_scaffold_never_split_across_folds():
    """
    🔴 โมเลกุลที่มีโครงหลักเดียวกันต้องอยู่ fold เดียวกันเสมอ

    ถ้าข้อนี้ไม่ผ่าน ค่าความคลาดเคลื่อนที่วัดได้จะต่ำกว่าความจริง
    แล้วเราจะเชื่อโมเดลมากเกินไปโดยไม่มีอะไรไปตรวจเจอ
    """
    smiles = [
        "c1ccccc1C(=O)N",  "c1ccccc1C(=O)NC",  "c1ccccc1C(=O)NCC",   # แกนเดียวกัน
        "c1ccc2ccccc2c1C(=O)N", "c1ccc2ccccc2c1C(=O)NC",             # อีกแกน
        "C1CCNCC1C(=O)N",  "C1CCNCC1C(=O)NC",                        # อีกแกน
        "c1ccncc1C(=O)N",  "c1ccncc1C(=O)NC",  "c1ccncc1C(=O)NCC",
    ]
    folds = scaffold_folds(smiles, n_splits=3, seed=42)
    assert len(folds) == 3

    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    scaf = [MurckoScaffold.MurckoScaffoldSmiles(
                mol=Chem.MolFromSmiles(s), includeChirality=False) for s in smiles]

    where = {}
    for f, (_train, test) in enumerate(folds):
        for i in test:
            where.setdefault(scaf[i], set()).add(f)
    for s, fs in where.items():
        assert len(fs) == 1, "แกน {} กระจายไปหลาย fold".format(s)


def test_every_molecule_is_tested_exactly_once():
    """ทุกโมเลกุลต้องอยู่ในชุดทดสอบของ fold ใด fold หนึ่ง และเพียงครั้งเดียว"""
    smiles = ["c1ccccc1C(=O)N", "c1ccccc1C(=O)NC", "C1CCNCC1C(=O)N",
              "c1ccncc1C(=O)N", "c1ccc2ccccc2c1C(=O)N", "C1CCOCC1C(=O)N"]
    folds = scaffold_folds(smiles, n_splits=3, seed=7)

    seen = []
    for train, test in folds:
        seen += list(test)
        assert not (set(train) & set(test)), "ชุดฝึกกับชุดทดสอบต้องไม่ทับกัน"
        assert sorted(train + test) == list(range(len(smiles))), "ต้องครบทุกตัว"
    assert sorted(seen) == list(range(len(smiles)))


def test_folds_are_reproducible():
    """seed เดิมต้องได้การแบ่งเดิม ไม่งั้นเทียบผลข้ามการรันไม่ได้"""
    smiles = ["c1ccccc1C(=O)N", "C1CCNCC1C(=O)N", "c1ccncc1C(=O)N",
              "c1ccc2ccccc2c1C(=O)N", "C1CCOCC1C(=O)N", "c1ccccc1C(=O)NC"]
    a = scaffold_folds(smiles, n_splits=3, seed=1)
    b = scaffold_folds(smiles, n_splits=3, seed=1)
    assert [(sorted(t), sorted(v)) for t, v in a] == [(sorted(t), sorted(v)) for t, v in b]


# ===========================================================================
# 2. ตัววัด
# ===========================================================================

def test_metrics_report_every_number_the_proposal_asks_for():
    """
    ข้อเสนอข้อ 7.4 กำหนดให้รายงาน RMSE, MAE, R2 และ Spearman
    และแผนปรับงานเพิ่มว่าต้องมีช่วงความเชื่อมั่น 95% ด้วย
    """
    rng = np.random.default_rng(0)
    y = rng.normal(-9.0, 1.0, 120)
    pred = y + rng.normal(0, 0.4, 120)

    m = metrics_with_ci(y, pred, rounds=120, seed=3)

    for key in ("rmse", "mae", "r2", "spearman"):
        assert key in m, "ขาดตัววัด {}".format(key)
        iv = m[key]
        assert iv.lo <= iv.value <= iv.hi, "{} ช่วงความเชื่อมั่นเรียงผิด".format(key)
        assert not math.isnan(iv.value)

    assert m["rmse"].value == pytest.approx(0.4, abs=0.15)
    assert m["spearman"].value > 0.8


def test_mae_is_not_the_same_as_rmse():
    """
    MAE คือค่าที่ขาดไปในโค้ดเดิม จึงต้องมีเทสต์ยืนยันว่าคำนวณคนละอย่างจริง

    เมื่อมีค่าผิดพลาดที่โดดออกมา RMSE จะสูงกว่า MAE เสมอ
    """
    y = np.array([0.0, 0.0, 0.0, 0.0])
    pred = np.array([0.0, 0.0, 0.0, 4.0])
    m = metrics_with_ci(y, pred, rounds=40, seed=1)
    assert m["mae"].value == pytest.approx(1.0)
    assert m["rmse"].value == pytest.approx(2.0)


def test_top_k_overlap_counts_the_right_molecules():
    """
    สัดส่วนของ K อันดับแรกตามคะแนนจริง ที่โมเดลหาเจอ

    คะแนน docking ยิ่งติดลบยิ่งดี อันดับแรกจึงเป็นค่าที่น้อยที่สุด
    """
    y = np.array([-12.0, -11.0, -10.0, -9.0, -8.0])
    pred = np.array([-11.5, -10.5, -9.5, -12.5, -8.5])   # ทำนายตัวที่ 4 ผิดไปเป็นอันดับ 1
    assert top_k_overlap(y, pred, 2) == pytest.approx(0.5)
    assert top_k_overlap(y, pred, 5) == pytest.approx(1.0)


def test_top_k_overlap_handles_k_larger_than_the_data():
    """K ใหญ่กว่าจำนวนข้อมูล ต้องไม่ระเบิด"""
    y = np.array([-10.0, -9.0])
    assert top_k_overlap(y, np.array([-10.0, -9.0]), 50) == pytest.approx(1.0)


# ===========================================================================
# 3. ทะเบียนโมเดล
# ===========================================================================

def test_all_four_models_from_the_proposal_and_the_advisor_are_present():
    """
    ข้อเสนอกำหนด LightGBM (หลัก) + ridge + random forest
    อาจารย์ขอเพิ่ม XGBoost
    """
    for name in ("ridge", "random_forest", "lightgbm", "xgboost"):
        assert name in MODEL_ORDER, "ขาดโมเดล {}".format(name)


def test_missing_library_is_reported_not_crashed():
    """
    เครื่องที่ยังไม่ได้ติดตั้ง lightgbm หรือ xgboost ต้องรันส่วนที่เหลือได้

    ผู้ใช้รันบนโน้ตบุ๊กสองเครื่องที่ติดตั้งไม่เหมือนกัน การพังทั้งคำสั่ง
    เพราะขาดไลบรารีตัวเดียวทำให้เสียผลของโมเดลอื่นที่ใช้ได้อยู่ไปด้วย
    """
    have = available_models()
    assert "ridge" in have and "random_forest" in have, "สองตัวนี้มาจาก scikit-learn เสมอ"
    assert set(have) <= set(MODEL_ORDER)


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "ml-benchmark" in {name for name, _m, _d in STEPS}
