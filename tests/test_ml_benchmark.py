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


# ===========================================================================
# 4. ผลต้องตรงกันข้ามเครื่อง
# ===========================================================================

def test_xgboost_is_pinned_to_cpu():
    """
    🔴 XGBoost ต้องถูกบังคับให้ใช้ CPU เสมอ

    เคสจริง 1 ธ.ค. 2569: รันคำสั่งเดียวกันบนสองเครื่องได้ผลต่างกัน

        เครื่อง A (xgboost 3.4.1 ไม่มี GPU)   rho 0.759  ชนะ ridge
        เครื่อง B (xgboost 3.4.2 build cuda)  rho 0.762  ชนะ ridge + random_forest

    ความต่างนี้เปลี่ยน *ข้อสรุป* ไม่ใช่แค่ทศนิยม เพราะเกณฑ์ตัดสินคือ
    "ชนะออกนอกช่วงความเชื่อมั่นหรือไม่"

    สาเหตุ: พารามิเตอร์ device ไม่ได้ถูกกำหนด XGBoost บนเครื่องที่มี GPU
    จึงเลือกใช้ GPU ซึ่งรวมเลขทศนิยมคนละลำดับกับ CPU ได้ต้นไม้คนละต้น

    โครงงานนี้อ้างความสามารถในการทำซ้ำเป็นจุดแข็ง (คะแนน docking 152 งาน
    ตรงกันทุกตัวข้ามเครื่อง) ผลที่ไม่ตรงกันในส่วน ML จึงเป็นเรื่องใหญ่
    """
    from src.ml_benchmark import FACTORIES

    model = FACTORIES["xgboost"](42)
    assert model.get_params().get("device") == "cpu", \
        "ต้องกำหนด device='cpu' ไม่งั้นเครื่องที่มี GPU จะได้ผลต่างออกไป"


def test_every_model_gets_the_same_seed_pinned():
    """ทุกโมเดลที่รับ seed ต้องถูกกำหนดค่าเดิม ไม่งั้นรันซ้ำได้ผลไม่เหมือนเดิม"""
    from src.ml_benchmark import FACTORIES

    for name in ("random_forest", "lightgbm", "xgboost"):
        p = FACTORIES[name](7).get_params()
        assert p.get("random_state") == 7, "{} ไม่ได้ตรึง random_state".format(name)


def test_report_records_library_versions():
    """
    ต้องบันทึกเวอร์ชันไลบรารีไว้กับผล

    ถ้าวันหนึ่งตัวเลขไม่ตรงกันอีก จะได้รู้ทันทีว่าเพราะเวอร์ชันต่างกัน
    ไม่ใช่ต้องมานั่งเดา — เป็นหลักการเดียวกับที่ตาราง runs เก็บ
    package_versions_json ไว้กับคะแนน docking ทุกค่า
    """
    from src.ml_benchmark import library_versions

    v = library_versions()
    assert "sklearn" in v
    for name, ver in v.items():
        assert isinstance(ver, str) and ver, "{} ต้องมีเวอร์ชันเป็นข้อความ".format(name)


def test_boosters_are_configured_for_deterministic_results():
    """
    🔴 LightGBM และ XGBoost ต้องตั้งค่าให้ผลไม่ขึ้นกับจำนวนเธรดของเครื่อง

    เคสจริง 1 ธ.ค. 2569 — รันบนสองเครื่อง ทั้งคู่บน CPU
        lightgbm  top-50 overlap  32%  เทียบกับ  34%
        lightgbm  ช่วง CI ล่าง   0.741 เทียบกับ 0.740

    เล็กกว่าเคสของ XGBoost มาก แต่เป็นอาการเดียวกัน: n_jobs = -1 ทำให้
    จำนวนเธรดขึ้นกับจำนวนคอร์ของเครื่อง การรวมเลขทศนิยมจึงคนละลำดับ

    random_forest ของ scikit-learn ไม่มีปัญหานี้ เพราะต้นไม้แต่ละต้น
    สร้างจากสายสุ่มที่ตรึงไว้แล้ว เป็นอิสระจากกัน จำนวนเธรดจึงไม่มีผล
    """
    from src.ml_benchmark import FACTORIES

    lgbm = FACTORIES["lightgbm"](42).get_params()
    assert lgbm.get("deterministic") is True, "LightGBM ต้องเปิด deterministic"
    assert lgbm.get("force_row_wise") is True, \
        "ต้องตรึงวิธีสร้าง histogram ไม่งั้น LightGBM เลือกเองตามเครื่อง"

    for name in ("lightgbm", "xgboost"):
        n = FACTORIES[name](42).get_params().get("n_jobs")
        assert n is not None and n > 0, \
            "{} ต้องตรึงจำนวนเธรด ไม่ใช่ -1 ซึ่งขึ้นกับจำนวนคอร์".format(name)


# ===========================================================================
# 5. เทียบโมเดลด้วยผลต่างแบบจับคู่
# ===========================================================================

def test_paired_difference_uses_the_same_resamples_for_both_models():
    """
    🔴 เทียบสองโมเดลต้องสุ่ม bootstrap ชุดเดียวกัน

    วิธีเดิม "ชนะถ้าค่าของ A สูงกว่าขอบบนของช่วง B" อ่อนไหวเกินไป
    เพราะช่วงของแต่ละโมเดลรวมความผันผวนของการสุ่มข้อมูลเข้าไปทั้งก้อน
    ทั้งที่สองโมเดลทำนายข้อมูล *ชุดเดียวกัน* ความผันผวนส่วนนั้นจึงหักล้างกันได้

    เคสจริง 1 ธ.ค. 2569 — สองเครื่องที่ไลบรารีคนละเวอร์ชัน
        เครื่อง A  xgboost rho 0.759  -> สรุปว่าชนะ ridge อย่างเดียว
        เครื่อง B  xgboost rho 0.761  -> สรุปว่าชนะ ridge และ random_forest
    ค่าต่างกัน 0.002 แต่ข้อสรุปคนละอย่าง เพราะเกณฑ์อยู่ตรงขอบพอดี

    การสุ่มชุดเดียวกันทำให้ผลต่างเสถียรกว่ามาก และเป็นวิธีเดียวกับที่
    ข้อเสนอข้อ 7.2 กำหนดไว้สำหรับเทียบ CRR ระหว่างวิธี
    """
    import numpy as np

    from src.ml_benchmark import paired_delta

    rng = np.random.default_rng(0)
    y = rng.normal(-9.0, 1.0, 150)
    good = y + rng.normal(0, 0.3, 150)
    poor = y + rng.normal(0, 1.2, 150)

    d = paired_delta(y, good, poor, rounds=300, seed=5)
    assert d.value > 0, "โมเดลที่ทำนายแม่นกว่าต้องได้ค่าบวก"
    assert d.lo > 0, "ต่างกันชัดขนาดนี้ ช่วงความเชื่อมั่นต้องไม่คร่อมศูนย์"
    assert d.lo <= d.value <= d.hi


def test_paired_delta_of_a_model_against_itself_is_exactly_zero():
    """เทียบโมเดลกับตัวเอง ผลต่างต้องเป็นศูนย์สนิททุกรอบการสุ่ม"""
    import numpy as np

    from src.ml_benchmark import paired_delta

    rng = np.random.default_rng(1)
    y = rng.normal(-9.0, 1.0, 80)
    p = y + rng.normal(0, 0.5, 80)

    d = paired_delta(y, p, p, rounds=120, seed=9)
    assert d.value == pytest.approx(0.0, abs=1e-12)
    assert d.lo == pytest.approx(0.0, abs=1e-12)
    assert d.hi == pytest.approx(0.0, abs=1e-12)


def test_two_models_that_barely_differ_are_not_called_a_winner():
    """
    ต่างกันเล็กน้อยต้องไม่ถูกตัดสินว่าชนะ

    นี่คือการป้องกันไม่ให้เกิดเคสเดิมซ้ำ — ความต่างระดับ noise
    ต้องรายงานว่าไม่ต่างอย่างมีนัยสำคัญ
    """
    import numpy as np

    from src.ml_benchmark import paired_delta

    rng = np.random.default_rng(2)
    y = rng.normal(-9.0, 1.0, 150)
    a = y + rng.normal(0, 0.5, 150)
    b = a + rng.normal(0, 0.004, 150)

    d = paired_delta(y, a, b, rounds=300, seed=11)
    assert d.lo <= 0 <= d.hi, "ช่วงต้องคร่อมศูนย์ จึงสรุปว่าไม่ต่าง"


# ===========================================================================
# คู่ที่สูสีที่สุด ต้องตรวจครบทุกตัววัด ไม่ใช่แค่ Spearman
# ===========================================================================

def test_runner_up_is_checked_on_every_metric():
    """
    🔴 Spearman ตัวเดียวตอบไม่ได้ว่า "ดีกว่า" หรือไม่

    เคสจริง 2 ธ.ค. 2569: XGBoost นำ LightGBM ทุกตัวเลขดิบ และ top-50
    ต่างกันถึง 14 จุด ถ้าดูแค่ Spearman แล้วบอกว่า "ไม่ต่าง" จะมีคนแย้งทันที
    ว่า top-50 ต่างกันชัดขนาดนั้นทำไมถึงบอกว่าเท่ากัน

    คำตอบที่ถูกต้องคือทดสอบ top-50 แบบจับคู่ด้วย ไม่ใช่เลี่ยงคำถาม
    """
    import numpy as np

    from src.ml_benchmark import BenchmarkReport, Interval, ModelResult

    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    good = y + rng.normal(scale=0.3, size=300)
    nearly = y + rng.normal(scale=0.31, size=300)
    poor = y + rng.normal(scale=2.0, size=300)

    def mk(name, pred, rho):
        return ModelResult(
            name=name, metrics={"spearman": Interval(rho, rho - 0.01, rho + 0.01)},
            overlap={}, fit_seconds=1.0, n=len(y), oof=pred)

    rep = BenchmarkReport(
        receptor="r", n_molecules=len(y), n_splits=5, n_features=10,
        k_values=[10, 50],
        results=[mk("a", good, 0.90), mk("b", nearly, 0.89), mk("c", poor, 0.40)],
        skipped={}, versions={}, y_true=y, bootstrap_rounds=200, seed=1)

    detail = rep.runner_up_detail()

    assert detail is not None
    best, other, metrics = detail
    assert (best, other) == ("a", "b"), "ต้องเทียบกับคู่ที่สูสีที่สุด ไม่ใช่ตัวที่แย่ที่สุด"
    assert {"spearman", "rmse", "mae"} <= set(metrics)
    assert "top-10" in metrics and "top-50" in metrics
    for name, iv in metrics.items():
        assert iv.lo <= iv.value <= iv.hi, name


def test_no_runner_up_when_there_is_only_one_model():
    import numpy as np

    from src.ml_benchmark import BenchmarkReport, Interval, ModelResult

    y = np.arange(50, dtype=float)
    rep = BenchmarkReport(
        receptor="r", n_molecules=50, n_splits=5, n_features=4, k_values=[10],
        results=[ModelResult(name="a",
                             metrics={"spearman": Interval(0.9, 0.8, 1.0)},
                             overlap={}, fit_seconds=1.0, n=50, oof=y)],
        skipped={}, versions={}, y_true=y, bootstrap_rounds=50, seed=1)

    assert rep.runner_up_detail() is None


# ===========================================================================
# สมมติฐาน 3.3 — ต้องมีคำตัดสินในโค้ด ไม่ใช่ให้คนอ่านสรุปเอง
# ===========================================================================

def _report_with(rho, overlap20):
    import numpy as np

    from src.ml_benchmark import BenchmarkReport, Interval, ModelResult

    y = np.arange(100, dtype=float)
    return BenchmarkReport(
        receptor="craf_model", n_molecules=100, n_splits=5, n_features=10,
        k_values=[10, 20, 50],
        results=[ModelResult(
            name="xgboost",
            metrics={"spearman": Interval(rho, rho - 0.01, rho + 0.01),
                     "rmse": Interval(0.59, 0.57, 0.60),
                     "mae": Interval(0.45, 0.44, 0.46),
                     "r2": Interval(0.57, 0.55, 0.59)},
            overlap={10: 0.5, 20: overlap20, 50: 0.4},
            fit_seconds=1.0, n=100, oof=y)],
        skipped={}, versions={}, y_true=y, bootstrap_rounds=10, seed=1)


def test_hypothesis_3_3_needs_both_criteria():
    """
    🔴 ข้อเสนอข้อ 6.4 กำหนดเกณฑ์ไว้สองข้อ ต้องผ่านทั้งคู่

        Spearman ไม่น้อยกว่า 0.60
        ยี่สิบอันดับแรกครอบคลุมของจริงไม่น้อยกว่าร้อยละ 50

    เคสจริง 2 ธ.ค. 2569: ผลจริงได้ Spearman 0.761 ซึ่งผ่านสบาย
    แต่ top-20 ได้แค่ 35% ซึ่งไม่ถึงครึ่ง ถ้าดูแค่ข้อแรกแล้วสรุปว่าผ่าน
    จะรายงานผิด และฉันเกือบเขียนลงเอกสารไปแล้วจริง ๆ
    """
    from src.db import load_config
    from src.ml_benchmark import hypothesis_3_3

    config = load_config("config/config.yaml")

    ok = hypothesis_3_3(_report_with(0.761, 0.55), config)
    assert ok.passed is True

    # ข้อแรกผ่าน ข้อสองไม่ผ่าน
    half = hypothesis_3_3(_report_with(0.761, 0.35), config)
    assert half.passed is False
    assert half.spearman_ok is True
    assert half.overlap_ok is False

    # ข้อแรกไม่ผ่าน ข้อสองผ่าน
    other = hypothesis_3_3(_report_with(0.50, 0.80), config)
    assert other.passed is False
    assert other.spearman_ok is False


def test_the_verdict_appears_in_the_printed_summary():
    from src.db import load_config
    from src.ml_benchmark import hypothesis_3_3

    config = load_config("config/config.yaml")
    rep = _report_with(0.761, 0.35)
    rep.hypothesis = hypothesis_3_3(rep, config)
    text = rep.summary()

    assert "สมมติฐาน 3.3" in text
    assert "ไม่ผ่าน" in text
    assert "0.761" in text or "0.76" in text
