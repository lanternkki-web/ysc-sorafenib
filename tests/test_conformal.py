"""
เทสต์ของการวัดความครอบคลุม conformal บนชุดที่กันไว้ — ไม่มีฐานข้อมูลจริง

จุดที่ต้องคุม: ฟังก์ชันนี้ต้องวัด "ของจริง" ที่เทสต์เดิม (ตรวจบนชุด
calibration เอง) ตรวจไม่ได้ — คือความครอบคลุมบน fold ที่กันไว้ ซึ่งอาจ
ต่ำกว่าระดับที่ประกาศได้เมื่อโครงหลักของชุดทดสอบต่างจากชุดเทรน
"""

import numpy as np
import pytest

from src.conformal import holdout_coverage


class _MeanModel:
    """โมเดลจิ๋วสำหรับเทสต์: ทำนายค่าเฉลี่ยของ y ที่เทรน (ดีเทอร์มินิสติก)"""

    def __init__(self, seed=0):
        self._mean = 0.0

    def fit(self, X, y):
        self._mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._mean)


class _PerfectModel:
    """โมเดลที่จำ y ของแต่ละแถวได้เป๊ะจากฟีเจอร์ (ฟีเจอร์ = y)"""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, 0]


# ฟีเจอร์ไม่สำคัญสำหรับ _MeanModel — ใช้คอลัมน์เดียวพอ
def _smiles_families():
    """ห้าตระกูลโครงหลัก Murcko ต่างกัน ตระกูลละหลายตัว"""
    cores = {
        "benzene": "c1ccccc1",
        "naphthalene": "c1ccc2ccccc2c1",
        "pyridine": "c1ccncc1",
        "cyclohexane": "C1CCCCC1",
        "indole": "c1ccc2[nH]ccc2c1",
    }
    smiles, family = [], []
    for fam, core in cores.items():
        for k in range(1, 9):       # เติมโซ่คาร์บอนให้ต่างตัว แต่โครงหลักเดิม
            smiles.append("C" * k + core)
            family.append(fam)
    return smiles, family


def test_holdout_coverage_partitions_fit_calibration_and_test():
    smiles, _ = _smiles_families()
    n = len(smiles)
    X = np.zeros((n, 1))
    y = np.zeros(n)
    rep = holdout_coverage(
        X, y, smiles, model_factory=_MeanModel,
        quantile=0.9, calibration_fraction=0.8, n_splits=5, seed=1)
    for r in rep["per_fold"]:
        assert r["n_fit"] + r["n_calibration"] + r["n_test"] == n


def test_perfect_model_is_fully_covered():
    smiles, _ = _smiles_families()
    n = len(smiles)
    y = np.linspace(-12.0, -6.0, n)
    X = y.reshape(-1, 1)           # ฟีเจอร์ = y ⇒ โมเดลจำได้เป๊ะ residual = 0
    rep = holdout_coverage(
        X, y, smiles, model_factory=lambda seed=0: _PerfectModel(),
        quantile=0.9, calibration_fraction=0.8, n_splits=5, seed=1)
    assert rep["mean_coverage"] == pytest.approx(1.0)


def test_scaffold_shift_can_push_holdout_coverage_below_the_promise():
    """
    🔴 หัวใจ: ตระกูลหนึ่งมีค่า y ต่ำผิดกลุ่มมาก เมื่อตระกูลนั้นถูกกันไว้เป็น
    ชุดทดสอบ โมเดล (ทำนายค่าเฉลี่ย) จะทำนายสูงเกินจริงมาก residual เป็นบวกใหญ่
    หลุดกรอบ delta ที่คาดเทียบบนตระกูลอื่น ความครอบคลุมของ fold นั้นจึงต่ำ

    เทสต์เดิมที่ตรวจบนชุด calibration เองไม่มีวันเห็นข้อนี้ เพราะที่นั่น
    ความครอบคลุม ≥ ระดับที่ประกาศเสมอโดยนิยาม
    """
    smiles, family = _smiles_families()
    n = len(smiles)
    y = np.zeros(n)
    for i, fam in enumerate(family):
        if fam == "indole":
            y[i] = -10.0           # ตระกูลเดียวที่ค่าต่ำผิดกลุ่ม
    X = np.zeros((n, 1))

    rep = holdout_coverage(
        X, y, smiles, model_factory=_MeanModel,
        quantile=0.9, calibration_fraction=0.8, n_splits=5, seed=1)

    # อย่างน้อยหนึ่ง fold (ที่กันตระกูล indole ไว้) ต้องครอบคลุมต่ำกว่าที่ประกาศมาก
    assert rep["min_coverage"] < 0.5
    assert rep["min_coverage"] < rep["promised"]


def test_report_carries_the_promised_level_and_every_fold():
    smiles, _ = _smiles_families()
    n = len(smiles)
    rep = holdout_coverage(
        np.zeros((n, 1)), np.zeros(n), smiles, model_factory=_MeanModel,
        quantile=0.95, calibration_fraction=0.8, n_splits=5, seed=2)
    assert rep["promised"] == 0.95
    assert len(rep["per_fold"]) == 5
    assert "mean_coverage" in rep
