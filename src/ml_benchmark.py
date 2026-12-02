# -*- coding: utf-8 -*-
"""
ml_benchmark.py — เทียบโมเดลเรียนรู้ของเครื่องหลายตัวบนข้อมูลและการแบ่งชุดเดียวกัน

ที่มา
---------------------------------------------------------------------------
ข้อเสนอโครงการข้อ 6.4.1 ประกาศว่าใช้ **LightGBM เป็นแบบจำลองหลัก** พร้อม
เปรียบเทียบกับ **ridge regression** และ **random forest** เป็นแบบจำลองอ้างอิง
แต่โค้ดที่รันจริง (src/surrogate.py) ใช้ random forest ตัวเดียว

อาจารย์ที่ปรึกษา (30 พ.ย. 2569) ขอให้เพิ่ม **XGBoost** เพราะ benchmark
ขนาดใหญ่ของ gradient boosting สำหรับงาน QSAR พบว่า XGBoost มักให้ผล
การทำนายดีที่สุด ขณะที่ LightGBM เด่นเรื่องเวลาฝึก ซึ่งไม่ใช่สิ่งที่งานนี้
ต้องการ — เราต้องการความถูกต้อง ไม่ใช่ความเร็ว

ไฟล์นี้จึงเทียบทั้งสี่ตัวในที่เดียว และไม่แตะ src/surrogate.py ซึ่งยังเป็น
ตัวที่ใช้งานจริงในสายการผลิต การเปลี่ยนโมเดลหลักเป็นการตัดสินใจที่ต้องมี
ตัวเลขรองรับก่อน ซึ่งคือสิ่งที่ไฟล์นี้ผลิตให้

🔴 กฎสามข้อที่ห้ามพลาด
---------------------------------------------------------------------------
1. **ทุกโมเดลใช้การแบ่งข้อมูลชุดเดียวกัน** ถ้าแบ่งคนละแบบ ความต่างที่วัดได้
   จะปนความต่างของการแบ่งเข้าไปด้วย แล้วสรุปไม่ได้ว่าโมเดลไหนดีกว่าจริง

2. **แบ่งแบบจัดกลุ่มตาม Bemis-Murcko scaffold** ตามข้อเสนอข้อ 6.4.1
   อนุพันธ์จากโครงหลักเดียวกันแทบจะเป็นโมเลกุลเดียวกัน ถ้าแบ่งแบบสุ่มธรรมดา
   โมเดลจะเหมือนเคยเห็นข้อสอบมาก่อน แล้วค่าความคลาดเคลื่อนจะต่ำกว่าความจริง

3. **รายงานช่วงความเชื่อมั่นทุกตัววัด** ถ้าผลต่างระหว่างโมเดลอยู่ในช่วง noise
   ต้องพูดตรง ๆ ว่าไม่ต่างอย่างมีนัยสำคัญ การเลือกตัวที่เลขสวยที่สุดแล้วบอกว่า
   ดีกว่า เป็นข้อผิดพลาดที่กรรมการสายคอมพิวเตอร์จับได้ทันที

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli ml-benchmark
    python -m src.cli ml-benchmark --models ridge random_forest
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import SetupError

# ลำดับที่แสดงในรายงาน — เรียงจากง่ายไปซับซ้อน เพื่อให้เห็นว่าความซับซ้อน
# ที่เพิ่มขึ้นซื้ออะไรได้บ้าง
MODEL_ORDER = ["ridge", "random_forest", "lightgbm", "xgboost"]

# 🔴 จำนวนเธรดคงที่ ไม่ใช่ -1
# n_jobs = -1 ทำให้จำนวนเธรดเท่ากับจำนวนคอร์ของเครื่อง ซึ่งต่างกันไป
# การรวมเลขทศนิยมของ gradient boosting จึงคนละลำดับ ได้ผลไม่ตรงกันข้ามเครื่อง
# ตั้งไว้ที่ 4 เพราะเครื่องที่ใช้ในโครงงานนี้มีอย่างน้อย 4 คอร์ทั้งคู่
BOOSTER_THREADS = 4

MODEL_ROLE = {
    "ridge":         "baseline เชิงเส้น — ตอบว่าปัญหานี้ยากจริงไหม",
    "random_forest": "baseline ที่แข็งบน fingerprint (ตัวที่ใช้อยู่จริง)",
    "lightgbm":      "แบบจำลองหลักที่ประกาศไว้ในข้อเสนอ",
    "xgboost":       "แบบจำลองที่อาจารย์แนะนำให้เพิ่ม",
}


# ===========================================================================
# การแบ่งข้อมูล
# ===========================================================================

def murcko_scaffolds(smiles_list: Sequence[str]) -> list[str]:
    """โครงหลัก Bemis-Murcko ของแต่ละโมเลกุล โมเลกุลที่อ่านไม่ได้คืนสตริงว่าง"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append("")
            continue
        try:
            out.append(MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=False))
        except Exception:                          # pragma: no cover - RDKit ภายใน
            out.append("")
    return out


def scaffold_folds(
    smiles_list: Sequence[str], n_splits: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    """
    แบ่งเป็น n_splits ส่วน โดยโมเลกุลที่มีโครงหลักเดียวกันอยู่ส่วนเดียวกันเสมอ

    วิธี: เรียงกลุ่มจากใหญ่ไปเล็ก แล้วหย่อนกลุ่มถัดไปลง fold ที่ว่างที่สุด
    ทำให้แต่ละ fold มีขนาดใกล้เคียงกันแม้กลุ่มจะมีขนาดต่างกันมาก

    เรียงด้วยชื่อโครงหลักเป็นตัวตัดสินเมื่อขนาดเท่ากัน เพื่อให้ผลคงที่
    ไม่ขึ้นกับลำดับที่ dict เก็บข้อมูล
    """
    import random

    if n_splits < 2:
        raise ValueError("n_splits ต้องอย่างน้อย 2 — ได้ {}".format(n_splits))
    if len(smiles_list) < n_splits:
        raise ValueError(
            "ข้อมูลน้อยกว่าจำนวน fold: มี {} ตัว แบ่ง {} ส่วนไม่ได้"
            .format(len(smiles_list), n_splits))

    scaf = murcko_scaffolds(smiles_list)
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scaf):
        # โมเลกุลที่หาโครงหลักไม่ได้ ให้เป็นกลุ่มของตัวเอง ไม่จับรวมกัน
        key = s if s else "__ungrouped_{}__".format(i)
        groups.setdefault(key, []).append(i)

    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng = random.Random(seed)
    rng.shuffle(order)
    order.sort(key=lambda kv: -len(kv[1]))         # ใหญ่ก่อน แต่สลับกลุ่มขนาดเท่ากัน

    buckets: list[list[int]] = [[] for _ in range(n_splits)]
    for _key, idx in order:
        target = min(range(n_splits), key=lambda b: (len(buckets[b]), b))
        buckets[target].extend(idx)

    n = len(smiles_list)
    folds: list[tuple[list[int], list[int]]] = []
    for b in buckets:
        test = sorted(b)
        train = [i for i in range(n) if i not in set(test)]
        folds.append((train, test))
    return folds


# ===========================================================================
# ตัววัด
# ===========================================================================

@dataclass
class Interval:
    value: float
    lo: float
    hi: float

    def fmt(self, nd: int = 3) -> str:
        if math.isnan(self.value):
            return "—"
        return "{:.{n}f} [{:.{n}f}, {:.{n}f}]".format(
            self.value, self.lo, self.hi, n=nd)


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def _mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(p - y)))


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _spearman(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import spearmanr
    if len(y) < 3:
        return float("nan")
    rho = spearmanr(y, p).statistic
    return float(rho) if rho == rho else float("nan")


STATISTICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "rmse": _rmse, "mae": _mae, "r2": _r2, "spearman": _spearman,
}


def metrics_with_ci(
    y_true: np.ndarray, y_pred: np.ndarray, rounds: int = 1000, seed: int = 42
) -> dict[str, Interval]:
    """
    ตัววัดทั้งสี่ พร้อมช่วงความเชื่อมั่น 95% แบบ percentile bootstrap

    สุ่มทั้งคู่ (จริง, ทำนาย) ไปด้วยกันเสมอ เพื่อให้ความสัมพันธ์ระหว่างสองค่า
    ไม่ถูกทำลายโดยการสุ่ม
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if len(y) != len(p):
        raise ValueError("จำนวนค่าจริงกับค่าทำนายไม่เท่ากัน")

    rng = np.random.default_rng(seed)
    n = len(y)
    draws = rng.integers(0, n, size=(int(rounds), n)) if n else None

    out: dict[str, Interval] = {}
    for name, fn in STATISTICS.items():
        point = fn(y, p)
        if draws is None or n < 3:
            out[name] = Interval(point, point, point)
            continue
        vals = []
        for row in draws:
            v = fn(y[row], p[row])
            if v == v:
                vals.append(v)
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
        else:                                      # pragma: no cover - ข้อมูลผิดปกติ
            lo = hi = point
        out[name] = Interval(point, float(min(lo, point)), float(max(hi, point)))
    return out


def paired_delta(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
    rounds: int = 1000, seed: int = 42,
    statistic: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> Interval:
    """
    ผลต่างของตัววัดระหว่างสองโมเดล พร้อมช่วงความเชื่อมั่น 95% แบบจับคู่

    🔴 สุ่ม bootstrap ชุดเดียวกันให้ทั้งสองโมเดลเสมอ
    ------------------------------------------------------------------
    วิธี "ชนะถ้าค่าของ A สูงกว่าขอบบนของช่วง B" อ่อนไหวเกินไป เพราะช่วงของ
    แต่ละโมเดลรวมความผันผวนของการสุ่มข้อมูลเข้าไปทั้งก้อน ทั้งที่สองโมเดล
    ทำนายข้อมูล *ชุดเดียวกัน* ความผันผวนส่วนนั้นจึงหักล้างกันได้

    เคสจริง 1 ธ.ค. 2569 — สองเครื่องที่ไลบรารีคนละเวอร์ชัน
        เครื่อง A  xgboost rho 0.759  -> สรุปว่าชนะ ridge อย่างเดียว
        เครื่อง B  xgboost rho 0.761  -> สรุปว่าชนะ ridge และ random_forest
    ค่าต่างกัน 0.002 แต่ข้อสรุปคนละอย่าง เพราะเกณฑ์อยู่ตรงขอบพอดี

    เป็นวิธีเดียวกับที่ข้อเสนอข้อ 7.2 กำหนดไว้สำหรับเทียบ CRR ระหว่างวิธี
    คือหาช่วงความเชื่อมั่นของ *ผลต่าง* แล้วดูว่าคร่อมศูนย์หรือไม่
    """
    fn = statistic or _spearman
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)

    point = fn(y, a) - fn(y, b)
    n = len(y)
    if n < 3:
        return Interval(point, point, point)

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(rounds)):
        idx = rng.integers(0, n, size=n)          # ชุดเดียวกันทั้ง a และ b
        d = fn(y[idx], a[idx]) - fn(y[idx], b[idx])
        if d == d:
            vals.append(d)
    if not vals:                                   # pragma: no cover - ข้อมูลผิดปกติ
        return Interval(point, point, point)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return Interval(point, float(min(lo, point)), float(max(hi, point)))


def top_k_overlap(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """
    สัดส่วนของ K อันดับแรกตามคะแนนจริง ที่อยู่ใน K อันดับแรกตามคะแนนทำนาย

    คะแนน docking ยิ่งติดลบยิ่งดี อันดับแรกจึงเป็นค่าที่น้อยที่สุด
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    kk = min(int(k), len(y))
    if kk <= 0:
        return float("nan")
    best_true = set(np.argsort(y, kind="stable")[:kk].tolist())
    best_pred = set(np.argsort(p, kind="stable")[:kk].tolist())
    return len(best_true & best_pred) / kk


# ===========================================================================
# ทะเบียนโมเดล
# ===========================================================================

def _make_ridge(seed: int):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=1.0, random_state=seed)


def _make_rf(seed: int):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)


def _make_lgbm(seed: int):
    """
    🔴 deterministic / force_row_wise / n_jobs คงที่ ตรึงไว้โดยตั้งใจ

    ถ้าไม่ตรึง LightGBM เลือกวิธีสร้าง histogram เองตามรูปร่างข้อมูลและ
    จำนวนคอร์ ผลที่ได้จึงต่างกันเล็กน้อยข้ามเครื่อง

    เคสจริง 1 ธ.ค. 2569 — สองเครื่อง ทั้งคู่บน CPU
        top-50 overlap  32%  เทียบกับ  34%
    """
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=10, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.6, random_state=seed,
        n_jobs=BOOSTER_THREADS, deterministic=True, force_row_wise=True,
        verbose=-1)


def _make_xgb(seed: int):
    """
    🔴 device="cpu" ตรึงไว้โดยตั้งใจ ห้ามเอาออก

    ถ้าไม่กำหนด XGBoost บนเครื่องที่มี GPU จะเลือกใช้ GPU เอง ซึ่งรวมเลข
    ทศนิยมคนละลำดับกับ CPU ได้ต้นไม้คนละต้น แล้วผลจะไม่ตรงกันข้ามเครื่อง

    เคสจริง 1 ธ.ค. 2569 — คำสั่งเดียวกัน ข้อมูลเดียวกัน สองเครื่อง
        xgboost 3.4.1 ไม่มี GPU    rho 0.759  ชนะ ridge
        xgboost 3.4.2 build cuda   rho 0.762  ชนะ ridge + random_forest
    ความต่างนี้เปลี่ยนข้อสรุป ไม่ใช่แค่ทศนิยมท้าย ๆ
    """
    import xgboost as xgb
    return xgb.XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=6,
        min_child_weight=3, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=1.0, random_state=seed, n_jobs=BOOSTER_THREADS,
        tree_method="hist", device="cpu", verbosity=0)


FACTORIES: dict[str, Callable[[int], Any]] = {
    "ridge": _make_ridge, "random_forest": _make_rf,
    "lightgbm": _make_lgbm, "xgboost": _make_xgb,
}


def library_versions() -> dict[str, str]:
    """
    เวอร์ชันของไลบรารีที่ผลิตตัวเลขในรายงานนี้

    บันทึกไว้กับผลเสมอ เพื่อให้ความต่างที่เกิดขึ้นภายหลังสืบกลับได้
    หลักการเดียวกับที่ตาราง runs เก็บ package_versions_json ไว้กับคะแนน docking
    """
    import importlib

    out: dict[str, str] = {}
    for key, mod in (("sklearn", "sklearn"), ("lightgbm", "lightgbm"),
                     ("xgboost", "xgboost"), ("numpy", "numpy"),
                     ("scipy", "scipy"), ("rdkit", "rdkit")):
        try:
            out[key] = str(getattr(importlib.import_module(mod), "__version__", "?"))
        except ImportError:
            continue
    return out


def available_models() -> list[str]:
    """
    โมเดลที่เครื่องนี้ใช้ได้จริง

    เครื่องที่ยังไม่ได้ติดตั้ง lightgbm หรือ xgboost ต้องรันส่วนที่เหลือได้
    การพังทั้งคำสั่งเพราะขาดไลบรารีตัวเดียว ทำให้เสียผลของโมเดลอื่นไปด้วย
    """
    import importlib.util

    need = {"lightgbm": "lightgbm", "xgboost": "xgboost"}
    out = []
    for name in MODEL_ORDER:
        mod = need.get(name)
        if mod is not None and importlib.util.find_spec(mod) is None:
            continue
        out.append(name)
    return out


# ===========================================================================
# การรัน
# ===========================================================================

@dataclass
class ModelResult:
    name: str
    metrics: dict[str, Interval]
    overlap: dict[int, float]
    fit_seconds: float
    n: int
    # คำทำนายนอก fold ของทุกโมเลกุล — เก็บไว้เทียบโมเดลแบบจับคู่
    oof: Any = None


@dataclass
class BenchmarkReport:
    receptor: str = ""
    n_molecules: int = 0
    n_splits: int = 5
    n_features: int = 0
    k_values: list[int] = None                     # type: ignore[assignment]
    results: list[ModelResult] = None              # type: ignore[assignment]
    skipped: dict[str, str] = None                 # type: ignore[assignment]
    versions: dict[str, str] = None                # type: ignore[assignment]
    y_true: Any = None
    bootstrap_rounds: int = 1000
    seed: int = 42
    hypothesis: Any = None

    def paired_table(self) -> list[tuple[str, str, Interval]]:
        """ผลต่าง Spearman ระหว่างโมเดลที่ดีที่สุดกับตัวอื่น ๆ แบบจับคู่"""
        usable = [r for r in (self.results or []) if r.oof is not None]
        if len(usable) < 2 or self.y_true is None:
            return []
        best = max(usable, key=lambda r: r.metrics["spearman"].value)
        out = []
        for r in usable:
            if r.name == best.name:
                continue
            out.append((best.name, r.name,
                        paired_delta(self.y_true, best.oof, r.oof,
                                     self.bootstrap_rounds, self.seed)))
        return out

    def summary_hypothesis(self) -> list[str]:
        """บรรทัดคำตัดสินสมมติฐาน 3.3 คืนลิสต์ว่างถ้ายังไม่ได้คำนวณ"""
        h = self.hypothesis
        if h is None:
            return []
        mark = "ผ่าน" if h.passed else "ไม่ผ่าน"
        L = ["", "-" * 86, "",
             "  สมมติฐาน 3.3 — {}  (เกณฑ์ประกาศไว้ล่วงหน้าในข้อเสนอข้อ 6.4)"
             .format(mark), ""]
        L.append("  {:<44}{:>10}  {:>10}  {}".format(
            "แบบจำลองหลัก {}".format(h.model), "ที่ได้", "เกณฑ์", "ผล"))
        L.append("  {:<44}{:>10.3f}  {:>10.2f}  {}".format(
            "Spearman", h.spearman, h.min_spearman,
            "ผ่าน" if h.spearman_ok else "ไม่ผ่าน"))
        L.append("  {:<44}{:>9.0f}%  {:>9.0f}%  {}".format(
            "top-{} ครอบคลุมของจริง".format(h.overlap_k),
            100 * h.overlap, 100 * h.min_overlap,
            "ผ่าน" if h.overlap_ok else "ไม่ผ่าน"))
        if not h.passed:
            L += ["",
                  "  🔴 ต้องรายงานว่าไม่ผ่าน ห้ามรายงานเฉพาะข้อที่ผ่าน",
                  "     เกณฑ์ทั้งสองข้อถูกประกาศไว้ก่อนเห็นผล การหยิบมาเฉพาะ",
                  "     ข้อที่ผ่านคือการเปลี่ยนเกณฑ์หลังเห็นข้อมูล"]
        return L

    def runner_up_detail(self) -> tuple[str, str, dict[str, Interval]] | None:
        """
        เทียบตัวที่ดีที่สุดกับ "คู่ที่สูสีที่สุด" ครบทุกตัววัด

        🔴 Spearman ตัวเดียวตอบไม่ได้ว่าดีกว่าหรือไม่
        ------------------------------------------------------------------
        เคสจริง 2 ธ.ค. 2569: XGBoost นำ LightGBM ทุกตัวเลขดิบ และ top-50
        ต่างกันถึง 14 จุด ถ้ารายงานแค่ Spearman แล้วสรุปว่า "ไม่ต่าง"
        จะมีคนแย้งทันทีว่า top-50 ต่างกันชัดขนาดนั้นทำไมถึงบอกว่าเท่ากัน

        คำตอบที่ถูกต้องคือทดสอบ top-50 แบบจับคู่ด้วย ไม่ใช่เลี่ยงคำถาม
        ทำเฉพาะคู่ที่สูสีที่สุด เพราะคู่ที่ห่างกันชัดแล้วไม่มีอะไรต้องสงสัย
        """
        usable = [r for r in (self.results or []) if r.oof is not None]
        if len(usable) < 2 or self.y_true is None:
            return None

        order = sorted(usable, key=lambda r: r.metrics["spearman"].value,
                       reverse=True)
        best, second = order[0], order[1]

        # ตัววัดที่ยิ่งน้อยยิ่งดี ใส่ลบไว้ให้ "บวก = ตัวที่ดีที่สุดดีกว่า" เสมอ
        stats: dict[str, Any] = {
            "spearman": _spearman,
            "rmse": lambda y, p: -_rmse(y, p),
            "mae": lambda y, p: -_mae(y, p),
        }
        for k in (self.k_values or []):
            stats["top-{}".format(k)] = (
                lambda y, p, _k=k: top_k_overlap(y, p, _k))

        out = {
            name: paired_delta(self.y_true, best.oof, second.oof,
                               self.bootstrap_rounds, self.seed, statistic=fn)
            for name, fn in stats.items()
        }
        return best.name, second.name, out

    def summary(self) -> str:
        L = ["เทียบโมเดลเรียนรู้ของเครื่อง — ข้อมูลและการแบ่งชุดเดียวกันทุกโมเดล", ""]
        L += ["  {:<30}{}".format("receptor", self.receptor),
              "  {:<30}{:,}".format("โมเลกุลที่ใช้", self.n_molecules),
              "  {:<30}{:,}".format("จำนวนลักษณะนำเข้า", self.n_features),
              "  {:<30}{} ส่วน จัดกลุ่มตาม Bemis-Murcko scaffold".format(
                  "การแบ่งข้อมูล", self.n_splits), ""]

        L += ["-" * 86, "",
              "  {:<16}{:>22}{:>22}{:>12}{:>10}".format(
                  "โมเดล", "RMSE [95% CI]", "MAE [95% CI]", "R²", "วินาที"), ""]
        for r in self.results or []:
            L.append("  {:<16}{:>22}{:>22}{:>12}{:>10.1f}".format(
                r.name, r.metrics["rmse"].fmt(), r.metrics["mae"].fmt(),
                "{:.3f}".format(r.metrics["r2"].value), r.fit_seconds))

        L += ["", "  {:<16}{:>26}{}".format(
            "โมเดล", "Spearman [95% CI]",
            "".join("{:>12}".format("top-{}".format(k)) for k in (self.k_values or [])))]
        L.append("")
        for r in self.results or []:
            L.append("  {:<16}{:>26}{}".format(
                r.name, r.metrics["spearman"].fmt(),
                "".join("{:>12.0%}".format(r.overlap.get(k, float("nan")))
                        for k in (self.k_values or []))))

        pairs = self.paired_table()
        if pairs:
            best = pairs[0][0]
            L += ["", "-" * 86, "",
                  "  ผลต่าง Spearman เทียบกับ {} — bootstrap แบบจับคู่ สุ่มชุดเดียวกัน".format(best),
                  ""]
            L.append("  {:<22}{:>28}{:>14}".format("เทียบกับ", "ผลต่าง [95% CI]", "สรุป"))
            L.append("")
            beaten = []
            for _b, other, d in pairs:
                wins = d.lo > 0
                if wins:
                    beaten.append(other)
                L.append("  {:<22}{:>28}{:>14}".format(
                    other, d.fmt(), "ดีกว่า" if wins else "ไม่ต่าง"))

            L += ["", "  Spearman สูงสุด: {}".format(best)]
            if beaten:
                L.append("  ดีกว่าอย่างมีนัยสำคัญ (ช่วงไม่คร่อมศูนย์): {}".format(
                    ", ".join(beaten)))
            not_beaten = [o for _b, o, _d in pairs if o not in beaten]
            if not_beaten:
                L += ["  🔴 ยังไม่ต่างอย่างมีนัยสำคัญจาก: {}".format(", ".join(not_beaten)),
                      "     ต้องรายงานว่าอยู่ในช่วง noise ห้ามสรุปว่าดีกว่าเพราะเลขสวยกว่า"]

        detail = self.runner_up_detail()
        if detail is not None:
            best, other, metrics = detail
            L += ["", "-" * 86, "",
                  "  {} เทียบ {} ครบทุกตัววัด — คู่ที่สูสีที่สุด".format(best, other),
                  "  บวก = {} ดีกว่า".format(best), ""]
            L.append("  {:<22}{:>28}{:>14}".format("ตัววัด", "ผลต่าง [95% CI]", "สรุป"))
            L.append("")
            decided = []
            for name, d in metrics.items():
                sure = not (d.lo <= 0 <= d.hi)
                if sure:
                    decided.append(name)
                L.append("  {:<22}{:>28}{:>14}".format(
                    name, d.fmt(), "ต่างกัน" if sure else "ไม่ต่าง"))
            if not decided:
                L += ["",
                      "  🔴 ไม่มีตัววัดใดที่ {} ต่างจาก {} อย่างมีนัยสำคัญ".format(best, other),
                      "     ในเล่มต้องเขียนว่าสองตัวนี้ให้ผลไม่ต่างกัน",
                      "     ห้ามเขียนว่า {} ดีกว่า {}".format(best, other)]

        L += self.summary_hypothesis()

        for name, why in (self.skipped or {}).items():
            L.append("  ข้าม {}: {}".format(name, why))

        if self.versions:
            L += ["", "  เวอร์ชันไลบรารีที่ผลิตตัวเลขชุดนี้",
                  "    " + "  ".join("{} {}".format(k, v)
                                     for k, v in sorted(self.versions.items()))]
        return "\n".join(L)


@dataclass
class Hypothesis33:
    """
    คำตัดสินสมมติฐาน 3.3 ตามเกณฑ์ที่ประกาศไว้ล่วงหน้าในข้อเสนอข้อ 6.4

    🔴 ต้องผ่านทั้งสองข้อ
    ------------------------------------------------------------------
    เคสจริง 2 ธ.ค. 2569: ผลจริงได้ Spearman 0.761 ซึ่งผ่านเกณฑ์ 0.60
    สบาย ๆ แต่ top-20 ได้แค่ 35% ซึ่งไม่ถึงเกณฑ์ 50%
    ถ้าดูแค่ข้อแรกแล้วสรุปว่าผ่าน จะรายงานผิด

    การหยิบมาเฉพาะข้อที่ผ่าน คือการเปลี่ยนเกณฑ์หลังเห็นข้อมูล
    ซึ่งเป็นสิ่งที่การประกาศเกณฑ์ล่วงหน้ามีไว้เพื่อป้องกัน
    """
    model: str
    spearman: float
    overlap: float
    overlap_k: int
    min_spearman: float
    min_overlap: float

    @property
    def spearman_ok(self) -> bool:
        return self.spearman >= self.min_spearman

    @property
    def overlap_ok(self) -> bool:
        return self.overlap >= self.min_overlap

    @property
    def passed(self) -> bool:
        return self.spearman_ok and self.overlap_ok


def hypothesis_3_3(rep: "BenchmarkReport",
                   config: Mapping[str, Any]) -> Hypothesis33 | None:
    """ตัดสินสมมติฐาน 3.3 จากแบบจำลองหลักที่ config กำหนด"""
    hcfg = config.get("analysis", {}).get("hypothesis_3_3") or {}
    if not hcfg:
        return None

    algo = str(config.get("surrogate", {}).get("algo", ""))
    wanted = {"XGBRegressor": "xgboost",
              "RandomForestRegressor": "random_forest"}.get(algo, "")
    rows = [r for r in (rep.results or []) if r.name == wanted]
    if not rows:
        return None

    r = rows[0]
    k = int(hcfg.get("overlap_k", 20))
    return Hypothesis33(
        model=r.name,
        spearman=float(r.metrics["spearman"].value),
        overlap=float(r.overlap.get(k, float("nan"))),
        overlap_k=k,
        min_spearman=float(hcfg.get("min_spearman", 0.60)),
        min_overlap=float(hcfg.get("min_overlap", 0.50)))


def run_benchmark(
    db, config: Mapping[str, Any], receptor_name: str | None = None,
    models: Sequence[str] | None = None,
) -> BenchmarkReport:
    import time

    from .surrogate import featurize
    from .rank_results import _receptor_for_target

    name = receptor_name or _receptor_for_target(config, "CRAF")
    row = db.conn.execute(
        "SELECT id FROM receptors WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise SetupError(
            "ยังไม่มี receptor ชื่อ {} ในฐานข้อมูล\n"
            "ขั้นตอนก่อนหน้า: enqueue -> dock".format(name))

    rows = db.conn.execute(
        """SELECT st.smiles AS smiles, sc.affinity AS affinity
             FROM scores sc JOIN jobs j ON j.id = sc.job_id
             JOIN structures st ON st.id = j.structure_id
            WHERE j.receptor_id = ? ORDER BY st.id""", (int(row["id"]),)).fetchall()
    if len(rows) < 50:
        raise SetupError(
            "คะแนน docking ของ {} มีเพียง {} ตัว น้อยเกินกว่าจะเทียบโมเดลได้\n"
            "ขั้นตอนก่อนหน้า: python -m src.cli dock".format(name, len(rows)))

    smiles = [r["smiles"] for r in rows]
    y = np.array([float(r["affinity"]) for r in rows])

    scfg = config.get("surrogate", {})
    acfg = config["analysis"]
    n_splits = int(scfg.get("cv_folds", 5))
    seed = int(config.get("select", {}).get("random_seed", 42))
    rounds = int(acfg.get("bootstrap_rounds", 1000))
    k_values = [int(k) for k in acfg.get("k_values", [10, 20, 50])]

    X = featurize(smiles, config)
    folds = scaffold_folds(smiles, n_splits, seed)

    want = list(models) if models else available_models()
    have = set(available_models())
    skipped: dict[str, str] = {}
    results: list[ModelResult] = []

    for mname in [m for m in MODEL_ORDER if m in want]:
        if mname not in have:
            skipped[mname] = "ยังไม่ได้ติดตั้งไลบรารี — pip install {}".format(mname)
            continue

        oof = np.full(len(y), np.nan)
        t0 = time.perf_counter()
        for train, test in folds:
            model = FACTORIES[mname](seed)
            model.fit(X[train], y[train])
            oof[test] = model.predict(X[test])
        secs = time.perf_counter() - t0

        results.append(ModelResult(
            name=mname,
            metrics=metrics_with_ci(y, oof, rounds, seed),
            overlap={k: top_k_overlap(y, oof, k) for k in k_values},
            fit_seconds=secs, n=len(y), oof=oof))

    rep = BenchmarkReport(
        receptor=name, n_molecules=len(y), n_splits=n_splits,
        n_features=int(X.shape[1]), k_values=k_values,
        results=results, skipped=skipped, versions=library_versions(),
        y_true=y, bootstrap_rounds=rounds, seed=seed)
    rep.hypothesis = hypothesis_3_3(rep, config)
    return rep


# ===========================================================================
# CLI
# ===========================================================================

def _runner_up_json(rep: "BenchmarkReport") -> dict[str, Any] | None:
    """ผลเทียบคู่ที่สูสีที่สุดครบทุกตัววัด สำหรับเก็บลงไฟล์ผล"""
    detail = rep.runner_up_detail()
    if detail is None:
        return None
    best, other, metrics = detail
    return {"best": best, "other": other,
            "metrics": {name: asdict(d) for name, d in metrics.items()}}


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="เทียบโมเดลเรียนรู้ของเครื่องบนข้อมูลและการแบ่งชุดเดียวกัน")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", default=None)
    ap.add_argument("--models", nargs="*", choices=MODEL_ORDER)
    ap.add_argument("--out", default="data/processed/ml_benchmark.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    rep = run_benchmark(db, config, args.receptor, args.models)

    print("=" * 86)
    print(rep.summary())
    print("=" * 86)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "receptor": rep.receptor, "n_molecules": rep.n_molecules,
        "n_splits": rep.n_splits, "n_features": rep.n_features,
        "k_values": rep.k_values,
        "results": [{"name": r.name, "n": r.n, "fit_seconds": r.fit_seconds,
                     "metrics": {k: asdict(v) for k, v in r.metrics.items()},
                     "top_k_overlap": {str(k): v for k, v in r.overlap.items()}}
                    for r in rep.results],
        "skipped": rep.skipped,
        "library_versions": rep.versions,
        "paired_spearman_delta": [
            {"best": b, "other": o, **asdict(d)} for b, o, d in rep.paired_table()],
        "runner_up_detail": _runner_up_json(rep),
        "hypothesis_3_3": (
            {**asdict(rep.hypothesis),
             "spearman_ok": rep.hypothesis.spearman_ok,
             "overlap_ok": rep.hypothesis.overlap_ok,
             "passed": rep.hypothesis.passed}
            if rep.hypothesis is not None else None),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
