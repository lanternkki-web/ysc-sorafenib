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

        if self.results:
            best = max(self.results, key=lambda r: r.metrics["spearman"].value)
            others = [r for r in self.results if r.name != best.name]
            beaten = [r.name for r in others
                      if best.metrics["spearman"].value > r.metrics["spearman"].hi]
            L += ["", "-" * 86, ""]
            L.append("  Spearman สูงสุด: {} ({:.3f})".format(
                best.name, best.metrics["spearman"].value))
            if beaten:
                L.append("  ชนะออกนอกช่วงความเชื่อมั่นของ: {}".format(", ".join(beaten)))
            else:
                L += ["  🔴 ไม่ชนะโมเดลใดออกนอกช่วงความเชื่อมั่นเลย",
                      "     ต้องรายงานว่าผลต่างระหว่างโมเดลอยู่ในช่วง noise",
                      "     ห้ามสรุปว่าโมเดลใดดีกว่าเพียงเพราะเลขสวยกว่า"]

        for name, why in (self.skipped or {}).items():
            L.append("  ข้าม {}: {}".format(name, why))

        if self.versions:
            L += ["", "  เวอร์ชันไลบรารีที่ผลิตตัวเลขชุดนี้",
                  "    " + "  ".join("{} {}".format(k, v)
                                     for k, v in sorted(self.versions.items()))]
        return "\n".join(L)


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
            fit_seconds=secs, n=len(y)))

    return BenchmarkReport(
        receptor=name, n_molecules=len(y), n_splits=n_splits,
        n_features=int(X.shape[1]), k_values=k_values,
        results=results, skipped=skipped, versions=library_versions())


# ===========================================================================
# CLI
# ===========================================================================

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
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
