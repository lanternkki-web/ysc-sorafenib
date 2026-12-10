# -*- coding: utf-8 -*-
"""
cascade.py — กลยุทธ์เลือกโมเลกุลมา dock และการวัดผล (ตอนที่ 7)

คำถามที่โมดูลนี้ตอบ
---------------------------------------------------------------------------
"ถ้าเลือกโมเลกุลมา dock อย่างฉลาด จะเจอตัวที่ดีได้ครบพอ ๆ กับการ dock ทุกตัว
 โดยใช้เวลาเครื่องน้อยกว่ามากไหม"

docking ทั้งไลบรารีใช้เวลาหลายวัน ถ้าเลือก dock แค่ส่วนหนึ่งแล้วยังเจอ
โมเลกุลที่ดีที่สุดได้เกือบครบ แปลว่าเราประหยัดเวลาไปได้จริง
ตัวเลขที่ตอบคำถามนี้คือ recall@K ที่งบประมาณต่าง ๆ ไม่ใช่ความแม่นของโมเดล

ทำไมต้องมี random เป็นเส้นฐาน
---------------------------------------------------------------------------
ถ้าไม่มีเส้นฐาน กราฟ recall ที่สวยงามก็ตีความไม่ได้ เพราะการสุ่มเฉย ๆ
ก็ได้ recall สูงอยู่แล้วเมื่องบมากพอ สิ่งที่ต้องพิสูจน์คือกลยุทธ์ที่ฉลาด
"ชนะการสุ่ม" ที่งบเท่ากัน ไม่ใช่แค่ "ได้ recall สูง"

ถ้าผลออกมาว่าไม่ชนะ นั่นก็เป็นผลที่ต้องรายงานตามตรง

🔴 ชุดกลยุทธ์ถูกตรึงไว้ใน config.yaml ตั้งแต่ก่อนเห็นผล
---------------------------------------------------------------------------
การเพิ่มกลยุทธ์ที่หกหลังเห็นว่าห้าตัวแรกแพ้ random คือการเลือกคำตอบที่อยากได้
ไม่ใช่การวัดผล โมดูลนี้จึงอ่านรายชื่อกลยุทธ์จาก config ไม่ให้ใส่เพิ่มกลางทาง
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import SetupError

# ชุดกลยุทธ์ทั้งหมดที่โมดูลนี้รู้จัก — ตรงกับ active_learning.strategies ใน config
STRATEGY_NAMES: tuple[str, ...] = (
    "random", "greedy", "uncertainty", "ucb", "greedy_diverse",
)


@dataclass
class Candidates:
    """
    โมเลกุลที่ยังไม่ได้ dock พร้อมสิ่งที่โมเดลคิดเกี่ยวกับมัน

    smiles จำเป็นเฉพาะกลยุทธ์ที่ต้องวัดความคล้าย (greedy_diverse)
    กลยุทธ์อื่นไม่ต้องใช้ จึงปล่อยเป็น None ได้
    """
    ids: list[int]
    predicted: np.ndarray
    sigma: np.ndarray
    smiles: list[str] | None = None

    def __post_init__(self) -> None:
        n = len(self.ids)
        if len(self.predicted) != n or len(self.sigma) != n:
            raise ValueError(
                "จำนวนไม่ตรงกัน: ids={} predicted={} sigma={}".format(
                    n, len(self.predicted), len(self.sigma)))
        if self.smiles is not None and len(self.smiles) != n:
            raise ValueError("จำนวน smiles ไม่ตรงกับ ids")

    def __len__(self) -> int:
        return len(self.ids)


# ===========================================================================
# กลยุทธ์แต่ละตัว
# ===========================================================================

def _pick_random(cand: Candidates, n: int, config, seed: int) -> list[int]:
    """
    เส้นฐาน — สุ่มล้วน ไม่มองค่าทำนายหรือความไม่แน่นอนเลย

    ความ "ไม่ฉลาด" ของกลยุทธ์นี้คือคุณสมบัติ ไม่ใช่ข้อบกพร่อง
    ถ้าเผลอให้มันมองค่าทำนาย เส้นฐานจะสูงเกินจริง แล้วกลยุทธ์อื่น
    จะดูเหมือนไม่ช่วยอะไรทั้งที่ช่วย
    """
    return random.Random(seed).sample(list(cand.ids), n)


def _pick_greedy(cand: Candidates, n: int, config, seed: int) -> list[int]:
    """เอาค่าทำนายดีที่สุด — คะแนน docking ยิ่งติดลบมากยิ่งดี"""
    order = np.argsort(cand.predicted, kind="stable")
    return [cand.ids[i] for i in order[:n]]


def _pick_uncertainty(cand: Candidates, n: int, config, seed: int) -> list[int]:
    """
    เอาตัวที่ต้นไม้ในป่าเห็นไม่ตรงกันมากที่สุด

    ไม่สนว่าค่าทำนายดีหรือแย่ เป้าหมายคือให้โมเดลรอบถัดไปฉลาดขึ้น
    ไม่ใช่เจอโมเลกุลดีในรอบนี้
    """
    order = np.argsort(-cand.sigma, kind="stable")
    return [cand.ids[i] for i in order[:n]]


def _pick_ucb(cand: Candidates, n: int, config, seed: int) -> list[int]:
    """
    ผสมระหว่างค่าทำนายกับความไม่แน่นอน

    คะแนน = predicted - kappa x sigma ยิ่งติดลบยิ่งถูกเลือกก่อน
    โมเลกุลที่ทำนายได้ปานกลางแต่ไม่แน่ใจสูง จะได้คะแนนดีขึ้น
    เพราะ "มันอาจดีกว่าที่คิดก็ได้" ซึ่งเป็นเหตุผลที่ควรลอง dock
    """
    kappa = float(config["active_learning"]["ucb_kappa"])
    score = cand.predicted - kappa * cand.sigma
    order = np.argsort(score, kind="stable")
    return [cand.ids[i] for i in order[:n]]


def _pick_greedy_diverse(cand: Candidates, n: int, config, seed: int) -> list[int]:
    """
    เอาตัวที่ค่าทำนายดี แต่ไม่เอาญาติสนิทมาซ้ำกัน

    ทำไมต้องมีกลยุทธ์นี้
    ------------------------------------------------------------------
    อนุพันธ์ของซอราเฟนิบจำนวนมากต่างกันแค่หมู่แทนที่เล็ก ๆ ถ้าเรียงตาม
    ค่าทำนายแล้วหยิบจากบนลงล่าง จะได้ญาติสนิทติดกันมาทั้งชุด
    การ dock ของที่แทบเหมือนกันสามตัวให้ข้อมูลใหม่น้อยมากเมื่อเทียบกับ
    เวลาเครื่องที่เสียไป และโมเดลรอบถัดไปก็แทบไม่ได้เรียนรู้อะไรเพิ่ม

    วิธี: คัดผู้สมัครที่ค่าทำนายดีที่สุดมาเป็นกลุ่มใหญ่ก่อน แล้วค่อยเลือก
    ตัวที่กระจายจากในกลุ่มนั้นด้วย MaxMinPicker ตัวเดียวกับที่ใช้เลือก seed set
    โดยบังคับให้ตัวที่ทำนายดีที่สุดถูกเลือกเป็นลำดับแรกเสมอ
    """
    if cand.smiles is None:
        raise ValueError("กลยุทธ์ greedy_diverse ต้องใช้ smiles แต่ไม่ได้รับมา")

    from .select import fingerprints_for, pick_diverse_indices

    acfg = config["active_learning"]
    pool_size = min(len(cand), n * int(acfg["diverse_pool_multiplier"]))

    # กลุ่มผู้สมัคร: ตัวที่ค่าทำนายดีที่สุด pool_size ตัว
    order = np.argsort(cand.predicted, kind="stable")[:pool_size]
    pool_positions = [int(i) for i in order]

    fps = fingerprints_for([cand.smiles[i] for i in pool_positions], config)
    # ตำแหน่ง 0 ของ pool คือตัวที่ค่าทำนายดีที่สุด บังคับให้ติดชุดเสมอ
    chosen = pick_diverse_indices(fps, n_pick=n, seed=seed, first_picks=[0])
    return [cand.ids[pool_positions[i]] for i in chosen]


_STRATEGIES = {
    "random": _pick_random,
    "greedy": _pick_greedy,
    "uncertainty": _pick_uncertainty,
    "ucb": _pick_ucb,
    "greedy_diverse": _pick_greedy_diverse,
}


def pick_batch(
    strategy: str,
    candidates: Candidates,
    n: int,
    config: Mapping[str, Any],
    seed: int,
) -> list[int]:
    """
    เลือกโมเลกุล n ตัวมา dock ในรอบถัดไป คืนรายการ id

    ทุกกลยุทธ์ต้องทำตามสัญญาเดียวกัน: คืนจำนวนที่ขอเป๊ะ (หรือเท่าที่เหลือ)
    ไม่ซ้ำ และอยู่ในชุดผู้สมัครเท่านั้น ถ้ากลยุทธ์ใดใช้งบไม่เท่ากัน
    กราฟ budget-vs-recall จะเทียบกันไม่ได้ ซึ่งทำให้ทั้งการทดลองเสียเปล่า
    """
    if strategy not in _STRATEGIES:
        raise ValueError("ไม่รู้จักกลยุทธ์ {!r} — ที่มี: {}".format(
            strategy, ", ".join(STRATEGY_NAMES)))
    if n <= 0:
        return []

    n = min(int(n), len(candidates))
    if n == len(candidates):
        # ขอมากกว่าหรือเท่าที่เหลือ: คืนทั้งหมด ไม่ต้องเสียเวลาคำนวณ
        # และทำให้รอบสุดท้ายของการทดลองไม่พัง
        return list(candidates.ids)

    return _STRATEGIES[strategy](candidates, n, config, seed)


# ===========================================================================
# การวัดผล
# ===========================================================================

def recall_at_k(
    revealed_ids: Sequence[int],
    true_affinity: Mapping[int, float],
    k: int,
) -> float:
    """
    ในบรรดา K ตัวที่ดีที่สุดจริง ๆ เราหาเจอแล้วกี่ส่วน (0.0 - 1.0)

    ทำไมวัดด้วย recall ไม่ใช่ความแม่นของโมเดล
    ------------------------------------------------------------------
    โมเดลจะทำนายคลาดเคลื่อนแค่ไหนไม่สำคัญ ถ้ามันพาเราไปเจอโมเลกุลที่ดี
    ได้ครบ ในทางกลับกันโมเดลที่ RMSE ต่ำแต่พลาดตัวที่ดีที่สุดไปก็ไม่มีประโยชน์
    recall@K จึงเป็นตัวเลขที่ตรงกับสิ่งที่โครงงานนี้อยากรู้จริง ๆ

    true_affinity = คะแนน docking จริงของทุกตัวที่ dock แล้ว (ยิ่งติดลบยิ่งดี)
    """
    k = int(k)
    if k <= 0:
        raise ValueError("K ต้องมากกว่า 0 ได้รับ {}".format(k))
    if k > len(true_affinity):
        raise ValueError(
            "ขอ K={} แต่มีคะแนนจริงแค่ {} ตัว — คำถามนี้ตอบไม่ได้".format(
                k, len(true_affinity)))

    # เรียงตามคะแนนก่อน แล้วตามด้วย id เพื่อให้ลำดับแน่นอนเมื่อคะแนนเท่ากัน
    ranked = sorted(true_affinity, key=lambda mid: (true_affinity[mid], mid))
    best_k = set(ranked[:k])
    found = best_k & set(revealed_ids)
    return len(found) / float(k)


# ===========================================================================
# การจำลอง budget-vs-recall
# ===========================================================================

@dataclass
class SimulationResult:
    """เส้นหนึ่งเส้นบนกราฟ budget-vs-recall"""
    strategy: str
    k: int
    budgets: list[int] = field(default_factory=list)
    recall: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"strategy": self.strategy, "k": self.k,
                "budgets": self.budgets, "recall": self.recall}


def compare_to_baseline(
    results: Sequence[SimulationResult],
    baseline: str = "random",
) -> dict[str, list[float]]:
    """
    ส่วนต่างของ recall เทียบกับเส้นฐาน ที่ "ทุกงบ" ไม่ใช่เฉพาะงบสุดท้าย

    ทำไมต้องทุกงบ
    ------------------------------------------------------------------
    ถ้าจำนวนรอบมากพอจน dock ครบทุกตัว งบสุดท้ายจะเป็นจุดที่ทุกกลยุทธ์ได้
    recall 100% เท่ากันหมดโดยอัตโนมัติ การสรุปที่จุดเดียวนั้นจึงบอกว่า
    "ทุกกลยุทธ์เท่ากัน" เสมอ ทั้งที่ระหว่างทางอาจต่างกันมหาศาล

    และการเลือกรายงานเฉพาะงบที่ส่วนต่างมากที่สุดก็ไม่ได้ เพราะนั่นคือ
    การเลือกตัวเลขที่สวยที่สุดมาเล่า คืนทั้งเส้นแล้วให้คนอ่านเห็นทั้งหมด
    จึงเป็นทางเดียวที่ซื่อตรง
    """
    by_name = {r.strategy: r for r in results}
    if baseline not in by_name:
        raise ValueError(
            "ไม่มีเส้นฐาน {!r} ในผลการจำลอง — เทียบไม่ได้ "
            "(ตัวเลข recall ลอย ๆ ที่ไม่มีเส้นฐานตีความไม่ได้)".format(baseline))

    base = by_name[baseline]
    out: dict[str, list[float]] = {}
    for r in results:
        if r.strategy == baseline:
            continue
        if r.budgets != base.budgets:
            raise ValueError(
                "กลยุทธ์ {} วัดที่งบคนละชุดกับเส้นฐาน จึงเทียบกันไม่ได้: "
                "{} กับ {}".format(r.strategy, r.budgets, base.budgets))
        out[r.strategy] = [a - b for a, b in zip(r.recall, base.recall)]
    return out


# ===========================================================================
# การรันหลาย seed — ช่วงความเชื่อมั่นของ recall
#
# กรรมการสาขาคอมพิวเตอร์ถามแน่ ๆ ว่า "รันครั้งเดียวหรือ" การรันครั้งเดียว
# แล้วบอกว่ากลยุทธ์ A ชนะ B ตีความไม่ได้ เพราะอาจเป็นแค่ความบังเอิญของ
# การสุ่มในรอบนั้น การรันซ้ำหลาย seed แล้วรายงานค่าเฉลี่ยพร้อมช่วง จึงเป็น
# สิ่งเดียวที่ทำให้ข้อสรุป "ชนะ/ไม่ชนะ" มีความหมาย
#
# 🔴 ไม่ต้อง dock อะไรเพิ่มเลย — เล่นย้อนบนคะแนนที่มีแล้ว ใช้แค่เวลา CPU
# ===========================================================================

@dataclass
class MultiSeedResult:
    """เส้น recall หนึ่งกลยุทธ์ เฉลี่ยข้ามหลาย seed พร้อมช่วงความเชื่อมั่น"""
    strategy: str
    k: int
    n_seeds: int
    budgets: list[int] = field(default_factory=list)
    mean_recall: list[float] = field(default_factory=list)
    lo: list[float] = field(default_factory=list)
    hi: list[float] = field(default_factory=list)
    per_seed_recall: list[list[float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy, "k": self.k, "n_seeds": self.n_seeds,
            "budgets": self.budgets, "mean_recall": self.mean_recall,
            "lo": self.lo, "hi": self.hi,
            "per_seed_recall": self.per_seed_recall,
        }


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / float(len(xs))


def aggregate_seeds(
    results: Sequence[SimulationResult],
    *,
    bootstrap_rounds: int,
    seed: int,
    alpha: float = 0.05,
) -> MultiSeedResult:
    """
    รวมผลของกลยุทธ์เดียวกันที่รันมาหลาย seed ให้เป็นค่าเฉลี่ย + ช่วงความเชื่อมั่น

    ช่วงความเชื่อมั่นมาจาก bootstrap ของ "ค่าเฉลี่ยข้าม seed" ที่แต่ละงบ
    ไม่ใช่ค่าเบี่ยงเบนภายในรันเดียว — สิ่งที่อยากรู้คือ "ถ้าเปลี่ยน seed
    ค่าเฉลี่ยจะแกว่งแค่ไหน" ซึ่งตอบคำถามเรื่องความบังเอิญของการรันโดยตรง

    🔴 ทุก seed ต้องวัดที่งบชุดเดียวกัน ไม่งั้นเฉลี่ยข้าม seed ไม่ได้
    """
    from .evaluate import bootstrap_ci

    if not results:
        raise ValueError("ไม่มีผลการรันให้รวม — ต้องมีอย่างน้อยหนึ่ง seed")
    names = {r.strategy for r in results}
    if len(names) != 1:
        raise ValueError(
            "aggregate_seeds รับได้ทีละกลยุทธ์เท่านั้น แต่ได้: {}".format(
                ", ".join(sorted(names))))
    base_budgets = results[0].budgets
    for r in results:
        if r.budgets != base_budgets:
            raise ValueError(
                "seed ต่าง ๆ วัดที่งบคนละชุด เฉลี่ยข้ามกันไม่ได้: "
                "{} กับ {}".format(r.budgets, base_budgets))

    per_seed = [list(r.recall) for r in results]
    mean_recall: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    for b in range(len(base_budgets)):
        column = [row[b] for row in per_seed]
        interval = bootstrap_ci(
            column, _mean, rounds=bootstrap_rounds, seed=seed + b, alpha=alpha)
        mean_recall.append(interval.value)
        lo.append(interval.lo)
        hi.append(interval.hi)

    return MultiSeedResult(
        strategy=results[0].strategy, k=results[0].k, n_seeds=len(results),
        budgets=list(base_budgets), mean_recall=mean_recall, lo=lo, hi=hi,
        per_seed_recall=per_seed)


def paired_diff_vs_random(
    by_strategy: Mapping[str, Sequence[SimulationResult]],
    *,
    bootstrap_rounds: int,
    seed: int,
    baseline: str = "random",
    alpha: float = 0.05,
) -> dict[str, list["Interval"]]:
    """
    ส่วนต่างของ recall เทียบเส้นฐาน จับคู่ที่ seed เดียวกัน ทุกงบ

    ทำไมต้องจับคู่ที่ seed เดียวกัน
    ------------------------------------------------------------------
    กลยุทธ์ฉลาดกับ random ที่ seed เดียวกันเจอความสุ่มชุดเดียวกัน การลบกัน
    "ภายใน seed" ก่อนแล้วค่อยหาช่วงของผลต่าง จึงตัดความแปรปรวนร่วมออกไป
    เหลือเฉพาะผลของกลยุทธ์จริง ๆ (paired comparison) ช่วงที่ได้จึงแคบกว่า
    และตอบตรงคำถามว่า "กลยุทธ์นี้ชนะ random อย่างมีนัยหรือไม่"

    ถ้าช่วงคร่อมศูนย์ แปลว่ายังสรุปไม่ได้ว่าชนะ — ต้องรายงานตามตรง
    """
    from .evaluate import Interval, bootstrap_ci

    if baseline not in by_strategy:
        raise ValueError(
            "ไม่มีเส้นฐาน {!r} จึงหาส่วนต่างไม่ได้".format(baseline))
    base_runs = list(by_strategy[baseline])
    base_budgets = base_runs[0].budgets
    n_seeds = len(base_runs)

    out: dict[str, list[Interval]] = {}
    for name, runs in by_strategy.items():
        if name == baseline:
            continue
        runs = list(runs)
        if len(runs) != n_seeds:
            raise ValueError(
                "กลยุทธ์ {} รันมา {} seed แต่เส้นฐานมี {} seed จับคู่ไม่ได้"
                .format(name, len(runs), n_seeds))
        for r in runs:
            if r.budgets != base_budgets:
                raise ValueError(
                    "กลยุทธ์ {} วัดที่งบคนละชุดกับเส้นฐาน จับคู่ไม่ได้".format(name))
        intervals: list[Interval] = []
        for b in range(len(base_budgets)):
            diffs = [runs[i].recall[b] - base_runs[i].recall[b]
                     for i in range(n_seeds)]
            intervals.append(bootstrap_ci(
                diffs, _mean, rounds=bootstrap_rounds, seed=seed + b, alpha=alpha))
        out[name] = intervals
    return out


def multiseed_recall(
    pool_ids: Sequence[int],
    true_affinity: Mapping[int, float],
    seed_ids: Sequence[int],
    smiles_by_id: Mapping[int, str],
    config: Mapping[str, Any],
    k: int,
    *,
    strategies: Sequence[str],
    seeds: Sequence[int],
    bootstrap_rounds: int,
    boot_seed: int,
) -> tuple[dict[str, MultiSeedResult], dict[str, list["Interval"]]]:
    """
    รันทุกกลยุทธ์ซ้ำที่หลาย seed แล้วคืน (ค่าเฉลี่ย+ช่วง, ส่วนต่างเทียบ random)

    แต่ละ seed เปลี่ยนทั้งลำดับการสุ่ม batch และ random_state ของโมเดล จึงเป็น
    การรันที่อิสระต่อกันจริง ไม่ใช่รันเดิมซ้ำ ๆ
    """
    by_strategy: dict[str, list[SimulationResult]] = {}
    for name in strategies:
        runs: list[SimulationResult] = []
        for s in seeds:
            runs.append(simulate_strategy(
                strategy=name, pool_ids=pool_ids, true_affinity=true_affinity,
                seed_ids=seed_ids, smiles_by_id=smiles_by_id, config=config,
                k=k, seed=int(s), surrogate_seed=int(s)))
        by_strategy[name] = runs

    aggregates = {
        name: aggregate_seeds(runs, bootstrap_rounds=bootstrap_rounds, seed=boot_seed)
        for name, runs in by_strategy.items()
    }
    diffs: dict[str, list[Interval]] = {}
    if any(name == "random" for name in strategies):
        diffs = paired_diff_vs_random(
            by_strategy, bootstrap_rounds=bootstrap_rounds, seed=boot_seed)
    return aggregates, diffs


def _reseed_surrogate(config: Mapping[str, Any], surrogate_seed: int) -> dict:
    """
    คืน config ชุดใหม่ที่เปลี่ยนเฉพาะ random_state ของ surrogate

    ทำไมต้องเปลี่ยนที่นี่ ไม่ใช่แค่ seed ของการสุ่ม batch
    ------------------------------------------------------------------
    XGBoost เป็นอัลกอริทึมกำหนดแน่นอน ถ้า random_state คงที่ โมเดลจะเหมือน
    เดิมเป๊ะทุกครั้งที่เทรนบนข้อมูลชุดเดิม กลยุทธ์ greedy/ucb/uncertainty ที่
    เรียงตามค่าทำนายจึงเดินเส้นทางเดิมเป๊ะทุก seed ทำให้ช่วงความเชื่อมั่น
    "แคบเป็นศูนย์" แบบหลอก ๆ

    ความแปรปรวนจริงรอบต่อรอบมาจาก subsample=0.8 กับ colsample_bytree=0.6
    ซึ่งสุ่มแถวและคอลัมน์ตาม random_state การรันหลาย seed ที่ซื่อตรงจึงต้อง
    เปลี่ยน random_state ของโมเดลด้วย ไม่ใช่แค่ลำดับการสุ่ม batch
    """
    import copy
    reseeded = copy.deepcopy(dict(config))
    hp = dict(reseeded.get("surrogate", {}).get("hyperparams", {}))
    hp["random_state"] = int(surrogate_seed)
    reseeded.setdefault("surrogate", {})["hyperparams"] = hp
    return reseeded


def _fit_predict(
    train_ids: Sequence[int],
    pool_ids: Sequence[int],
    true_affinity: Mapping[int, float],
    smiles_by_id: Mapping[int, str],
    config: Mapping[str, Any],
    surrogate_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    เทรนโมเดลจากตัวที่ dock แล้ว และทำนายตัวที่ยังไม่ได้ dock

    ใช้ featurize กับไฮเปอร์พารามิเตอร์ชุดเดียวกับ src/surrogate.py เพื่อให้
    สิ่งที่วัดในการจำลองคือสิ่งเดียวกับที่จะเกิดขึ้นจริงตอนใช้งาน
    ไม่ใช่โมเดลคนละตัวที่บังเอิญชื่อเหมือนกัน

    surrogate_seed: ถ้าระบุ จะเปลี่ยน random_state ของโมเดลเป็นค่านี้ เพื่อให้
    การรันหลาย seed ได้โมเดลที่ต่างกันจริง (ดู _reseed_surrogate) ถ้าเป็น None
    จะใช้ค่าจาก config ตามเดิม ทำให้ผลรันครั้งเดียวไม่เปลี่ยนจากของเก่า
    """
    from .surrogate import build_surrogate, featurize

    cfg = config if surrogate_seed is None else _reseed_surrogate(config, surrogate_seed)

    X_train = featurize([smiles_by_id[i] for i in train_ids], cfg)
    y_train = np.asarray([float(true_affinity[i]) for i in train_ids])

    model = build_surrogate(cfg)
    model.fit(X_train, y_train)

    X_pool = featurize([smiles_by_id[i] for i in pool_ids], cfg)
    return model.predict_with_uncertainty(X_pool)


def simulate_strategy(
    strategy: str,
    pool_ids: Sequence[int],
    true_affinity: Mapping[int, float],
    seed_ids: Sequence[int],
    smiles_by_id: Mapping[int, str],
    config: Mapping[str, Any],
    k: int,
    seed: int = 42,
    surrogate_seed: int | None = None,
) -> SimulationResult:
    """
    จำลองว่าถ้าใช้กลยุทธ์นี้ จะเจอโมเลกุลที่ดีได้ครบแค่ไหนเมื่อใช้งบเท่าไร

    ทำไมจำลองได้โดยไม่ต้อง dock จริงซ้ำ
    ------------------------------------------------------------------
    ทำบนโมเลกุลที่ "มีคะแนนจริงอยู่แล้ว" แล้วแกล้งทำเป็นว่ายังไม่รู้คะแนน
    ค่อย ๆ เปิดเผยทีละรอบตามที่กลยุทธ์เลือก วิธีนี้เทียบกลยุทธ์ได้หลายแบบ
    บนข้อมูลชุดเดียวกันโดยไม่เสียเวลาเครื่องเพิ่มเลยแม้แต่วินาทีเดียว

    ข้อจำกัดที่ต้องบอกในรายงาน: กลยุทธ์เลือกได้เฉพาะจากตัวที่ dock ไปแล้ว
    เท่านั้น ผลที่ได้จึงเป็นการประมาณบนชุดนั้น ไม่ใช่ทั้งไลบรารี
    """
    acfg = config["active_learning"]
    batch_size = int(acfg["batch_size"])
    n_rounds = int(acfg["n_rounds"])

    revealed = list(dict.fromkeys(seed_ids))       # ตัดซ้ำแต่คงลำดับ
    result = SimulationResult(strategy=strategy, k=int(k))
    result.budgets.append(len(revealed))
    result.recall.append(recall_at_k(revealed, true_affinity, k))

    for round_no in range(1, n_rounds + 1):
        seen = set(revealed)
        remaining = [i for i in pool_ids if i not in seen]
        if not remaining:
            break

        if strategy == "random":
            # เส้นฐานต้องไม่แตะโมเดลเลย ไม่งั้นมันไม่ใช่เส้นฐานอีกต่อไป
            predicted = np.zeros(len(remaining))
            sigma = np.zeros(len(remaining))
        else:
            predicted, sigma = _fit_predict(
                revealed, remaining, true_affinity, smiles_by_id, config,
                surrogate_seed=surrogate_seed)

        batch = pick_batch(
            strategy,
            Candidates(ids=list(remaining), predicted=predicted, sigma=sigma,
                       smiles=[smiles_by_id[i] for i in remaining]),
            n=batch_size, config=config, seed=seed + round_no,
        )
        revealed.extend(batch)
        result.budgets.append(len(revealed))
        result.recall.append(recall_at_k(revealed, true_affinity, k))

    return result


# ===========================================================================
# CLI
# ===========================================================================

def load_scored_structures(db, receptor_id: int) -> tuple[dict[int, float], dict[int, str]]:
    """ดึงโครงสร้างที่มีคะแนน docking จริงของ receptor นี้"""
    rows = db.conn.execute(
        """
        SELECT st.id AS sid, st.smiles AS smiles, st.molecule_id AS mol_id,
               sc.affinity AS affinity
          FROM scores sc
          JOIN jobs j        ON j.id = sc.job_id
          JOIN structures st ON st.id = j.structure_id
         WHERE j.receptor_id = ?
         ORDER BY st.id
        """,
        (receptor_id,),
    ).fetchall()
    affinity = {int(r["sid"]): float(r["affinity"]) for r in rows}
    smiles = {int(r["sid"]): r["smiles"] for r in rows}
    return affinity, smiles


def seed_structure_ids(db, selection_path: str | Path, scored: Mapping[int, float]) -> list[int]:
    """
    แปลง seed set ที่ src/select.py บันทึกไว้ (เป็น molecule_id) ให้เป็น structure_id

    ต้องใช้ seed set ตัวเดียวกับที่ประกาศไว้ ไม่ใช่หยิบตัวแรก ๆ มาแทน
    เพราะ seed set ถูกเลือกด้วย MaxMinPicker ให้กระจายทั่ว chemical space
    ถ้าเปลี่ยนจุดตั้งต้น ผลการเทียบกลยุทธ์จะไม่ใช่สิ่งที่ออกแบบไว้
    """
    p = Path(selection_path)
    if not p.exists():
        raise SetupError(
            "ไม่พบไฟล์การแบ่งไลบรารีที่ {}\n"
            "  สร้างด้วย: python -m src.cli select".format(p))

    payload = json.loads(p.read_text(encoding="utf-8"))
    wanted = set(payload["seed_set_molecule_ids"])
    rows = db.conn.execute("SELECT id, molecule_id FROM structures ORDER BY id").fetchall()
    return [int(r["id"]) for r in rows
            if int(r["molecule_id"]) in wanted and int(r["id"]) in scored]


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .surrogate import resolve_receptor_id

    ap = argparse.ArgumentParser(
        description="ตอนที่ 7: เทียบกลยุทธ์เลือกโมเลกุลมา dock (active learning)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", help="ชื่อ receptor เช่น craf_model")
    ap.add_argument("--selection", default="data/processed/selection.json",
                    help="ไฟล์การแบ่งไลบรารีจาก src.cli select")
    ap.add_argument("--k", type=int, help="ค่า K ของ recall@K (ไม่ระบุ = analysis.primary_k)")
    ap.add_argument("--out", default="data/processed/al_comparison.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    receptor_id = resolve_receptor_id(db, args.receptor)
    scored, smiles_by_id = load_scored_structures(db, receptor_id)
    if not scored:
        raise SetupError(
            "ยังไม่มีคะแนน docking ของ receptor นี้\n"
            "  ขั้นตอนก่อนหน้า: python -m src.cli enqueue  แล้วตามด้วย dock")

    seed_ids = seed_structure_ids(db, args.selection, scored)
    if not seed_ids:
        raise SetupError(
            "seed set ยังไม่มีตัวไหนถูก dock เลย\n"
            "  ต้อง dock ให้ครอบคลุม seed set ก่อนจึงจะเทียบกลยุทธ์ได้")

    k = int(args.k if args.k is not None else config["analysis"]["primary_k"])
    pool_ids = sorted(scored)
    strategies = list(config["active_learning"]["strategies"])
    al_seed = int(config["active_learning"]["random_seed"])

    print("=" * 70)
    print("ตอนที่ 7 — เทียบกลยุทธ์เลือกโมเลกุลมา dock")
    print("=" * 70)
    print("  {:<34} {:,}".format("โมเลกุลที่มีคะแนนจริง", len(pool_ids)))
    print("  {:<34} {:,}".format("seed set (จุดตั้งต้น)", len(seed_ids)))
    print("  {:<34} recall@{}".format("ตัวชี้วัด", k))
    print()

    results = []
    for name in strategies:
        r = simulate_strategy(
            strategy=name, pool_ids=pool_ids, true_affinity=scored,
            seed_ids=seed_ids, smiles_by_id=smiles_by_id,
            config=config, k=k, seed=al_seed)
        results.append(r)

    header = results[0].budgets
    print("  {:<18}{}".format("กลยุทธ์", "".join("{:>9,}".format(b) for b in header)))
    print("  " + "-" * (18 + 9 * len(header)))
    for r in results:
        cells = "".join("{:>8.0%} ".format(v) for v in r.recall)
        print("  {:<18}{}".format(r.strategy, cells))

    if any(r.strategy == "random" for r in results):
        diffs = compare_to_baseline(results, baseline="random")
        print()
        print("  ส่วนต่างจากเส้นฐาน random ที่แต่ละงบ:")
        print("  {:<18}{}".format("", "".join("{:>9,}".format(b) for b in header)))
        print("  " + "-" * (18 + 9 * len(header)))
        for name, row in diffs.items():
            print("  {:<18}{}".format(
                name, "".join("{:>+8.0%} ".format(v) for v in row)))
        print()
        print("  หมายเหตุ: งบสุดท้ายมักเท่ากันหมดถ้า dock ครบทุกตัวแล้ว")
        print("  จุดที่น่าสนใจคือระหว่างทาง ว่าถึง recall สูงได้เร็วกว่าแค่ไหน")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"k": k, "receptor_id": receptor_id, "n_scored": len(pool_ids),
         "n_seed": len(seed_ids), "results": [r.as_dict() for r in results]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("บันทึกผล -> {}".format(out))
    print()
    print("⚠️  กลยุทธ์เลือกได้เฉพาะจากโมเลกุลที่ dock ไปแล้วเท่านั้น")
    print("   ตัวเลขนี้จึงเป็นการประมาณบนชุดที่มีคะแนน ไม่ใช่ทั้งไลบรารี")
    return 0


def format_multiseed(
    aggregates: Mapping[str, MultiSeedResult],
    diffs: Mapping[str, Sequence["Interval"]],
    *,
    k: int,
    seeds: Sequence[int],
    n_pool: int,
    n_seed: int,
) -> str:
    """รายงานผลการรันหลาย seed แบบอ่านได้ พร้อมช่วงความเชื่อมั่น"""
    any_result = next(iter(aggregates.values()))
    budgets = any_result.budgets
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("ตอนที่ 7 — active learning หลาย seed (ค่าเฉลี่ย + ช่วงความเชื่อมั่น)")
    lines.append("=" * 72)
    lines.append("  {:<34} {:,}".format("โมเลกุลที่มีคะแนนจริง", n_pool))
    lines.append("  {:<34} {:,}".format("seed set (จุดตั้งต้น)", n_seed))
    lines.append("  {:<34} recall@{}".format("ตัวชี้วัด", k))
    lines.append("  {:<34} {} seed".format("จำนวนการรันซ้ำ", len(seeds)))
    lines.append("")

    # ตารางค่าเฉลี่ย recall ต่องบ พร้อมช่วง [lo, hi]
    lines.append("  ค่าเฉลี่ย recall ข้าม seed (ในวงเล็บคือช่วงความเชื่อมั่น 95%):")
    head = "".join("{:>18,}".format(b) for b in budgets)
    lines.append("  {:<16}{}".format("กลยุทธ์", head))
    lines.append("  " + "-" * (16 + 18 * len(budgets)))
    for name, agg in aggregates.items():
        cells = ""
        for i in range(len(budgets)):
            cells += "{:>7.0%} [{:>3.0%},{:>3.0%}]".format(
                agg.mean_recall[i], agg.lo[i], agg.hi[i])
        lines.append("  {:<16}{}".format(name, cells))
    lines.append("")

    if diffs:
        lines.append("  ส่วนต่างจากเส้นฐาน random (จับคู่ที่ seed เดียวกัน):")
        lines.append("  {:<16}{}".format("กลยุทธ์", head))
        lines.append("  " + "-" * (16 + 18 * len(budgets)))
        for name, intervals in diffs.items():
            cells = ""
            for iv in intervals:
                mark = "✓" if (iv.excludes_zero and iv.value > 0) else (
                    "✗" if (iv.excludes_zero and iv.value < 0) else "·")
                cells += "{:>+7.0%} [{:>+3.0%},{:>+3.0%}]{}".format(
                    iv.value, iv.lo, iv.hi, mark)
            lines.append("  {:<16}{}".format(name, cells))
        lines.append("")
        lines.append("  ✓ = ชนะ random อย่างมีนัย (ช่วงไม่คร่อมศูนย์, บวก)")
        lines.append("  ✗ = แพ้ random อย่างมีนัย   · = ยังสรุปไม่ได้ (ช่วงคร่อมศูนย์)")
        lines.append("")

    lines.append("  วิธีอ่านผลอย่างซื่อตรง")
    lines.append("  " + "-" * 60)
    lines.append("  • ช่วงความเชื่อมั่นมาจากการรันซ้ำหลาย seed จริง ไม่ใช่รันครั้งเดียว")
    lines.append("    แต่ละ seed เปลี่ยนทั้งการสุ่ม batch และ random_state ของ XGBoost")
    lines.append("  • ถ้าช่วงส่วนต่างคร่อมศูนย์ ห้ามสรุปว่ากลยุทธ์นั้นชนะ random")
    lines.append("  • กลยุทธ์ที่ดีที่สุดมักขึ้นกับงบและค่า K และเป้าหมาย ไม่มีผู้ชนะเดียว")
    lines.append("    ตายตัว (สอดคล้องกับ Graff et al. 2021, Chem. Sci.)")
    lines.append("  • ⚠️ กลยุทธ์เลือกได้เฉพาะจากตัวที่ dock แล้ว ตัวเลขจึงเป็นการประมาณ")
    lines.append("    บนชุดที่มีคะแนน ไม่ใช่ทั้งไลบรารี")
    return "\n".join(lines)


def main_multiseed(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .surrogate import resolve_receptor_id

    ap = argparse.ArgumentParser(
        description="ตอนที่ 7: active learning หลาย seed (ค่าเฉลี่ย + ช่วงความเชื่อมั่น)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", help="ชื่อ receptor เช่น craf_model")
    ap.add_argument("--selection", default="data/processed/selection.json",
                    help="ไฟล์การแบ่งไลบรารีจาก src.cli select")
    ap.add_argument("--k", type=int, help="ค่า K ของ recall@K (ไม่ระบุ = analysis.primary_k)")
    ap.add_argument("--n-seeds", type=int, default=10,
                    help="จำนวนการรันซ้ำด้วย seed ต่างกัน (ค่าเริ่มต้น 10)")
    ap.add_argument("--strategies", nargs="+",
                    help="รายชื่อกลยุทธ์ (ไม่ระบุ = ตาม config ซึ่งประกาศล่วงหน้าแล้ว)")
    ap.add_argument("--out", default="data/processed/al_multiseed.json")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    receptor_id = resolve_receptor_id(db, args.receptor)
    scored, smiles_by_id = load_scored_structures(db, receptor_id)
    if not scored:
        raise SetupError(
            "ยังไม่มีคะแนน docking ของ receptor นี้\n"
            "  ขั้นตอนก่อนหน้า: python -m src.cli enqueue  แล้วตามด้วย dock")

    seed_ids = seed_structure_ids(db, args.selection, scored)
    if not seed_ids:
        raise SetupError(
            "seed set ยังไม่มีตัวไหนถูก dock เลย\n"
            "  ต้อง dock ให้ครอบคลุม seed set ก่อนจึงจะเทียบกลยุทธ์ได้")

    k = int(args.k if args.k is not None else config["analysis"]["primary_k"])
    pool_ids = sorted(scored)

    strategies = list(args.strategies) if args.strategies else list(
        config["active_learning"]["strategies"])
    unknown = [s for s in strategies if s not in STRATEGY_NAMES]
    if unknown:
        raise SetupError(
            "ไม่รู้จักกลยุทธ์: {}\n  ที่มี: {}".format(
                ", ".join(unknown), ", ".join(STRATEGY_NAMES)))

    # seed ต้องห่างกันพอ ไม่งั้นสมาชิก seed_ensemble (base..base+n) ซ้อนกัน
    # ข้ามรัน ทำให้รันดู "อิสระ" น้อยกว่าจริง จับด้วยการสุ่ม seed ใหญ่ ๆ จาก
    # master seed เดียว เก็บรายการไว้ใน JSON เพื่อให้ทำซ้ำได้
    master = int(config["active_learning"]["random_seed"])
    rng = random.Random(master)
    seeds = [rng.randrange(1, 2_000_000_000) for _ in range(int(args.n_seeds))]
    boot_seed = int(config["analysis"]["random_seed"]) if "random_seed" in config.get(
        "analysis", {}) else master
    bootstrap_rounds = int(config["analysis"].get("bootstrap_rounds", 1000))

    print("กำลังรัน {} กลยุทธ์ × {} seed — ใช้เวลา CPU อย่างเดียว ไม่ dock เพิ่ม"
          .format(len(strategies), len(seeds)))
    aggregates, diffs = multiseed_recall(
        pool_ids=pool_ids, true_affinity=scored, seed_ids=seed_ids,
        smiles_by_id=smiles_by_id, config=config, k=k,
        strategies=strategies, seeds=seeds,
        bootstrap_rounds=bootstrap_rounds, boot_seed=boot_seed)

    report = format_multiseed(
        aggregates, diffs, k=k, seeds=seeds, n_pool=len(pool_ids),
        n_seed=len(seed_ids))
    print(report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "k": k, "receptor_id": receptor_id, "n_scored": len(pool_ids),
        "n_seed": len(seed_ids), "seeds": seeds,
        "bootstrap_rounds": bootstrap_rounds,
        "aggregates": {n: a.as_dict() for n, a in aggregates.items()},
        "diff_vs_random": {
            n: [{"budget": aggregates[n].budgets[i], "value": iv.value,
                 "lo": iv.lo, "hi": iv.hi, "excludes_zero": iv.excludes_zero}
                for i, iv in enumerate(ivs)]
            for n, ivs in diffs.items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("บันทึกผล -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
