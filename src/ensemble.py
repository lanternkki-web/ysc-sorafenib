# -*- coding: utf-8 -*-
"""
ตอน ensemble docking ฝั่ง VEGFR2

รวมคะแนนจากสองโครงสร้าง — 4ASD (DFG-out มีซอราเฟนิบตกผลึกร่วม) และ
3WZD (DFG-in) — แล้ววัดว่าช่วยแยกสารออกฤทธิ์จากสารหลอกได้ดีขึ้นไหม

🔴 ทุกเกณฑ์และวิธีรวมคะแนนในไฟล์นี้ **ประกาศล่วงหน้าแล้ว** ใน
   docs/แผน-ensemble-docking.md (freeze ที่ commit 226b194) ห้ามเพิ่ม
   ตัวชี้วัด ห้ามเปลี่ยนวิธีรวม ห้ามเลือกรายงานเฉพาะค่าที่ออกมาสวย

สิ่งที่ประกาศไว้
----------------
- ตัวชี้วัดหลักห้าค่า : ROC-AUC, PR-AUC, EF1%, EF5%, BEDROC20
- วิธีรวมหลัก        : best-of-ensemble = MIN(affinity) ข้ามโครงสร้าง
                       (ขยายจาก load_affinities ที่ MIN ข้าม protonation อยู่แล้ว)
- วิธีรวมเทียบ       : Exponential Consensus Ranking (ECR) ของ
                       Palacio-Rodríguez et al. (2019) Sci Rep 9:5142
                       รวมด้วยอันดับ จึงไม่ขึ้นกับสเกลคะแนนของแต่ละโครงสร้าง
- เกณฑ์ "ensemble ช่วย" ต้องครบทั้งสองข้อ บน ROC-AUC, EF1%, BEDROC20
    1. ensemble สูงกว่าทั้ง 4ASD เดี่ยว และ 3WZD เดี่ยว
    2. ช่วง bootstrap 95% ของผลต่าง (ensemble ลบด้วยโครงสร้างเดี่ยวที่ดีกว่า
       ในค่านั้น) ไม่คร่อมศูนย์   (จับคู่ตามโมเลกุล 10,000 รอบ seed 20261210)
- รายงานทั้ง MIN และ ECR เสมอ ถ้าสองวิธีให้คำตอบต่างกัน นั่นคือผลที่ต้อง
  รายงาน ไม่ใช่เหตุผลให้เลือกตัวที่ชอบ

🔴 ต้องเทียบบนสารชุดเดียวกันเท่านั้น ถ้าโครงสร้างหนึ่งมีคะแนนของโมเลกุล
   ที่อีกโครงสร้างไม่มี ต้องตัดออกให้เหลือเฉพาะตัวที่มีครบทั้งสองก่อน
   คำนวณทุกค่า ไม่งั้นผลต่างที่เห็นอาจมาจากคนละชุดสาร
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .dude import bedroc, enrichment_factor, pr_auc, roc_auc
from .errors import SetupError

# --- ค่าที่ประกาศล่วงหน้า ห้ามแก้เพื่อให้ผลออกมาสวย ---
DEFAULT_RECEPTORS: tuple[str, str] = ("vegfr2_4asd", "vegfr2_3wzd")
PRIMARY_METRICS: tuple[str, ...] = ("auc", "pr_auc", "ef1", "ef5", "bedroc20")
DECISION_METRICS: tuple[str, ...] = ("auc", "ef1", "bedroc20")
BOOTSTRAP_ROUNDS = 10_000
BOOTSTRAP_SEED = 20_261_210
CI_LEVEL = 0.95
RBO_P = 0.9
STABILITY_K = (10, 20, 50, 100)


# ===========================================================================
# ตัวชี้วัด (ใช้ของ src/dude.py เพื่อให้ตรงกับการรายงานโครงสร้างเดี่ยวเป๊ะ)
# ===========================================================================

def metric_block(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """คืนตัวชี้วัดหลักห้าค่า + เส้นฐาน PR บนชุดเดียว (คะแนน: ยิ่งติดลบยิ่งดี)"""
    labs = [int(x) for x in labels]
    n = len(labs)
    return {
        "auc": roc_auc(scores, labs),
        "pr_auc": pr_auc(scores, labs),
        "pr_baseline": (sum(labs) / n) if n else float("nan"),
        "ef1": enrichment_factor(scores, labs, 0.01),
        "ef5": enrichment_factor(scores, labs, 0.05),
        "ef20": enrichment_factor(scores, labs, 0.20),
        "bedroc20": bedroc(scores, labs, 20.0),
    }


_METRIC_FN: dict[str, Callable[[Sequence[float], Sequence[int]], float]] = {
    "auc": lambda s, l: roc_auc(s, l),
    "ef1": lambda s, l: enrichment_factor(s, l, 0.01),
    "ef5": lambda s, l: enrichment_factor(s, l, 0.05),
    "bedroc20": lambda s, l: bedroc(s, l, 20.0),
}


# ===========================================================================
# วิธีรวมคะแนน
# ===========================================================================

def min_ensemble(score_lists: Sequence[Sequence[float]]) -> list[float]:
    """
    best-of-ensemble: คะแนนที่ดีที่สุดข้ามโครงสร้าง

    คะแนน Vina ยิ่งติดลบยิ่งดี ดังนั้น "ดีที่สุด" = ค่าต่ำสุด (MIN)
    ตีความทางกายภาพว่าลิแกนด์เลือกจับโครงสร้างที่มันจับได้ดีที่สุด
    """
    if not score_lists:
        raise SetupError("ต้องมีคะแนนอย่างน้อยหนึ่งโครงสร้าง")
    n = len(score_lists[0])
    for s in score_lists:
        if len(s) != n:
            raise SetupError("ทุกโครงสร้างต้องมีจำนวนโมเลกุลเท่ากัน (ชุดเดียวกัน)")
    return [min(float(s[i]) for s in score_lists) for i in range(n)]


def _average_ranks(scores: Sequence[float]) -> list[float]:
    """
    อันดับเฉลี่ย (1 = ดีที่สุด) ของคะแนนที่ยิ่งต่ำยิ่งดี จัดการค่าเสมอด้วย midrank

    ใช้ midrank ด้วยเหตุผลเดียวกับใน roc_auc: คะแนน Vina ปัดทศนิยมน้อยตำแหน่ง
    ค่าเสมอจึงเกิดบ่อย ถ้าไม่เฉลี่ย อันดับจะขึ้นกับลำดับที่ข้อมูลเข้ามา
    """
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]))
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and float(scores[order[j + 1]]) == float(scores[order[i]]):
            j += 1
        mid = (i + j) / 2.0 + 1.0           # อันดับเริ่มที่ 1
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    return ranks


def ecr_scores(score_lists: Sequence[Sequence[float]], sigma: float) -> list[float]:
    """
    Exponential Consensus Ranking — รวมด้วย "อันดับ" ไม่ใช่ "คะแนน"

        P(i) = Σ_k  (1/σ) · exp( −rank_k(i) / σ )

    เมื่อ rank_k(i) คืออันดับของโมเลกุล i ในโครงสร้าง k (1 = ดีที่สุด)
    ค่า P ยิ่งสูงยิ่งดี (ตรงข้ามกับคะแนน Vina) จึงต้องกลับเครื่องหมายก่อน
    ส่งให้ตัวชี้วัด — ดู ecr_pseudo_score

    σ คุมว่าให้น้ำหนักอันดับต้น ๆ แคบแค่ไหน ค่าเริ่มต้นผูกกับ 1% บนสุดของ
    รายการ (ecr_default_sigma) ให้สอดคล้องกับ EF1% σ เป็นพารามิเตอร์ของ
    "วิธีเทียบ" ไม่ใช่วิธีหลัก จึงเปิดให้ปรับผ่าน --ecr-sigma และบันทึกค่าที่
    ใช้ลงไฟล์ผลเสมอ
    """
    if sigma <= 0:
        raise SetupError("σ ของ ECR ต้องมากกว่า 0")
    if not score_lists:
        raise SetupError("ต้องมีคะแนนอย่างน้อยหนึ่งโครงสร้าง")
    n = len(score_lists[0])
    for s in score_lists:
        if len(s) != n:
            raise SetupError("ทุกโครงสร้างต้องมีจำนวนโมเลกุลเท่ากัน (ชุดเดียวกัน)")
    p = [0.0] * n
    for s in score_lists:
        ranks = _average_ranks(s)
        for i in range(n):
            p[i] += math.exp(-ranks[i] / sigma) / sigma
    return p


def ecr_default_sigma(n: int) -> float:
    """σ เริ่มต้น = 1% ของขนาดชุด (อย่างน้อย 1) ให้ตรงกับจุดเน้นของ EF1%"""
    return max(1.0, 0.01 * float(n))


def ecr_pseudo_score(score_lists: Sequence[Sequence[float]], sigma: float) -> list[float]:
    """คะแนนเทียมของ ECR ที่ "ยิ่งต่ำยิ่งดี" เพื่อป้อนเข้าตัวชี้วัดชุดเดียวกับ Vina"""
    return [-v for v in ecr_scores(score_lists, sigma)]


# ===========================================================================
# bootstrap จับคู่ตามโมเลกุล
# ===========================================================================

def paired_bootstrap_ci(
    scores_ensemble: Sequence[float],
    scores_single: Sequence[float],
    labels: Sequence[int],
    metric: str,
    *,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
    ci: float = CI_LEVEL,
) -> dict[str, Any]:
    """
    ช่วงความเชื่อมั่นของผลต่าง metric(ensemble) − metric(single)

    สุ่มใหม่แบบจับคู่ตามโมเลกุล (resample ดัชนีชุดเดียว ใช้กับทั้ง ensemble และ
    single พร้อมกัน) จึงหักความผันผวนที่มาจากองค์ประกอบของชุดสารออกไป เหลือ
    เฉพาะผลต่างของวิธี

    🔴 ตั้ง rng ใหม่ด้วย seed เดิมในทุกตัวชี้วัด เพื่อให้ทั้งสามค่าใช้ชุด
       resample ชุดเดียวกัน (เทียบได้ตรง ๆ) และทำซ้ำได้เป๊ะ
    """
    fn = _METRIC_FN[metric]
    ens = np.asarray(scores_ensemble, dtype=float)
    sgl = np.asarray(scores_single, dtype=float)
    lab = np.asarray([int(x) for x in labels], dtype=int)
    n = len(lab)
    if not (len(ens) == len(sgl) == n):
        raise SetupError("ensemble / single / labels ต้องยาวเท่ากัน")
    if n == 0:
        raise SetupError("ไม่มีข้อมูลสำหรับ bootstrap")

    point = float(fn(ens.tolist(), lab.tolist())) - float(fn(sgl.tolist(), lab.tolist()))

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(rounds):
        idx = rng.integers(0, n, n)
        de = fn(ens[idx].tolist(), lab[idx].tolist())
        ds = fn(sgl[idx].tolist(), lab[idx].tolist())
        if de != de or ds != ds:            # ข้ามรอบที่ได้ nan (เช่นไม่มี active)
            continue
        diffs.append(float(de) - float(ds))

    if not diffs:
        return {"point": point, "lo": float("nan"), "hi": float("nan"),
                "excludes_zero": False, "n_boot": 0}
    lo_q = (1.0 - ci) / 2.0 * 100.0
    hi_q = (1.0 + ci) / 2.0 * 100.0
    lo = float(np.percentile(diffs, lo_q))
    hi = float(np.percentile(diffs, hi_q))
    return {"point": point, "lo": lo, "hi": hi,
            "excludes_zero": (lo > 0.0 or hi < 0.0), "n_boot": len(diffs)}


# ===========================================================================
# รายงานผล DUD-E (สมมติฐานที่ประกาศไว้)
# ===========================================================================

def _better_single_scores(
    metric: str, single_a: dict, single_b: dict,
    scores_a: Sequence[float], scores_b: Sequence[float],
    name_a: str, name_b: str,
) -> tuple[str, Sequence[float]]:
    """คืน (ชื่อ, คะแนน) ของโครงสร้างเดี่ยวที่ "ดีกว่า" ในตัวชี้วัดนี้"""
    if single_a[metric] >= single_b[metric]:
        return name_a, scores_a
    return name_b, scores_b


def ensemble_report(
    scores_by_receptor: Mapping[str, Mapping[Any, float]],
    labels_by_id: Mapping[Any, int],
    *,
    receptors: Sequence[str] = DEFAULT_RECEPTORS,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
    ecr_sigma: float | None = None,
) -> dict[str, Any]:
    """
    คำนวณตัวชี้วัดของโครงสร้างเดี่ยวทั้งสอง + MIN-ensemble + ECR พร้อมผลต่าง
    และช่วงความเชื่อมั่น และตัดสินตามเกณฑ์ที่ประกาศไว้

    scores_by_receptor : {receptor: {ligand_id: affinity}}
    labels_by_id       : {ligand_id: 0/1}
    """
    name_a, name_b = receptors[0], receptors[1]
    if name_a not in scores_by_receptor or name_b not in scores_by_receptor:
        raise SetupError(
            "ต้องมีคะแนนของทั้ง {} และ {} จึงจะทำ ensemble ได้".format(name_a, name_b))

    sa = scores_by_receptor[name_a]
    sb = scores_by_receptor[name_b]
    # 🔴 เฉพาะโมเลกุลที่มีครบทั้งสองโครงสร้าง และมีป้ายกำกับ
    common = sorted(set(sa) & set(sb) & set(labels_by_id), key=lambda x: str(x))
    if not common:
        raise SetupError(
            "ไม่มีโมเลกุลที่มีคะแนนครบทั้งสองโครงสร้าง — ตรวจว่า dock "
            "{} ครบหรือยัง".format(name_b))

    scores_a = [float(sa[i]) for i in common]
    scores_b = [float(sb[i]) for i in common]
    labels = [int(labels_by_id[i]) for i in common]
    n = len(common)

    sigma = float(ecr_sigma) if ecr_sigma is not None else ecr_default_sigma(n)

    single_a = metric_block(scores_a, labels)
    single_b = metric_block(scores_b, labels)

    min_scores = min_ensemble([scores_a, scores_b])
    ecr_scores_min = ecr_pseudo_score([scores_a, scores_b], sigma)

    methods = {
        "min": min_scores,
        "ecr": ecr_scores_min,
    }
    ensemble_out: dict[str, Any] = {}
    for method_name, ens_scores in methods.items():
        metrics = metric_block(ens_scores, labels)
        diffs: dict[str, Any] = {}
        higher_than_both = True
        ci_clears = True
        for m in DECISION_METRICS:
            if not (metrics[m] > single_a[m] and metrics[m] > single_b[m]):
                higher_than_both = False
            better_name, better_scores = _better_single_scores(
                m, single_a, single_b, scores_a, scores_b, name_a, name_b)
            boot = paired_bootstrap_ci(
                ens_scores, better_scores, labels, m,
                rounds=rounds, seed=seed, ci=CI_LEVEL)
            boot["better_single"] = better_name
            # ไม่คร่อมศูนย์ + อยู่ฝั่งบวก (เพราะเกณฑ์ข้อ 1 ต้องการให้ ensemble สูงกว่า)
            if not (boot["excludes_zero"] and boot["lo"] > 0.0):
                ci_clears = False
            diffs[m] = boot
        ensemble_out[method_name] = {
            "metrics": metrics,
            "diff_vs_better": diffs,
            "helps": bool(higher_than_both and ci_clears),
        }

    return {
        "receptors": [name_a, name_b],
        "n_common": n,
        "n_actives": sum(labels),
        "n_decoys": n - sum(labels),
        "pr_baseline": single_a["pr_baseline"],
        "ecr_sigma": sigma,
        "bootstrap": {"rounds": rounds, "seed": seed, "ci": CI_LEVEL},
        "singles": {name_a: single_a, name_b: single_b},
        "ensemble": ensemble_out,
        "verdict": {
            "primary": "min",
            "min_helps": ensemble_out["min"]["helps"],
            "ecr_helps": ensemble_out["ecr"]["helps"],
            "agree": ensemble_out["min"]["helps"] == ensemble_out["ecr"]["helps"],
        },
    }


# ===========================================================================
# ความคงเส้นคงวาของอันดับ (ขั้นที่ 5)
# ===========================================================================

def ranking_stability(
    order_a: Sequence[Any], order_b: Sequence[Any],
    *, k_values: Sequence[int] = STABILITY_K, p: float = RBO_P,
) -> dict[str, Any]:
    """
    Kuncheva index ที่หลาย K + RBO ระหว่างอันดับเดิมกับอันดับ ensemble

    order_a / order_b : รายชื่อ molecule_id เรียงจากอันดับ 1 ลงไป
    """
    from .evaluate import kuncheva_index, rank_biased_overlap

    a = [x for x in order_a]
    b = [x for x in order_b]
    pool = set(a) & set(b)
    n = len(pool)
    out_k: dict[str, Any] = {}
    for k in k_values:
        if k >= n or k <= 0:
            out_k[str(k)] = None
            continue
        top_a = set(a[:k])
        top_b = set(b[:k])
        overlap = len(top_a & top_b)
        out_k[str(k)] = {
            "overlap": overlap,
            "kuncheva": kuncheva_index(overlap, k, n),
            "chance": k / n,
        }
    return {
        "pool": n,
        "rbo": rank_biased_overlap(a, b, p=p),
        "rbo_p": p,
        "kuncheva": out_k,
    }


# ===========================================================================
# การดึงคะแนนจากฐานข้อมูล
# ===========================================================================

def scores_by_ligand(
    db, receptor: str, smiles_by_id: Mapping[str, str], config: Mapping[str, Any],
) -> dict[str, float]:
    """
    {ligand_id -> affinity} ของชุด DUD-E สำหรับ receptor นี้

    จับคู่ด้วย InChIKey หลังปรับมาตรฐาน เหมือน dude.collect_scores แต่คงคู่
    ligand_id ไว้เพื่อจับคู่ข้ามโครงสร้าง (collect_scores คืนลิสต์แบน
    จับคู่ข้ามโครงสร้างไม่ได้)
    """
    from .rank_results import load_affinities
    from .standardize import StandardizationError, standardize_smiles

    scored = load_affinities(db, receptor)
    by_key = {v["inchikey"]: v["affinity"] for v in scored.values()}

    out: dict[str, float] = {}
    for ligand_id, smiles in smiles_by_id.items():
        try:
            key = standardize_smiles(smiles, config).inchikey
        except (StandardizationError, ValueError):
            continue
        if key in by_key:
            out[ligand_id] = by_key[key]
    return out


def ensemble_vegfr2_affinities(
    db, receptors: Sequence[str],
) -> dict[int, dict[str, Any]]:
    """
    คืน molecule_id -> {affinity=MIN ข้ามโครงสร้าง, smiles, inchikey, source}
    เฉพาะโมเลกุลที่มีคะแนนครบทุกโครงสร้างใน receptors

    ใช้เป็นแหล่งคะแนน VEGFR2 ให้ build_ranking เพื่อจัดอันดับด้วย ensemble
    โดยสเกลเปอร์เซ็นไทล์เปลี่ยนพร้อมกันทุกกลุ่ม (อ้างอิง/อนุพันธ์/ชุดตรวจ)
    เพราะทุกกลุ่มถูกแทนด้วยคะแนน ensemble เหมือนกัน (ข้อจำกัดข้อ 2 ของแผน)
    """
    from .rank_results import load_affinities

    per = [load_affinities(db, r) for r in receptors]
    common = set(per[0])
    for m in per[1:]:
        common &= set(m)
    out: dict[int, dict[str, Any]] = {}
    for mid in common:
        base = per[0][mid]
        out[mid] = {
            "affinity": min(float(m[mid]["affinity"]) for m in per),
            "smiles": base["smiles"],
            "inchikey": base["inchikey"],
            "source": base["source"],
        }
    return out


# ===========================================================================
# CLI
# ===========================================================================

def _read_dude_csv(path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """อ่าน dude_<receptor>.csv -> (labels_by_id, smiles_by_id)"""
    if not path.exists():
        raise SetupError(
            "ไม่พบ {}\n  เตรียมชุดก่อนด้วย: python -m src.cli dude --prepare "
            "--receptors <ชื่อ>".format(path))
    labels: dict[str, int] = {}
    smiles: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            labels[r["ligand_id"]] = int(r["label"])
            smiles[r["ligand_id"]] = r["smiles"]
    return labels, smiles


def do_dude(args, config) -> int:
    from .db import Database

    receptors = list(args.receptors) if args.receptors else list(DEFAULT_RECEPTORS)
    if len(receptors) != 2:
        raise SetupError("ensemble --dude ต้องระบุสองโครงสร้างพอดี (--receptors A B)")

    out_dir = Path(args.out_dir)
    db = Database(config["paths"]["database"], config=config)
    try:
        # labels อ้างจากไฟล์ของโครงสร้างแรก (ชุดสุ่มใช้ seed เดียวกันจึงเหมือนกัน)
        labels_by_id, _ = _read_dude_csv(out_dir / "dude_{}.csv".format(receptors[0]))
        scores_by_receptor: dict[str, dict[str, float]] = {}
        for name in receptors:
            _lab, smiles_by_id = _read_dude_csv(out_dir / "dude_{}.csv".format(name))
            got = scores_by_ligand(db, name, smiles_by_id, config)
            if not got:
                raise SetupError(
                    "{} ยังไม่มีคะแนน docking ของชุด DUD-E\n"
                    "  รันก่อน: python -m src.cli dude --prepare --receptors {}\n"
                    "           python -m src.cli dock --selected-by dude"
                    .format(name, name))
            scores_by_receptor[name] = got
    finally:
        db.close()

    report = ensemble_report(
        scores_by_receptor, labels_by_id,
        receptors=receptors, rounds=args.n_boot, seed=args.seed,
        ecr_sigma=args.ecr_sigma)

    print(format_dude_report(report))

    out = out_dir / "ensemble_dude.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


def do_rank(args, config) -> int:
    from .db import Database
    from .rank_results import build_ranking, write_ranking

    receptors = list(args.receptors) if args.receptors else list(DEFAULT_RECEPTORS)
    out_dir = Path(args.out_dir)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()
    try:
        ens_aff = ensemble_vegfr2_affinities(db, receptors)
        if not ens_aff:
            raise SetupError(
                "ไม่มีโมเลกุลที่มีคะแนนครบทุกโครงสร้าง {} — จัดอันดับ ensemble ไม่ได้"
                .format(", ".join(receptors)))
        rows_orig, _ = build_ranking(db, config)
        rows_ens, _ = build_ranking(db, config, vegfr2_affinities=ens_aff)
    finally:
        db.close()

    order_orig = [r["molecule_id"] for r in rows_orig]
    order_ens = [r["molecule_id"] for r in rows_ens]
    stability = ranking_stability(order_orig, order_ens)

    ranking_path = write_ranking(rows_ens, out_dir / "ensemble_ranking.csv")
    stab = {
        "receptors": receptors,
        "n_original": len(order_orig),
        "n_ensemble": len(order_ens),
        **stability,
    }
    stab_path = out_dir / "ensemble_stability.json"
    stab_path.write_text(json.dumps(stab, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    print(format_rank_report(stab))
    print("\nเขียนแล้ว -> {}\n           -> {}".format(ranking_path, stab_path))
    return 0


def format_dude_report(rep: Mapping[str, Any]) -> str:
    a, b = rep["receptors"]
    lines = ["=" * 74,
             "ensemble docking ฝั่ง VEGFR2 — {} + {}".format(a, b),
             "=" * 74,
             "สารที่มีครบทั้งสองโครงสร้าง : {:,}  (active {:,} / decoy {:,})"
             .format(rep["n_common"], rep["n_actives"], rep["n_decoys"]),
             "bootstrap {:,} รอบ seed {} · ECR σ = {:.2f}"
             .format(rep["bootstrap"]["rounds"], rep["bootstrap"]["seed"],
                     rep["ecr_sigma"]),
             ""]
    hdr = "{:<16}{:>9}{:>9}{:>9}{:>9}{:>10}".format(
        "", "ROC-AUC", "PR-AUC", "EF1%", "EF5%", "BEDROC20")
    lines.append(hdr)
    for name in (a, b):
        m = rep["singles"][name]
        lines.append("{:<16}{:>9.3f}{:>9.3f}{:>9.2f}{:>9.2f}{:>10.3f}".format(
            name, m["auc"], m["pr_auc"], m["ef1"], m["ef5"], m["bedroc20"]))
    for method in ("min", "ecr"):
        m = rep["ensemble"][method]["metrics"]
        tag = "ensemble " + ("MIN" if method == "min" else "ECR")
        lines.append("{:<16}{:>9.3f}{:>9.3f}{:>9.2f}{:>9.2f}{:>10.3f}".format(
            tag, m["auc"], m["pr_auc"], m["ef1"], m["ef5"], m["bedroc20"]))
    lines += ["", "ผลต่างกับโครงสร้างเดี่ยวที่ดีกว่า (95% CI, bootstrap จับคู่):"]
    for method in ("min", "ecr"):
        lines.append("  วิธี {}:".format("MIN (หลัก)" if method == "min" else "ECR (เทียบ)"))
        for mm in DECISION_METRICS:
            d = rep["ensemble"][method]["diff_vs_better"][mm]
            flag = "✅ ไม่คร่อมศูนย์" if (d["excludes_zero"] and d["lo"] > 0) else "— คร่อมศูนย์/ติดลบ"
            lines.append("    {:<9} Δ={:+.3f}  [{:+.3f}, {:+.3f}] vs {}  {}".format(
                mm, d["point"], d["lo"], d["hi"], d["better_single"], flag))
        verdict = "ensemble ช่วย" if rep["ensemble"][method]["helps"] else "ensemble ไม่ช่วย"
        lines.append("    => {}".format(verdict))
    lines.append("=" * 74)
    return "\n".join(lines)


def format_rank_report(stab: Mapping[str, Any]) -> str:
    lines = ["=" * 74,
             "ความคงเส้นคงวาของอันดับ: เดิม (โครงสร้างเดี่ยว) เทียบ ensemble (MIN)",
             "=" * 74,
             "ผู้สมัครที่เทียบได้ : {:,}".format(stab["pool"]),
             "RBO (p={})        : {:.3f}".format(stab["rbo_p"], stab["rbo"]),
             "",
             "Kuncheva index ที่ K ต่าง ๆ (หักค่าบังเอิญแล้ว: +1 เหมือนกันหมด, 0 = สุ่ม):"]
    for k, v in stab["kuncheva"].items():
        if v is None:
            lines.append("  K={:<5} — (K ไม่น้อยกว่าขนาดกลุ่ม)".format(k))
        else:
            lines.append("  K={:<5} ซ้ำ {:>3}/{:<4} Kuncheva={:+.3f} (บังเอิญ {:.3f})"
                         .format(k, v["overlap"], k, v["kuncheva"], v["chance"]))
    lines.append("=" * 74)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli ensemble",
        description="รวมคะแนน docking ข้ามโครงสร้าง (ensemble) ฝั่ง VEGFR2")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--dude", action="store_true",
                    help="คำนวณตัวชี้วัด + ผลต่าง + ช่วงความเชื่อมั่นบนชุด DUD-E")
    ap.add_argument("--rank", action="store_true",
                    help="จัดอันดับอนุพันธ์ใหม่ด้วยคะแนน ensemble แล้ววัดความคงเส้นคงวา")
    ap.add_argument("--receptors", nargs="+",
                    help="สองโครงสร้างที่จะรวม (ค่าเริ่มต้น: {})"
                         .format(" ".join(DEFAULT_RECEPTORS)))
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_ROUNDS)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--ecr-sigma", type=float, default=None,
                    help="σ ของ ECR (ค่าเริ่มต้น = 1%% ของขนาดชุด)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.dude and not args.rank:
        ap.error("ระบุ --dude หรือ --rank")

    config = load_config(args.config)
    code = 0
    if args.dude:
        code = do_dude(args, config)
        if code != 0:
            return code
    if args.rank:
        code = do_rank(args, config)
    return code


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
