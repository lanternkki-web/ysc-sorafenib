"""Matched-budget C-RAF replay with and without a model and diversity."""
import argparse
import json
import random
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cascade import (SimulationResult, _reseed_surrogate, aggregate_seeds,
                         paired_diff_vs_random, seed_structure_ids)
from src.db import load_config
from src.select import fingerprints_for, pick_diverse_indices
from src.surrogate import build_surrogate, featurize


STRATEGIES = ("random", "diversity_only", "ml_only", "ml_diversity")


def replay(strategy, scores, starter, config, features, fingerprints, seed, k):
    model_guided = strategy in {"ml_only", "ml_diversity"}
    diverse = strategy in {"diversity_only", "ml_diversity"}
    budget = config["active_learning"]
    revealed = list(starter)
    top = set(np.argsort(scores, kind="stable")[:k])
    result = SimulationResult(strategy=strategy, k=k)
    rng = np.random.default_rng(seed)
    for round_no in range(budget["n_rounds"] + 1):
        result.budgets.append(len(revealed))
        result.recall.append(len(top.intersection(revealed)) / k)
        if round_no == budget["n_rounds"]:
            break
        remaining = np.flatnonzero(~np.isin(np.arange(len(scores)), revealed))
        size = min(budget["batch_size"], len(remaining))
        if model_guided:
            model = build_surrogate(_reseed_surrogate(config, seed))
            model.fit(features[revealed], scores[revealed])
            expected, _ = model.predict_with_uncertainty(features[remaining])
            remaining = remaining[np.argsort(expected, kind="stable")]
        if diverse:
            if model_guided:
                remaining = remaining[:size * budget["diverse_pool_multiplier"]]
            positions = revealed + remaining.tolist()
            order = pick_diverse_indices(
                [fingerprints[i] for i in positions], len(revealed) + size,
                seed=seed, first_picks=list(range(len(revealed))))
            chosen = [positions[i] for i in order[len(revealed):]]
        elif model_guided:
            chosen = remaining[:size].tolist()
        else:
            chosen = rng.choice(remaining, size=size, replace=False).tolist()
        if len(set(chosen)) != size or set(chosen).intersection(revealed):
            raise ValueError("The acquisition rule repeated a score or exceeded its budget")
        revealed.extend(chosen)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/processed/ml_four_way.json"))
    args = ap.parse_args()
    config = load_config(args.config)
    path = Path(config["paths"]["database"]).resolve()
    docking = config["docking"]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT t.id, t.smiles, min(s.affinity) AS affinity
            FROM scores s JOIN jobs j ON j.id=s.job_id
            JOIN receptors r ON r.id=j.receptor_id
            JOIN structures t ON t.id=j.structure_id
            WHERE r.name='craf_model' AND j.status='done'
              AND j.seed=? AND j.exhaustiveness=? AND s.vina_version='1.2.7'
            GROUP BY t.id ORDER BY t.id
        """, (docking["seed"], docking["exhaustiveness"])).fetchall()
        ids = {row["id"]: i for i, row in enumerate(rows)}
        starter = [ids[i] for i in seed_structure_ids(
            SimpleNamespace(conn=conn), "data/processed/selection.json", ids)]
    if not starter or args.seeds < 2:
        raise ValueError("A scored starter set and two or more seeds are required")
    smiles = [row["smiles"] for row in rows]
    scores = np.array([row["affinity"] for row in rows])
    fingerprints = fingerprints_for(smiles, config)
    features = featurize(smiles, config)
    k = config["analysis"]["primary_k"]
    rng = random.Random(config["active_learning"]["random_seed"])
    seeds = [rng.randrange(1, 2_000_000_000) for _ in range(args.seeds)]
    rounds = 10000
    by_strategy = {name: [] for name in STRATEGIES}
    seconds = {name: [] for name in STRATEGIES}
    for seed in seeds:
        for name in STRATEGIES:
            start = time.perf_counter()
            result = replay(name, scores, starter, config, features, fingerprints, seed, k)
            seconds[name].append(time.perf_counter() - start)
            by_strategy[name].append(result)
            print(name, seed, result.recall, round(seconds[name][-1], 2), flush=True)
    aggregates = {name: aggregate_seeds(runs, bootstrap_rounds=rounds, seed=42).as_dict()
                  for name, runs in by_strategy.items()}
    comparisons = {}
    for treatment, baseline in (("ml_diversity", "diversity_only"),
                                ("ml_diversity", "ml_only"), ("ml_only", "random"),
                                ("diversity_only", "random")):
        differences = paired_diff_vs_random(
            {name: by_strategy[name] for name in (treatment, baseline)},
            bootstrap_rounds=rounds, seed=42, baseline=baseline)
        comparisons[f"{treatment}_minus_{baseline}"] = [asdict(iv) for iv in differences[treatment]]
    report = dict(k=k, n_scored=len(scores), n_seed=len(starter), seeds=seeds,
                  model=config["surrogate"]["algo"], member_count=config["surrogate"]["n_ensemble"],
                  docking_protocol=dict(seed=docking["seed"], exhaustiveness=docking["exhaustiveness"],
                                        vina_version="1.2.7"),
                  aggregates=aggregates, paired_differences=comparisons, replay_seconds=seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
