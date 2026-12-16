"""Replay a budget for the second VEGFR2 structure on saved docking scores."""

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.db import load_config
from src.rank import to_percentiles
from src.select import fingerprints_for, pick_diverse_indices


METHODS = ("random", "first_score", "predicted_score", "score_diversity", "near_cutoff",
           "crossing_probability")
K = 20
RECEPTORS = ("craf_model", "vegfr2_4asd", "vegfr2_3wzd")


def load_panel(path, config):
    from contextlib import closing

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("""
            SELECT r.name, m.inchikey, m.source, m.smiles, min(s.affinity)
            FROM scores s JOIN jobs j ON j.id=s.job_id
            JOIN structures t ON t.id=j.structure_id
            JOIN molecules m ON m.id=t.molecule_id
            JOIN receptors r ON r.id=j.receptor_id
            WHERE j.status='done' AND j.seed=? AND j.exhaustiveness=?
              AND s.vina_version='1.2.7' AND r.name IN (?, ?, ?)
            GROUP BY r.name, m.id
        """, (config["docking"]["seed"], config["docking"]["exhaustiveness"], *RECEPTORS)).fetchall()
    scores = {name: {} for name in RECEPTORS}
    references = {name: {} for name in RECEPTORS}
    smiles = {}
    for name, key, source, structure, score in rows:
        if source == "reference":
            references[name][key] = score
        elif source in {"legacy_import", "crem"}:
            scores[name][key] = score
            smiles[key] = structure
    keys = sorted(set.intersection(*(set(scores[name]) for name in RECEPTORS)))
    if len(keys) < K:
        raise ValueError("Fewer than 20 derivatives have all three scores")
    # Match the reference compounds across the two VEGFR2 structures so the
    # comparison varies the structure while holding the reference panel fixed.
    vegfr2_ref_keys = set(references[RECEPTORS[1]]) & set(references[RECEPTORS[2]])
    controls = [list(references[RECEPTORS[0]].values())]
    controls.extend([references[name][key] for key in sorted(vegfr2_ref_keys)]
                    for name in RECEPTORS[1:])
    percentiles = [to_percentiles([scores[name][key] for key in keys], ref)
                   for name, ref in zip(RECEPTORS, controls)]
    return keys, [smiles[key] for key in keys], np.array(percentiles), list(map(len, controls))


def top_indices(score, k=K):
    """Input rows are sorted by InChIKey, which breaks exact ties."""
    return np.argsort(-score, kind="stable")[:k]


def predict_second(first, observed):
    known = np.isfinite(observed)
    x, y = first[known], observed[known]
    x_centered, y_centered = x - x.mean(), y - y.mean()
    variance = np.dot(x_centered, x_centered)
    slope = np.dot(x_centered, y_centered) / variance if variance else 0.0
    predicted = np.clip(y.mean() + slope * (first - x.mean()), 0, 100)
    residuals = np.sort(y - predicted[known])
    return np.where(known, observed, predicted), residuals


def next_batch(method, craf, first, observed, fingerprints, batch, rng, multiplier):
    remaining = np.flatnonzero(~np.isfinite(observed))
    if method == "random":
        return rng.choice(remaining, size=batch, replace=False)
    if method == "first_score":
        return remaining[top_indices((craf - first)[remaining], batch)]
    second, residuals = predict_second(first, observed)
    score = craf - (first + second) / 2
    if method == "predicted_score":
        return remaining[top_indices(score[remaining], batch)]
    if method == "score_diversity":
        pool = remaining[top_indices(score[remaining], batch * multiplier)]
        positions = pick_diverse_indices([fingerprints[i] for i in pool], batch,
                                        seed=42, first_picks=[0])
        return pool[positions]
    cutoff = score[top_indices(score)[-1]]
    if method == "near_cutoff":
        return remaining[top_indices(-abs(score[remaining] - cutoff), batch)]
    if method != "crossing_probability":
        raise ValueError(f"Unknown query method: {method}")
    required_residual = 2 * (score[remaining] - cutoff)
    below_cutoff_probability = 1 - np.searchsorted(residuals, required_residual) / len(residuals)
    crossing = np.where(score[remaining] >= cutoff, below_cutoff_probability,
                        1 - below_cutoff_probability)
    # Among equal crossing estimates, prefer molecules with stronger predicted RSPI.
    return remaining[np.lexsort((remaining, -score[remaining], -crossing))[:batch]]


def replay(method, craf, first, second, fingerprints, starter, budgets, seed, multiplier):
    rng = np.random.default_rng(seed)
    truth = top_indices(craf - (first + second) / 2)
    observed = np.full(len(second), np.nan)
    observed[starter] = second[starter]
    cumulative = len(starter)
    curve = []
    for budget in budgets:
        batch = budget - cumulative
        if batch:
            chosen = next_batch(method, craf, first, observed, fingerprints, batch, rng, multiplier)
            if len(np.unique(chosen)) != batch or np.any(np.isfinite(observed[chosen])):
                raise ValueError("Query policy exceeded its budget or repeated a call")
            observed[chosen] = second[chosen]
        cumulative = budget
        estimates, _ = predict_second(first, observed)
        shortlist = top_indices(craf - (first + estimates) / 2)
        in_both = np.intersect1d(shortlist, truth)
        curve.append((len(in_both), int(np.isfinite(observed[in_both]).sum())))
    return curve


def summarize(curves, budgets):
    counts = np.array(curves)
    hits = counts[:, :, 0]
    crossings = [next((b for b, hit in zip(budgets, seed_hits) if hit >= 16), None)
                 for seed_hits in hits]
    limited = [c for c in crossings if c is not None]
    return dict(mean_recall=(hits.mean(axis=0) / K).tolist(),
                mean_confirmed_recall=(counts[:, :, 1].mean(axis=0) / K).tolist(),
                first_budget_to_16=crossings, seeds_reaching_16=len(limited),
                median_first_budget_among_successes=float(np.median(limited)) if limited else None,
                hits_by_seed=hits.tolist(),
                confirmed_hits_by_seed=counts[:, :, 1].tolist())


def paired_comparisons(methods, budgets):
    """Bootstrap paired differences over acquisition starts within this library."""
    n = len(methods["random"]["hits_by_seed"])
    draws = np.random.default_rng(2027).integers(0, n, size=(10000, n))
    out = {}
    for budget in (100, 200):
        j = budgets.index(budget)
        out[str(budget)] = {}
        for method in ("score_diversity", "near_cutoff", "crossing_probability"):
            candidate = np.array(methods[method]["hits_by_seed"])[:, j]
            comparisons = {}
            for baseline in ("first_score", "predicted_score"):
                base = np.array(methods[baseline]["hits_by_seed"])[:, j]
                delta = (candidate - base) * 100 / K
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                comparisons[baseline] = dict(mean_pp=float(delta.mean()), ci_pp=[lo, hi])
            out[str(budget)][method] = comparisons
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out", type=Path, default=Path("data/processed/top20_second_docking.json"))
    args = parser.parse_args()
    config = load_config(args.config)
    db = Path(config["paths"]["database"])
    keys, smiles, values, references = load_panel(db, config)
    craf, a, b = values
    fingerprints = fingerprints_for(smiles, config)
    budgets = list(range(60, 501, 20))
    seeds = list(range(100, 120))
    multiplier = int(config["active_learning"]["diverse_pool_multiplier"])
    starters = {seed: np.sort(np.random.default_rng(seed).choice(len(keys), budgets[0], replace=False))
                for seed in seeds}
    result = dict(n=len(keys), k=K, budgets=budgets, seeds=seeds,
                  database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
                  reference_counts=dict(zip(RECEPTORS, references)),
                  protocol=dict(seed=config["docking"]["seed"], vina_version="1.2.7",
                                exhaustiveness=config["docking"]["exhaustiveness"]),
                  diversity_pool_multiplier=multiplier, directions={})
    truth = top_indices(craf - (a + b) / 2)
    result["full_consensus_shortlist"] = [keys[i] for i in truth]
    for label, first, second in (("4ASD_then_3WZD", a, b), ("3WZD_then_4ASD", b, a)):
        direction = dict(first_structure_hits=len(np.intersect1d(top_indices(craf - first), truth)),
                         methods={})
        for method in METHODS:
            curves = [replay(method, craf, first, second, fingerprints, starters[seed], budgets,
                             seed + 10000, multiplier) for seed in seeds]
            direction["methods"][method] = summarize(curves, budgets)
        direction["paired_differences"] = paired_comparisons(direction["methods"], budgets)
        result["directions"][label] = direction
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Replayed {len(keys):,} derivatives in both directions. Results: {args.out}")


if __name__ == "__main__":
    main()
