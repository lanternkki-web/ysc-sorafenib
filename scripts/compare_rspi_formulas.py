"""Compare fixed RSPI formulas against the existing measured-activity panel."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.db import load_config
from src.evaluate import read_validation_csv, load_scored_validation
from src.rank_results import _receptor_for_target


def potency_weighted_rspi(craf, vegfr2):
    """An asymmetric desirability score on two 0–100 docking percentiles."""
    return (craf / 100) ** 2 * (100 - vegfr2)


def correlations(x, y):
    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx -= rx.mean(axis=-1, keepdims=True)
    ry -= ry.mean(axis=-1, keepdims=True)
    denominator = np.sqrt((rx**2).sum(axis=-1) * (ry**2).sum(axis=-1))
    return np.divide((rx * ry).sum(axis=-1), denominator,
                     out=np.full_like(denominator, np.nan), where=denominator > 0)


def main():
    config = load_config("config/config.yaml")
    path = Path(config["paths"]["database"]).resolve()
    validation = read_validation_csv("data/processed/validation_set.csv")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = load_scored_validation(
            SimpleNamespace(conn=conn), config, validation,
            _receptor_for_target(config, "CRAF"), _receptor_for_target(config, "VEGFR2"),
            held_out_keys={r["inchikey"] for r in validation},
        )
    strict = sorted((r for r in rows if r["strict"]), key=lambda r: r["inchikey"])
    if len(strict) < 3:
        raise ValueError("At least three strict validation compounds are required")
    c, v, measured = (np.array([row[field] for row in strict])
                      for field in ("percentile_craf", "percentile_vegfr2", "delta_pIC50"))
    methods = {
        "original_rspi": c - v,
        "craf_only": c,
        "equal_weight_product": c / 100 * (100 - v),
        "potency_weighted_rspi": potency_weighted_rspi(c, v),
    }
    n = len(strict)
    sample = np.random.default_rng(42).integers(n, size=(10000, n))
    actual_top = set(np.argsort(-measured, kind="stable")[:20])
    original_boot = correlations(methods["original_rspi"][sample], measured[sample])
    report = {"n": n, "bootstrap_draws": len(sample), "methods": {}}
    for name, score in methods.items():
        boot = correlations(score[sample], measured[sample])
        predicted_top = set(np.argsort(-score, kind="stable")[:20])
        report["methods"][name] = {
            "spearman": float(correlations(score, measured)),
            "spearman_ci95": np.nanpercentile(boot, [2.5, 97.5]).tolist(),
            "paired_delta_vs_original": float(correlations(score, measured)
                                              - correlations(methods["original_rspi"], measured)),
            "paired_delta_ci95": np.nanpercentile(boot - original_boot, [2.5, 97.5]).tolist(),
            "hits_in_top20_by_measured_selectivity": len(predicted_top & actual_top),
        }
    payload = json.dumps(report, indent=2, allow_nan=False)
    Path("data/processed/rspi_formula_comparison.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
