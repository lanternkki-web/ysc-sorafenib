"""Bundle local research summaries into the offline presentation dashboard."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
SITE = ROOT / "site"
SUMMARIES = (
    "ml_four_way", "al_multiseed", "ml_benchmark", "top20_second_docking",
    "ranking_summary", "h1_disjoint_evaluation", "h1_interval_panel",
    "rspi_formula_comparison", "consistency", "benchmark", "admet_summary",
    "conformal_coverage", "seed_variance", "dude_results", "scaffold_baseline", "novelty",
)


def main():
    data = {}
    for name in SUMMARIES:
        path = DATA / (name + ".json")
        if path.exists():
            data[name] = json.loads(path.read_text(encoding="utf-8-sig"))
    with (DATA / "ranking.csv").open(encoding="utf-8-sig", newline="") as f:
        data["candidates"] = [
            [int(r["rank"]), r["inchikey"], float(r["percentile_craf"]),
             float(r["percentile_vegfr2"]), float(r["rspi"]),
             bool(int(r["passes"])), int(r["front_rank"])]
            for r in csv.DictReader(f)
        ]
    with (DATA / "mmp_transformations.csv").open(encoding="utf-8-sig", newline="") as f:
        data["matched_pairs"] = [{
            "from": r["from_r"], "to": r["to_r"], "pairs": int(r["n_pairs"]),
            "median_rspi": float(r["median_delta_rspi"]), "q_value": float(r["q_value"]),
        } for r in csv.DictReader(f) if r.get("q_value")]
    (SITE / "results-data.js").write_text(
        "window.projectData = " + json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                                              allow_nan=False) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
