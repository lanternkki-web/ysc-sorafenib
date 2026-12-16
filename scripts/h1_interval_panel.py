"""Build a retrospective same-publication RAF1/KDR IC50 panel from ChEMBL exports.

Run from the pipeline root with python scripts/h1_interval_panel.py.
The input folder defaults to ../data/chembl. Outputs are separate from H1.
"""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.etl_chembl import ChemblClient
from src.db import load_config
from src.rank import to_percentile
from src.rank_results import load_affinities, _receptor_for_target
from src.standardize import standardize_smiles


def ic50_bounds(value, relation):
    p = 9 - math.log10(value)
    if relation == "=":
        return p, p
    if relation in ("<", "<="):
        return p, math.inf
    if relation in (">", ">="):
        return -math.inf, p
    raise ValueError(relation)


def read_records(folder, gene, target):
    groups = defaultdict(list)
    with (folder / f"_raw_{gene}.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (r["target_chembl_id"] != target or r["assay_type"] != "B"
                    or r["standard_type"] != "IC50" or r["standard_units"] != "nM"
                    or r["data_validity_comment"] or r["potential_duplicate"] == "1"
                    or r["standard_relation"] not in {"=", "<", ">", "<=", ">="}):
                continue
            try:
                value = float(r["standard_value"])
            except ValueError:
                continue
            key = (r["molecule_chembl_id"], r["document_chembl_id"])
            if all(key) and math.isfinite(value) and value > 0:
                groups[key].append((r["assay_chembl_id"], *ic50_bounds(value, r["standard_relation"]),
                                    r["canonical_smiles"]))
    return groups


def combine(records, approved):
    selected = [r for r in records if r[0] in approved]
    if selected:
        return (min(r[1] for r in selected), max(r[2] for r in selected),
                "|".join(sorted({r[0] for r in selected})), {r[3] for r in selected})


def audit_predictions(rows, excluded, config):
    database = Path(config["paths"]["database"]).resolve()
    conn = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        scores = []
        ref_counts = []
        for target in ("CRAF", "VEGFR2"):
            data = load_affinities(SimpleNamespace(conn=conn), _receptor_for_target(config, target))
            refs = [r["affinity"] for r in data.values()
                    if r["source"] == "reference" and r["inchikey"] not in excluded]
            ref_counts.append(len(refs))
            scores.append({r["inchikey"]: to_percentile(r["affinity"], refs)
                           for r in data.values() if r["inchikey"] in excluded})
    finally:
        conn.close()
    bounds = {}
    for row in rows:
        key = row["inchikey"]
        lo, hi = bounds.get(key, (math.inf, -math.inf))
        bounds[key] = min(lo, row["delta_lo"]), max(hi, row["delta_hi"])
        row["rspi_disjoint"] = ""
        if key in scores[0] and key in scores[1]:
            row["rspi_disjoint"] = scores[0][key] - scores[1][key]
    both = bounds.keys() & scores[0].keys() & scores[1].keys()
    comparable = correct = ties = craf_correct = craf_ties = 0
    for a, b in combinations(sorted(both), 2):
        if bounds[b][1] < bounds[a][0]:
            a, b = b, a
        if bounds[a][1] >= bounds[b][0]:
            continue
        comparable += 1
        difference = (scores[0][b] - scores[1][b]) - (scores[0][a] - scores[1][a])
        ties += abs(difference) < 1e-10
        correct += difference >= 1e-10
        craf_ties += scores[0][b] == scores[0][a]
        craf_correct += scores[0][b] > scores[0][a]
    return dict(reference_counts=ref_counts, scored_structures=len(both),
                comparable_scored_pairs=comparable, correctly_ordered_rspi=correct,
                tied_rspi=ties, correctly_ordered_craf=craf_correct, tied_craf=craf_ties)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("../data/chembl"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/h1_interval_panel.csv"))
    args = ap.parse_args()
    c = read_records(args.raw, "RAF1", "CHEMBL1906")
    v = read_records(args.raw, "KDR", "CHEMBL279")
    shared = sorted(c.keys() & v.keys())
    ids = sorted({r[0] for key in shared for r in c[key] + v[key]})
    signature = hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]
    client = ChemblClient("https://www.ebi.ac.uk/chembl/api/data", Path("data/raw/chembl_cache"),
                          max_retries=2, verbose=False)
    metadata = client.fetch_assays(ids, f"h1_{signature}")
    if set(ids) - metadata.keys():
        raise ValueError("Assay metadata incomplete. Recheck the API response.")
    approved = {a for a, m in metadata.items() if m.get("confidence_score") == 9
                and "variant_sequence" in m and m["variant_sequence"] in (None, {}, "")}
    rows = []
    config = load_config("config/config.yaml")
    @lru_cache(maxsize=None)
    def molecule_key(smiles):
        return standardize_smiles(smiles, config).inchikey
    for (mol, doc) in shared:
        left = combine(c[mol, doc], approved)
        right = combine(v[mol, doc], approved)
        if left and right:
            smiles = sorted(left[3] | right[3])
            keys = {molecule_key(s) for s in smiles}
            if len(keys) != 1:
                raise ValueError(f"Conflicting compound structures for {mol} in {doc}")
            rows.append(dict(molecule_chembl_id=mol, document_chembl_id=doc, inchikey=keys.pop(),
                             input_smiles=smiles[0], RAF1_assays=left[2], KDR_assays=right[2],
                             RAF1_lo=left[0], RAF1_hi=left[1], KDR_lo=right[0], KDR_hi=right[1],
                             delta_lo=left[0]-right[1], delta_hi=left[1]-right[0]))
    if not rows:
        raise ValueError("No qualifying paired assays")
    with open("data/processed/validation_set.csv", encoding="utf-8-sig") as f:
        original = {r["inchikey"] for r in csv.DictReader(f)}
    panel = {r["inchikey"] for r in rows}
    audit = audit_predictions(rows, original | panel, config)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Envelope across publications prevents repeated compounds inflating pair counts.
    bounds = {}
    for row in rows:
        mol, lo, hi = row["inchikey"], row["delta_lo"], row["delta_hi"]
        old = bounds.get(mol, (math.inf, -math.inf))
        bounds[mol] = min(old[0], lo), max(old[1], hi)
    pairs = list(combinations(bounds.values(), 2))
    ordered = sum(a[1] < b[0] or b[1] < a[0] for a, b in pairs)
    new = bounds.keys() - original
    followup = args.out.with_name(args.out.stem + "_followup.csv")
    representative = {r["inchikey"]: r for r in rows}
    with followup.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("inchikey", "molecule_chembl_id", "input_smiles", "delta_lo", "delta_hi"))
        for key in sorted(new):
            if any(map(math.isfinite, bounds[key])):
                r = representative[key]
                writer.writerow((key, r["molecule_chembl_id"], r["input_smiles"], *bounds[key]))
    summary = dict(**audit, compound_documents=len(rows), unique_structures=len(bounds),
                   original_overlap=len(original & bounds.keys()), new_structures=len(new),
                   new_with_finite_bound=sum(any(map(math.isfinite, bounds[k])) for k in new),
                   informative_direction=sum(lo > 0 or hi < 0 for lo, hi in bounds.values()),
                   comparable_pairs=ordered, total_pairs=len(pairs),
                   raw_sha256={g: hashlib.sha256((args.raw / f"_raw_{g}.csv").read_bytes()).hexdigest()
                               for g in ("RAF1", "KDR")})
    payload = json.dumps(summary, indent=2, allow_nan=False)
    args.out.with_suffix(".json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
