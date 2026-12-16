"""Plot the additional structures with an informative selectivity bound."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    report = Path("data/processed/h1_interval_panel_followup.csv")
    with report.open(encoding="utf-8", newline="") as f:
        rows = [(r["molecule_chembl_id"], float(r["delta_lo"]), float(r["delta_hi"]))
                for r in csv.DictReader(f)]
    if not rows:
        raise ValueError("No informative follow-up bounds")
    rows.sort(key=lambda row: tuple(row[1:]))
    finite = [v for _, lo, hi in rows for v in (lo, hi) if math.isfinite(v)]
    xmin, xmax = math.floor(min(*finite, 0)) - .4, math.ceil(max(*finite, 0)) + .4
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.axvline(0, color="#485967", linestyle="--", lw=1)
    for i, (_, lo, hi) in enumerate(rows):
        color = "#187564" if lo > 0 else "#385fa0" if hi < 0 else "#69737a"
        left, right = max(xmin, lo), min(xmax, hi)
        ax.plot([left, right], [i, i], color=color, linewidth=2)
        ax.plot(left, i, marker="<" if math.isinf(lo) else "|", color=color, ms=7)
        ax.plot(right, i, marker=">" if math.isinf(hi) else "|", color=color, ms=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Measured selectivity difference, pIC50(C-RAF) − pIC50(VEGFR2)")
    ax.set_title("What the extra measurements can resolve", loc="left", weight="bold", pad=32)
    ax.text(0, 1.015, f"{len(rows)} additional structures have at least one finite bound.",
            transform=ax.transAxes, fontsize=10)
    ax.grid(axis="x", alpha=.15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(.18, .045, "Arrows extend beyond the plot. Bars show assay bounds, not confidence intervals.\n"
             "Values above zero favor C-RAF. A range crossing zero leaves the direction unresolved.",
             fontsize=9)
    fig.subplots_adjust(left=.18, right=.95, top=.88, bottom=.15)
    fig.savefig("figures/h1-followup-bounds.pdf")
    fig.savefig("figures/h1-followup-bounds.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
