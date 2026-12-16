"""Export the matched-budget four-way benchmark as a poster figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


STYLES = {
    "random": ("Random", "#65727b", "--", "o"),
    "diversity_only": ("Diversity only", "#a44929", ":", "D"),
    "ml_only": ("ML only", "#315c9b", "-.", "s"),
    "ml_diversity": ("ML + diversity", "#14624e", "-", "o"),
}


def main():
    report = json.loads(Path("data/processed/ml_four_way.json").read_text(encoding="utf-8"))
    fig, (ax, effects) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.65, 1]})
    for key, (name, color, line, marker) in STYLES.items():
        r = report["aggregates"][key]
        ax.plot(r["budgets"], r["mean_recall"], label=name, color=color, linestyle=line,
                marker=marker, linewidth=2.2, markersize=5)
        ax.fill_between(r["budgets"], r["lo"], r["hi"], color=color, alpha=.12)
    ax.set(title="Recall as docking scores are revealed", xlabel="C-RAF docking calls (includes starter set)",
           ylabel="Top-20 docking recall", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False)
    comparisons = [
        ("ML added to diversity", "ml_diversity_minus_diversity_only"),
        ("Diversity added to ML", "ml_diversity_minus_ml_only"),
        ("ML alone vs random", "ml_only_minus_random"),
        ("Diversity alone vs random", "diversity_only_minus_random"),
    ]
    for pos, (name, key) in enumerate(comparisons):
        r = report["paired_differences"][key][-1]
        effects.errorbar(100*r["value"], pos, xerr=[[100*(r["value"]-r["lo"])],
                                                   [100*(r["hi"]-r["value"])]],
                         fmt="o", color="#14624e", capsize=3)
        effects.text(.02, pos-.29, name, transform=effects.get_yaxis_transform(), color="#294436",
                     fontsize=9)
    effects.axvline(0, color="#8b9691", lw=1)
    effects.set(title="What each component adds at 1,000 calls", xlabel="Recall difference (percentage points)",
                yticks=[], ylim=(3.7, -.65))
    for plot in (ax, effects):
        plot.spines[["top", "right"]].set_visible(False)
        plot.grid(axis="y" if plot is ax else "x", alpha=.15)
        plot.set_axisbelow(True)
    fig.suptitle("Machine learning and diversity under the same docking budget",
                 x=.085, y=.97, ha="left", fontsize=18, weight="bold")
    fig.text(.085, .893, f"{report['n_scored']:,} scored structures · {len(report['seeds'])} paired seeds · "
             "95% bootstrap intervals", fontsize=10)
    fig.subplots_adjust(left=.085, right=.975, bottom=.15, top=.79, wspace=.28)
    fig.savefig("figures/ml-four-way.pdf")
    fig.savefig("figures/ml-four-way.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
