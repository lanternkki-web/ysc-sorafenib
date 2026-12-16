"""Render the second-docking budget curves for the YSC poster."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    data = json.loads(Path("data/processed/top20_second_docking.json").read_text(encoding="utf-8"))
    styles = {
        "first_score": ("First-structure rank", "#25638c", "-"),
        "predicted_score": ("Predicted rank", "#7f5a98", "-."),
        "score_diversity": ("Predicted rank + diversity", "#106e5a", "-"),
        "near_cutoff": ("Nearest cutoff", "#b65227", "-"),
        "crossing_probability": ("Estimated cutoff crossing", "#595268", ":"),
        "random": ("Random", "#747e8c", "--"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for ax, (direction, result) in zip(axes, data["directions"].items()):
        first, second = direction.split("_then_")
        ax.set_title(f"Start with {first}, query {second}", loc="left", weight="bold")
        ax.axhline(0.8, color="#9aa3ac", linewidth=0.8)
        for method, (label, color, line) in styles.items():
            ax.plot(data["budgets"], result["methods"][method]["mean_recall"],
                    color=color, linestyle=line, linewidth=2, label=label)
        ax.scatter(0, result["first_structure_hits"] / data["k"], marker="D",
                   s=28, color="#243243", label="First only, 0 calls")
        ax.set(xlabel="Second docking calls (includes 60 initial calls)", xlim=(-12, 510), ylim=(0.18, 1.035))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks([.2, .4, .6, .8, 1])
        ax.grid(axis="y", alpha=0.13)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recall of the full two-structure top 20")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .055))
    fig.suptitle("Finding the top 20 with fewer second docking calls", x=.09, y=.96,
                 ha="left", fontsize=19, weight="bold", color="#243243")
    fig.text(.09, .891, f"{data['n']:,} sorafenib derivatives · {len(data['seeds'])} paired starts · "
             "Retrospective replay of saved scores", fontsize=10, color="#3f5260")
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.265, wspace=.14)
    fig.savefig("figures/top20-second-docking.pdf")
    fig.savefig("figures/top20-second-docking.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
