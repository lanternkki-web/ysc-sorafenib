# Does machine learning add value beyond molecular diversity?

## Experiment design

The C-RAF replay compares four acquisition rules. Every rule starts with the same 500 structures from the project's saved selection file. Each rule then reveals 100 additional docking scores in each of five rounds for a budget of 1,000. The reference shortlist is the 20 strongest C-RAF docking scores in the full scored pool of 4,012 structures. Ties use the saved structure ID. The pool includes derivatives and scored reference and validation structures. The benchmark uses saved Vina 1.2.7 scores at seed 42 and exhaustiveness 8.

| Rule | How it selects the next batch |
| --- | --- |
| Random | Samples uniformly from the remaining structures. |
| Diversity only | Applies MaxMin to Morgan fingerprints, using previously selected structures as starting points. |
| ML only | Fits the project's five-member XGBoost ensemble using revealed scores and prioritizes the best predicted C-RAF docking scores. |
| ML + diversity | Uses the same ensemble to shortlist the 500 best predicted candidates, then uses the same MaxMin selection as the diversity-only rule to choose 100. |

In the ML arms, the model retrains after each batch. The experiment uses ten matched seeds. The starter set stays fixed, so the intervals reflect variability across model and selection seeds on this library. The diversity-only policy is deterministic given that starter set. We count each newly revealed score once and use the same total budgets across all methods.

This four-way replay uses one fixed docking protocol and anchors both diversity rules to previous acquisitions. Those design decisions differ from the earlier three-way benchmark. Use the four-way numbers together when reporting the comparison.

## Results

| Rule | Recall at 600 calls | Recall at 1,000 calls |
| --- | ---: | ---: |
| Random | 12.5% | 21.0% |
| Diversity only | **35.0%** | 55.0% |
| ML only | 31.5% | 40.0% |
| ML + diversity | 24.0% | **74.5%** |

At 1,000 calls, ML plus diversity found an average of 14.9 out of 20. The paired gain over diversity alone was **19.5 percentage points** with a 95% bootstrap interval of **16.5 to 22.5 points**. The paired gain over ML alone was **34.5 points** with an interval of **31.5 to 37.5 points**. The curves show a budget trade-off. Diversity alone led after the first 100 extra calls, and the combined strategy finished ahead. ML-only selection stopped improving after 700 calls in these runs.

**What to say at YSC**

> We tested whether machine learning buys us anything when we already select diverse molecules. Every rule started with the same 500 docking scores and had the same total budget. Diversity alone did best at 600 calls. At 1,000 calls, machine learning plus diversity found about 15 of the 20 strongest C-RAF docking results, compared with 11 from diversity alone and 8 from machine learning alone. So the combination helped on this library, and the benefit depended on the budget.

## How to explain the graph

The left panel shows mean recall@20 as the budget increases. Recall@20 is the fraction of the fully scored shortlist that has been found among the revealed structures. The right panel holds the budget at 1,000 and compares the rule pairs. The matched difference between **ML + diversity** and **diversity only** measures what the ML shortlist adds to a policy that already explores diverse structures. The difference between **ML + diversity** and **ML only** measures what MaxMin adds to a predicted-score policy.

The outcomes are computational docking ranks. Agreement with experimental selectivity is covered by the measured-activity panel. The replay has no new docking wall time, and its budget counts score calls. A fresh library or an independent split by chemical series would be needed to test whether the result transfers.

## Reproduce

```powershell
python scripts/ml_four_way.py
python scripts/plot_ml_four_way.py
python scripts/build_results_dashboard.py
```

Use the project's `ysc` environment and run the commands from the repository root. [Poster figure](../figures/ml-four-way.pdf) · [Interactive dashboard](../site/index.html) · [Full benchmark](../data/processed/ml_four_way.json)
