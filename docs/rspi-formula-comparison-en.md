# RSPI formula comparison

## What the expert identified

RSPI subtracts the VEGFR2 docking percentile from the C-RAF docking percentile. It measures a directional gap. The pairs (90, 40) and (60, 10) both score 50, although the first has a higher C-RAF percentile. This is a limitation of using a one-dimensional gap for candidate selection. The current pipeline already uses a tie-breaker and parent-relative constraints in its Pareto ranking, so the comparison here isolates the score formula.

## Candidate formula

Define the potency-weighted RSPI as `(C-RAF percentile / 100)² × (100 − VEGFR2 percentile)`. It scores the two objectives jointly on a scale of 0 to 100. When VEGFR2 is below 100, raising the C-RAF percentile raises the score. When C-RAF is above zero, raising the VEGFR2 percentile lowers the score. There is no division by an observed percentile. The fixed exponent of 2 emphasizes higher C-RAF percentiles. This expresses a design preference and was chosen without optimizing a grid on the validation panel.

The two examples score 48.6 and 32.4. In a second comparison, an equal-weight product gives both examples 54. That product is a useful baseline because simply changing subtraction to multiplication does not resolve the expert’s example. The asymmetric formula may still tie other pairs. The new score has no signed zero and expresses a preference under these two computational objectives.

The literature has explored combining relative selectivity and absolute potency. Here the inputs are docking percentiles, so the C-RAF term is a model-based ranking signal. [Target-specific compound selectivity study](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2022.1003480/full)

## What the data showed

The comparison used the same 43 strict compounds, target-specific calibration excluding validation structures, and experimental ΔpIC50 as the outcome. The Spearman difference intervals use 10,000 paired resamples of the same compounds. The panel had already been examined in earlier analyses, so this is exploratory.

| Score | Spearman ρ | Top-20 matches |
| --- | ---: | ---: |
| Original RSPI | 0.190 | 12 |
| C-RAF percentile only | 0.023 | 13 |
| Equal-weight product | 0.067 | 9 |
| Potency-weighted RSPI | 0.075 | 12 |

The potency-weighted change in Spearman was −0.115 with a 95% paired interval of [−0.325, +0.078]. Keep original RSPI for the measured-selectivity comparison. For candidate screening, show both percentiles, apply the existing sorafenib-relative eligibility rules, and display the Pareto front. A clinically meaningful VEGFR2 floor would require independent evidence. Higher C-RAF docking percentile alone cannot establish preserved anticancer activity.

**Judge answer.** “The original RSPI is a difference. I developed an asymmetric version that gives more weight to a high C-RAF percentile and fixes the illustrated tie. It did not improve agreement with measured selectivity in this panel. I therefore retained the original score for that evaluation and used both target percentiles when explaining candidate selection.”

Run `python scripts/compare_rspi_formulas.py` from the repository root in the project environment. [Full comparison](../data/processed/rspi_formula_comparison.json)
