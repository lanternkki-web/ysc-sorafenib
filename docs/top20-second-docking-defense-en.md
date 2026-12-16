# Which molecules are worth a second docking run?

## Poster takeaway

On a fixed library of 3,322 sorafenib derivatives, querying molecules nearest the predicted top-20 cutoff recovered and directly confirmed the full two-structure shortlist with **260 second docking calls in all 20 replay starts**, in either structure order. That used **7.8% of the 3,322 second-structure calls** needed to score the full library. The replay counts calls after the initial C-RAF and first VEGFR2 scores and reuses fixed calibration panels.

My original prediction-plus-diversity strategy also worked. It reached complete recovery in every start at 260 second calls when 4ASD came first, and at 400 when 3WZD came first. A simple cutoff rule was more consistent across the two orders. This is a result worth reporting because it reveals when diversity helps and when a simpler strategy is enough.

## What was tested

The experiment reused saved AutoDock Vina 1.2.7 scores at seed 42 and exhaustiveness 8. The library includes derivatives with scores for C-RAF, VEGFR2 4ASD, and VEGFR2 3WZD. Reference compounds, measured-activity validation compounds, and the sorafenib parent were excluded from the candidate pool. Scores were converted to percentiles using 650 C-RAF references and the same 648 VEGFR2 references for both structures. Higher percentile means stronger predicted binding to that target.

The full-score reference orders molecules by `C-RAF percentile − mean(4ASD percentile, 3WZD percentile)`. This equal-weight RSPI extension was selected for the replay. It favors C-RAF binding over VEGFR2 binding in the docking data. The existing Pareto ranking and the separately preregistered VEGFR2 stability study have their own definitions and results. Exact score ties in this replay were broken by a fixed InChIKey order.

Each method saw the same 60 randomly revealed second-structure scores in each of 20 starts. It could reveal 20 more at a time through 500. After each batch, a linear model fitted to the revealed scores estimated the hidden second percentiles from the corresponding first percentiles. Every method used the same scoring and prediction pipeline. The acquisition policy chose the next batch. A saved second score counted as paid once it was revealed. The complete reference ranking was available to the evaluator.

| Rule | Which molecule gets a second score? |
| --- | --- |
| Random | Sample from the remaining molecules. |
| First-structure rank | Take molecules with the highest RSPI using the first VEGFR2 structure. |
| Predicted rank | Take the molecules with the highest estimated two-structure RSPI. |
| Predicted rank plus diversity | From a pool five times the batch size, use the project’s existing Morgan fingerprints and MaxMin rule to prioritize diverse structures. |
| Nearest cutoff | Take the molecules whose estimated two-structure RSPI is closest to the current 20th score. |
| Estimated cutoff crossing | Use observed model residuals to estimate which molecules could switch sides of the cutoff. These empirical estimates can reflect the sampling policy. |

**Recall@20** is the number of molecules shared by the proposed and fully scored shortlists divided by 20. **Confirmed recall@20** additionally requires a revealed second score for each shared molecule. At zero calls the first structure alone recovered 11 of 20 when starting with 4ASD and 5 of 20 when starting with 3WZD.

## Results to explain

| First → second | Rule | Mean recall at 100 | Mean recall at 200 | First checked budget with all 20 confirmed in all 20 starts |
| --- | --- | ---: | ---: | ---: |
| 4ASD → 3WZD | Random | 59.7% | 58.8% | — |
| 4ASD → 3WZD | First-structure rank | 75.0% | 95.0% | 420 |
| 4ASD → 3WZD | Predicted rank plus diversity | 76.0% | 96.8% | 260 |
| 4ASD → 3WZD | Nearest cutoff | 84.0% | 95.0% | 260 |
| 3WZD → 4ASD | Random | 31.2% | 31.2% | — |
| 3WZD → 4ASD | First-structure rank | 42.8% | 85.2% | 280 |
| 3WZD → 4ASD | Predicted rank plus diversity | 53.0% | 85.0% | 400 |
| 3WZD → 4ASD | Nearest cutoff | 47.8% | 82.2% | 260 |

With 4ASD first, the nearest-cutoff rule recovered at least 16 of 20 in all 20 starts by 100 calls. In the reverse order all 20 starts crossed the same target by 200 calls. The advantage depends on the starting structure, budget, and whether the goal is 16 or all 20. At 200 calls, adding diversity to predicted rank gained 1.75 and 4.25 percentage points in the two orders. Those gains describe variation over paired acquisition starts within one fixed library. Generalization requires new data.

[Full results and seed-level counts](../data/processed/top20_second_docking.json) · [Poster figure](../figures/top20-second-docking.pdf)

## A 40-second opening

> We had two VEGFR2 structures, and the first structure alone missed up to 15 compounds in our full two-structure top 20. I asked how to decide which molecules were worth docking a second time. I hid the second scores and made every method pay the same budget to reveal them. Checking molecules closest to the top-20 cutoff recovered and confirmed all 20 after 260 second calls in each of our 20 starts, whichever structure came first. The diversity strategy was competitive, but its benefit depended on the starting structure and budget. This measures recovery of a computational ranking. Our separate measured-activity analysis tests whether the ranking matches biological data.

## What to improve before judging

1. **Put the CS question above the chemistry.** Use the data pipeline diagram and the two-panel budget curve at the center of the poster. Draw a toy cutoff with ranks 19, 20, and 21. Explain why querying a molecule near 20 can change the selection, while spending that query on the current rank 1 might tell you little about membership. Link your true design decisions and code changes to your logbook.
2. **Make the baseline comparison fair and visible.** Show random, first-structure rank, and predicted rank alongside diversity and cutoff selection. Report that diversity beat predicted rank at 200 in this library and that nearest-cutoff reached complete recovery consistently at a lower worst-order budget. Keep the 60 starting calls in the cost. Show confirmed recall near the budget you quote.
3. **Freeze the next evaluation before collecting or viewing its results.** Write down the shortlist definition, query budget, metrics, ties, and handling of docking failures. Keep the published preregistered ensemble analysis separate. Use a held-out set of chemically similar groups or an independent third VEGFR2 conformation to check how results transfer. Test sensitivity to the equal weights, cutoff size, and starter size as labeled secondary analyses.
4. **Strengthen H1 without changing the question.** Retain the recalibrated 43-compound benchmark and its interval. Verify assay conditions for the 21 additional structures with informative bounds, collect paired scores if feasible, and report total comparable pairs and concordance. Preserve limits such as `>` and do not treat overlapping ranges as known order. Account for compounds shared across publications when estimating uncertainty. [Measured-activity panel](../data/processed/h1_interval_panel_followup.csv)
5. **Measure actual compute costs separately.** Repeat on the same hardware with the same worker count. Log CPU time, wall time, failures, and model overhead. The 260-of-3,322 figure applies to second-stage calls. The first-structure scoring, calibration, and C-RAF scoring are outside that denominator.
6. **Tighten the biology claim.** Explain that weaker VEGFR2 inhibition may reduce antiangiogenic activity. A docking score or shortlist agreement alone cannot establish preserved tumor control or reduced side effects. State what you measured, then state the separate evidence needed to test a biological claim. [Murphy et al.](https://ajp.amjpathol.org/article/S0002944010626491/pdf#page=9)
7. **Rehearse the difficult questions.** Be ready to explain why both directions matter, who chose the ranking rule, what happens when two ranks tie, how you prevented hidden scores from entering the model, and what would make you reject the cutoff strategy. Report the simple method winning as a finding. Have a one-page evidence sheet with the commands, calibration counts, and original result files.

[Project architecture](../figures/sorafenib-data-architecture.pdf) · [Broader YSC and ISEF review](ysc-isef-review-en.md)

## Reproduce the experiment

Run in the repository root with the project’s `ysc` environment active.

```powershell
python scripts/top20_second_docking.py
python scripts/plot_top20_second_docking.py
python -m pytest -q tests/test_top20_second_docking.py
```
