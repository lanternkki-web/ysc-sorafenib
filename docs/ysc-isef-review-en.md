# YSC poster and oral defense

## Independent assessment

The strongest Computer Science contribution is the decision rule that chooses which expensive docking scores to compute under a fixed budget. Sorafenib supplies the application, and docking supplies the reference rankings for that computational benchmark. Use the original judges’ comments as the design brief. Present the data pipeline, explain the rule, and show where it improves on a competitive baseline.

**Suggested title**  
Budgeted and Robust Molecular Ranking for Virtual Screening  
*A Sorafenib Case Study*

| What to show | What the project can defend |
| --- | --- |
| Data pipeline | ChEMBL records → target and assay filtering → structure standardization and deduplication → SQLite docking queue and cached scores → per-target percentiles → Pareto ranking. Listed separately, the measured IC50 panel evaluates agreement with experiments. |
| Ranking algorithm | Compute the target-specific empirical percentiles. RSPI subtracts the VEGFR2 percentile from the C-RAF percentile. Equal differences can describe different absolute levels, so show both coordinates and the parent reference in a scatter plot. Explain dominance and what Pareto ranking preserves. |
| Main CS result | At 1,000 revealed scores out of 4,012, score-plus-diversity retrieved 68.5% of the full-pool C-RAF docking top 20, versus 46.0% for score-only greedy and 19.5% for random. The budget includes 500 initial scores. Report this as a retrospective replay over 10 seeds. |
| Local algorithm benchmark | On 3,323 exported percentile pairs before screening constraints, sorting and sweeping returned the same first front as all-pairs comparison. Median time over nine runs was 3.81 ms versus 29.14 ms. Label it as first-front computation on one machine. |
| Measured selectivity check | Eight of the 48 validation structures overlapped the original calibration pool. Excluding validation structures from calibration gave Spearman ρ = 0.190, bootstrap 95% CI [−0.110, 0.463], among the 43 strict observations. This leaves the direction and strength of the biological association uncertain. |

[Architecture diagram](../figures/sorafenib-data-architecture.pdf) · [Budget benchmark](../data/processed/al_multiseed.json) · [Recomputed measured-activity comparison](../data/processed/h1_disjoint_evaluation.json)

## The experiment I would add

**Can the pipeline buy a second VEGFR2 score only when it could change the shortlist?** Finish the current preregistered 4ASD-versus-3WZD stability analysis first. Then register a separate replay with the same molecule pool and budget for every method.

1. Treat the first VEGFR2 score as the initial observation. Make the second score available as a paid query. Hide all unpaid values from the algorithm. Build the full two-structure consensus once for evaluating the replay.
2. Prioritize molecules near the shortlist boundary and estimate which second scores could move them across it. A first version can fit a prediction interval for the second score using only revealed examples. For each eligible molecule, propagate the interval through the ranking rule. If an interval crosses the current top-20 cutoff, it is a candidate for another query. Define what to do with exact ties in advance.
3. Compare with random allocation, best-first from the first ranking, and boundary-first without uncertainty. Keep the initial scored set and per-structure budget fixed. Include the full two-structure ranking as the reference used to compute recall. ECR and mean ranks are published or standard aggregation baselines.
4. Plot recall@20 against the number of second-structure calls. Compare the calls needed to recover 16 of 20, and report cohorts that miss that target. Separate CPU time and wall time from query count. Group related compounds when splitting data for the interval model and report the grouped and ordinary split results.
5. Show uncertainty and the failure case. Agreement with the fully scored reference measures reproduction of a computational ranking. Generalization to a third structure requires fresh scores, and agreement with measured activity requires a held-out activity panel.

Suggested final figure. Put the first- and second-structure rankings on parallel axes and connect molecules that enter or leave the top 20. Highlight one molecule whose rank shift changes whether the algorithm pays for another score. Place the budget–recall curve beside it. This gives every line in the diagram a purpose.

[Palacio-Rodríguez et al. on exponential consensus ranking](https://www.nature.com/articles/s41598-019-41594-3) · [Jamieson and Talwalkar on allocating limited evaluations](https://proceedings.mlr.press/v51/jamieson16.html) · [Wallach and Heifets on chemical similarity and benchmark bias](https://pubmed.ncbi.nlm.nih.gov/29698607/)

## Make the data limitation visible

If a band such as [0, 2] is a plotting bin, run the comparison on the original continuous measurements. If it represents an assay limit, preserve the interval and compare pairs only when their ranges establish the order. The additional ChEMBL audit recovered 103 unique structures after matching both targets within the same publication and applying assay filters. Of 62 outside the original panel, 21 have a finite bound on the selectivity difference and 41 have an unbounded difference. The new structures still need paired docking scores. That makes the useful follow-up group explicit.

Use the Sorafenib row as a reference on the ranking plot. Treat weaker VEGFR2 activity as a trade-off to investigate. Murphy et al. found that sorafenib suppressed tumor angiogenesis in mouse models, and their downstream measurements could not isolate the effects of RAF versus VEGFR2. Preserved tumor control and reduced adverse effects require their own evidence.

[Follow-up panel](../data/processed/h1_interval_panel_followup.csv) · [Number-line figure](../figures/h1-followup-bounds.pdf) · [Murphy et al., discussion](https://ajp.amjpathol.org/article/S0002944010626491/pdf#page=9)

## Open the interview in 30 seconds

> When a screening system can afford to score only a fraction of its library, which molecules should it score next? I compared a rule that balances predicted score and molecular diversity with two simpler rules at the same budget. In a replay of 4,012 C-RAF docking results, our rule recovered about 69% of the top 20 after revealing 1,000 scores. The score-only rule recovered 46%, and random recovered 20%. The next question is whether we can use the same budgeted approach when the shortlist depends on which protein structure we use.

Rehearse drawing the pipeline and explaining one decision on a toy set of five molecules. Bring a notebook entry that shows which code and decisions you personally contributed, the baseline definition, and one outcome that challenged your original hypothesis. ISEF’s published rubric gives 20 points to creativity and potential impact and 35 to presentation, with particular emphasis on the interview.

[Regeneron ISEF Grand Award judging criteria](https://www.societyforscience.org/isef/grand-award/criteria/)
