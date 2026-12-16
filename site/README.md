# Sorafenib results dashboard

Open [index.html](index.html) in a browser to view the local dashboard. Keep the HTML, styles, dashboard script, and data bundle in the same folder. The charts and controls work offline. The repository link opens GitHub.

- **Docking budget** compares the four acquisition rules at a budget you choose, including uncertainty and the paired difference when adding ML to diversity.
- **Second structure** switches receptor order and lets you compare shortlist overlap with overlap confirmed by a revealed second score.
- **Model benchmarks** compares rank correlation, score error, fit time, and top-20 overlap.
- **Candidate ranking** plots both docking percentiles and filters the scored library by screen status, Pareto front, or structure identifier.
- **Measured activity** shows the held-out IC50 results, the RSPI formula comparison, and the follow-up interval audit.
- **Pipeline diagnostics** covers the scoring funnel, conformation sensitivity, prediction intervals, worker timing, and property prediction coverage.

From the repository root, run `python scripts/build_results_dashboard.py` after regenerating the results. The published GitHub repository and the Wix account are separate from this local dashboard.
