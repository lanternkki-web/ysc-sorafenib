"use strict";
const data = window.projectData;
const view = document.querySelector("#view");
const palette = ["#65727b", "#a44929", "#315c9b", "#14624e", "#735488", "#a17c18"];
const labels = {
  random:"Random", diversity_only:"Diversity only", ml_only:"ML only", ml_diversity:"ML + diversity",
  first_score:"First-structure rank", predicted_score:"Predicted rank", score_diversity:"Predicted rank + diversity",
  near_cutoff:"Nearest cutoff", crossing_probability:"Estimated crossing", ridge:"Ridge",
  random_forest:"Random Forest", lightgbm:"LightGBM", xgboost:"XGBoost", original_rspi:"Original RSPI",
  craf_only:"C-RAF only", equal_weight_product:"Equal-weight product", potency_weighted_rspi:"Potency-weighted RSPI"
};
const percent = x => (x * 100).toFixed(1) + "%";
const integer = x => Number(x).toLocaleString("en-US");
const decimal = x => Number(x).toFixed(3);
const label = name => labels[name] || name.replaceAll("_", " ");
const metric = (value, name) => `<div class="metric"><strong>${value}</strong><span>${name}</span></div>`;
const panel = (title, content) => `<article class="panel"><h2>${title}</h2>${content}</article>`;
const table = (heads, rows) => `<div class="table-scroll"><table><thead><tr>${heads.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;

function lineChart(budgets, series, index, yLabel, xLabel) {
  const left = 63, right = 851, top = 17, bottom = 280;
  const x = b => left + (b - budgets[0]) / (budgets.at(-1) - budgets[0]) * (right - left);
  const y = p => bottom - p * (bottom - top);
  const grid = [0,.25,.5,.75,1].map(p => `<line class="grid" x1="${left}" x2="${right}" y1="${y(p)}" y2="${y(p)}"/><text class="axis" x="${left-9}" y="${y(p)+4}" text-anchor="end">${p*100}%</text>`).join("");
  const ticks = budgets.filter((_,i) => budgets.length <= 7 || i % 5 === 0 || i === budgets.length-1);
  const lines = series.map((s,i) => {
    const color = palette[i];
    const path = values => values.map((p,j) => `${x(budgets[j])},${y(p)}`);
    const band = s.lo ? `<polygon points="${path(s.lo).concat(path(s.hi).reverse()).join(" ")}" fill="${color}" opacity=".08"/>` : "";
    const tooltip = `${s.name}, ${percent(s.values[index])} at ${budgets[index]} calls`;
    return band + `<polyline points="${path(s.values).join(" ")}" stroke="${color}" stroke-width="2.8" stroke-dasharray="${["7 4","2 3","9 3","0","5 3","2 2"][i]}" fill="none"/><circle cx="${x(budgets[index])}" cy="${y(s.values[index])}" r="5" fill="${color}"><title>${tooltip}</title></circle>`;
  }).join("");
  return `<div class="chart-scroll"><svg class="plot" viewBox="0 0 880 335" role="img" aria-label="${yLabel} versus ${xLabel}">${grid}
    <line x1="${x(budgets[index])}" x2="${x(budgets[index])}" y1="${top}" y2="${bottom}" stroke="#9ba99c" stroke-dasharray="4 4"/>
    ${lines}
    ${ticks.map(b => `<text class="axis" x="${x(b)}" y="302" text-anchor="middle">${b}</text>`).join("")}
    <text class="axis-title" x="455" y="326" text-anchor="middle">${xLabel}</text>
    </svg></div><div class="legend">${series.map((s,i) => `<span><i style="--c:${palette[i]}"></i>${s.name}</span>`).join("")}</div>`;
}

function budgetView() {
  const report = data.ml_four_way;
  if (!report) {
    view.innerHTML = panel("Four-way docking budget", "<p>The four-way replay is in progress. The completed experiments are available in the other tabs.</p>");
    return;
  }
  const entries = Object.entries(report.aggregates);
  const budgets = entries[0][1].budgets;
  view.innerHTML = panel("Machine learning at the same docking budget",
    `<p>Mean recall of the full C-RAF docking top 20. All four methods start with the same ${report.n_seed} known scores. Bands show 95% bootstrap intervals across ${report.seeds.length} paired seeds.</p>
    <div class="controls"><label for="budget">Docking calls <input id="budget" type="range" min="0" max="${budgets.length-1}" value="${budgets.length-1}"><output id="budget-value" for="budget"></output></label></div>
    <div id="budget-chart"></div><div id="budget-table"></div><p class="note" id="paired-effect"></p>
    <p class="note">The target is a ranking of saved docking scores. Docking calls are counted even though the experiment reuses existing results.</p>`);
  const slider = document.querySelector("#budget");
  function render() {
    const i = +slider.value;
    document.querySelector("#budget-value").textContent = integer(budgets[i]);
    slider.setAttribute("aria-valuetext", `${budgets[i]} docking calls`);
    const series = entries.map(([name, r]) => ({name:label(name), values:r.mean_recall, lo:r.lo, hi:r.hi}));
    document.querySelector("#budget-chart").innerHTML = lineChart(budgets, series, i, "Recall at 20", "Total C-RAF docking calls");
    const rows = entries.map(([name, r]) => [label(name), percent(r.mean_recall[i]),
      `${percent(r.lo[i])} – ${percent(r.hi[i])}`, (report.k * r.mean_recall[i]).toFixed(1)]);
    document.querySelector("#budget-table").innerHTML = table(["Selection rule", "Mean recall", "95% bootstrap interval", "Mean of 20 found"], rows);
    const effect = report.paired_differences.ml_diversity_minus_diversity_only[i];
    const pp = x => `${x>0?"+":""}${(100*x).toFixed(1)}`;
    document.querySelector("#paired-effect").textContent = `ML added to diversity at this budget: ${pp(effect.value)} percentage points (paired 95% interval ${pp(effect.lo)} to ${pp(effect.hi)}).`;
  }
  slider.addEventListener("input", render);
  render();
}

function structureView() {
  const report = data.top20_second_docking;
  const names = Object.keys(report.directions);
  view.innerHTML = panel("When a second protein structure changes the shortlist",
    `<p>Recover the fully scored two-structure top 20 using as few second calls as possible. The first VEGFR2 structure and C-RAF are already scored.</p>
    <div class="controls"><label>Structure order <select id="order">${names.map(n => `<option value="${n}">${n.replace("_then_", " → ")}</option>`).join("")}</select></label>
    <label>Metric <select id="recall"><option value="mean_recall">Shortlist recovery</option><option value="mean_confirmed_recall">Recovery with second score confirmed</option></select></label>
    <label>Second calls <input id="second-budget" type="range" min="0" max="${report.budgets.length-1}" value="${report.budgets.indexOf(260)}"><output id="second-value" for="second-budget"></output></label></div>
    <div id="second-chart"></div><div id="second-table"></div>`);
  const order = document.querySelector("#order");
  const recall = document.querySelector("#recall");
  const slider = document.querySelector("#second-budget");
  function render() {
    const i = +slider.value;
    const item = report.directions[order.value];
    document.querySelector("#second-value").textContent = report.budgets[i];
    slider.setAttribute("aria-valuetext", `${report.budgets[i]} second calls`);
    const entries = Object.entries(item.methods);
    const series = entries.map(([name,r]) => ({name:label(name), values:r[recall.value]}));
    document.querySelector("#second-chart").innerHTML = lineChart(report.budgets, series, i, "Top-20 recall", "Second VEGFR2 docking calls");
    document.querySelector("#second-table").innerHTML =
      table(["Selection rule", "Recall", "Runs that first reached 16 by this budget"],
        entries.map(([name,r]) => [label(name),percent(r[recall.value][i]),`${r.first_budget_to_16.filter(b=>b !== null && b <= report.budgets[i]).length} / ${report.seeds.length}`]));
  }
  order.addEventListener("change", render);
  recall.addEventListener("change", render);
  slider.addEventListener("input", render);
  render();
}

const bars = rows => `<div class="bars">${rows.map(([name, fraction, value]) => `<div class="bar-row"><span>${name}</span><span class="bar-track"><i style="width:${Math.max(0,Math.min(fraction*100,100))}%"></i></span><strong>${value}</strong></div>`).join("")}</div>`;
function modelView() {
  const models = data.ml_benchmark;
  view.innerHTML = panel("How well do models predict docking scores?",
    `<p>${models.n_splits}-fold scaffold-grouped replay on ${integer(models.n_molecules)} scored structures. Choose a metric to compare global ranking with the shortlist.</p>
    <div class="controls"><label>Metric <select id="model-metric"><option value="spearman">Spearman ρ</option><option value="rmse">RMSE · lower is better</option><option value="top">Top-20 overlap</option><option value="time">Model fit time</option></select></label></div><div id="model-chart"></div>
    <p class="note">The predicted targets are docking scores. Measured enzyme activity is evaluated separately.</p>`);
  const select = document.querySelector("#model-metric");
  function render() {
    const values = models.results.map(r => select.value === "top" ? r.top_k_overlap["20"]
      : select.value === "time" ? r.fit_seconds : r.metrics[select.value].value);
    const max = ["top","spearman"].includes(select.value) ? 1 : Math.max(...values) * 1.07;
    document.querySelector("#model-chart").innerHTML = bars(models.results.map((r,i) => [
      label(r.name), values[i]/max, select.value === "top" ? percent(values[i]) :
      select.value === "time" ? values[i].toFixed(1) + " s" : decimal(values[i])]));
  }
  select.addEventListener("change", render);
  render();
}

function rankingView() {
  const s = data.ranking_summary;
  view.innerHTML = panel("Explore the candidate ranking",
    `<p>Each dot is a scored structure. The dashed lines show the sorafenib reference percentiles. Highlighted dots meet the computational screening criteria.</p>
    <div class="controls"><label>Filter <select id="candidate-filter"><option value="all">All scored structures</option><option value="pass">Passes screen</option><option value="front">First Pareto front</option></select></label><label>Find structure <input type="search" id="candidate-search" placeholder="InChIKey"></label></div>
    <div id="candidate-chart"></div><div id="candidate-table"></div>`);
  const filter = document.querySelector("#candidate-filter");
  const search = document.querySelector("#candidate-search");
  function render() {
    const rows = data.candidates.filter(r => (filter.value === "all" || (filter.value === "pass" ? r[5] : r[6] === 1)) && r[1].includes(search.value.trim().toUpperCase()));
    const x = p => 59 + 680 * p / 100;
    const y = p => 308 - 278 * p / 100;
    const ticks = [0,25,50,75,100];
    const grid = ticks.map(t => `<path class="grid" d="M${x(0)} ${y(t)}H${x(100)} M${x(t)} ${y(0)}V${y(100)}"/><text class="axis" x="${x(t)}" y="330" text-anchor="middle">${t}</text><text class="axis" x="48" y="${y(t)+4}" text-anchor="end">${t}</text>`).join("");
    document.querySelector("#candidate-chart").innerHTML = `<div class="chart-scroll"><svg class="plot" viewBox="0 0 770 365" role="img" aria-label="C-RAF and VEGFR2 docking percentiles">${grid}
      <path stroke="#705541" stroke-dasharray="6 4" d="M${x(s.sorafenib_percentile_craf)} ${y(0)}V${y(100)} M${x(0)} ${y(s.sorafenib_percentile_vegfr2)}H${x(100)}"/>
      ${rows.slice().reverse().map(r => `<circle cx="${x(r[2])}" cy="${y(r[3])}" r="${r[6]===1?5:2.6}" fill="${r[6]===1?"#a44929":r[5]?"#14624e":"#829588"}" opacity="${r[5]?".85":".22"}"><title>Rank ${r[0]} · ${r[1]} · RSPI ${r[4]}</title></circle>`).join("")}
      <text class="axis-title" x="400" y="354" text-anchor="middle">C-RAF percentile</text><text class="axis-title" x="17" y="168" text-anchor="middle" transform="rotate(-90 17 168)">VEGFR2 percentile</text></svg></div>`;
    document.querySelector("#candidate-table").innerHTML = `<p class="note">${integer(rows.length)} matches · showing up to 15 ranked rows</p>` +
      table(["Rank","InChIKey","C-RAF","VEGFR2","RSPI","Screen"],
        rows.slice(0,15).map(r=>[r[0],`<code>${r[1]}</code>`,r[2],r[3],r[4],r[5]?"Pass":"Outside criteria"]));
  }
  filter.addEventListener("change", render);
  search.addEventListener("input", render);
  render();
}

function validationView() {
  const h = data.h1_disjoint_evaluation;
  const i = data.h1_interval_panel;
  const formulas = Object.entries(data.rspi_formula_comparison.methods);
  view.innerHTML = panel("Agreement with measured selectivity",
    `<p>Evaluation compounds were excluded from percentile calibration. The experimental outcome is the difference in measured pIC50 across the two targets.</p><div class="metrics">
    ${metric(h.n_validation,"paired validation structures")}${metric(h.n_strict,"strict observations")}${metric(decimal(h.spearman_rspi.value),"original RSPI Spearman ρ")}</div>
    <p class="note">95% bootstrap interval [${decimal(h.spearman_rspi.lo)}, ${decimal(h.spearman_rspi.hi)}]. The association remains unresolved.</p>`) +
    panel("Compare the score formulas", coefficientPlot(formulas) + table(["Formula","Spearman ρ","95% interval","Measured top-20 matches"],
      formulas.map(([name,r]) => [label(name),decimal(r.spearman),r.spearman_ci95.map(decimal).join(" to "),r.hits_in_top20_by_measured_selectivity]))) +
    panel("Follow-up measurements", `<p>${i.unique_structures} unique structures in the interval audit. ${i.new_structures} were outside the original panel, and ${i.new_with_finite_bound} of those had an informative bound for follow-up.</p>`);
}

function coefficientPlot(formulas) {
  const x = v => 225 + (v + .5) * 595;
  return `<div class="chart-scroll"><svg class="plot" viewBox="0 0 850 196" role="img" aria-label="Spearman correlations with bootstrap intervals">
    ${[-.5,-.25,0,.25,.5].map(t=>`<line x1="${x(t)}" x2="${x(t)}" y1="12" y2="158" stroke="${t===0?"#a44929":"#dfe5da"}" stroke-dasharray="${t===0?"5 4":"0"}"/><text class="axis" x="${x(t)}" y="180" text-anchor="middle">${t}</text>`).join("")}
    ${formulas.map(([name,r],i)=>{
      const y=28+i*37;
      return `<text class="axis" x="10" y="${y+4}">${label(name)}</text><line x1="${x(r.spearman_ci95[0])}" x2="${x(r.spearman_ci95[1])}" y1="${y}" y2="${y}" stroke="#14624e" stroke-width="3"/>
        <circle cx="${x(r.spearman)}" cy="${y}" r="5" fill="#14624e"><title>${decimal(r.spearman)} · ${r.spearman_ci95.map(decimal).join(" to ")}</title></circle>`;
    }).join("")}</svg></div>`;
}

function systemView() {
  const r = data.ranking_summary;
  const b = data.benchmark;
  const c = data.conformal_coverage;
  const a = data.admet_summary;
  const scaffold = data.scaffold_baseline;
  const novelty = data.novelty;
  const dockingCheck = data.dude_results[0];
  view.innerHTML = panel("From data to shortlist", `<p>ChEMBL extraction → assay filtering → structural deduplication → SQLite queue and score cache → per-target percentile calibration → Pareto screening.</p><div class="metrics">
    ${metric(integer(r.n_candidates),"paired candidate scores")}${metric(integer(r.n_passing),"pass the docking screen")}${metric(r.front_size,"first Pareto front")}</div>`) +
    `<div class="split">${panel("Prediction intervals", `<p>Nominal coverage ${percent(c.promised)}. Observed mean across ${c.n_splits} folds was ${percent(c.mean_coverage)}.</p>` + bars(c.per_fold.map(f=>[`Fold ${f.fold+1}`, f.coverage, percent(f.coverage)])))}
    ${panel("Protein structure sensitivity", `<p>The saved consistency report has Spearman ρ = ${decimal(data.consistency.structure_rho)} across the two VEGFR2 rankings. Use the second-structure tab to see the shortlist consequence.</p>`)}</div>` +
    panel("Docking worker benchmark", `<p>${b.n_jobs_per_combo} jobs per configuration on ${b.topology.physical_cores} physical cores.</p>` +
      table(["Processes","Threads per job","Wall seconds","CPU seconds"],
        b.rows.map(w=>[w.n_processes,w.n_threads_per_job,Number(w.wall_seconds).toFixed(1),Number(w.cpu_seconds).toFixed(1)]))) +
    `<div class="split">${panel("Library design checks",
      `<p>All ${integer(scaffold.constrained.scaffold_kept)} constrained candidates kept the scaffold, compared with ${percent(scaffold.unconstrained.scaffold_kept/scaffold.unconstrained.n)} in the unconstrained comparison.</p><p>Against ${integer(novelty.n_known)} known structures, the library had ${novelty.n_exact} exact matches. Median nearest-reference similarity was ${decimal(novelty.median_similarity)}.</p>`)}
    ${panel("VEGFR2 docking benchmark", `<p>${dockingCheck.n_actives} actives and ${dockingCheck.n_decoys} decoys in the saved DUD-E benchmark.</p>` +
      bars([["ROC AUC",dockingCheck.auc,decimal(dockingCheck.auc)],
            ["PR AUC",dockingCheck.pr_auc,decimal(dockingCheck.pr_auc)],
            ["PR baseline",dockingCheck.pr_baseline,decimal(dockingCheck.pr_baseline)]]))}</div>` +
    panel("Property prediction coverage", `<p>SwissADME predictions for ${integer(a.n_with_swissadme)} structures. ProTox predictions for ${integer(a.n_with_protox)} structures.</p>` +
      table(["Flag","All with known flag status","Screened with known flag status"],
        Object.entries(a.flags_all).map(([k,v])=>{
          const selected = a.flags_selected[k];
          return [label(k),`${integer(v.n_flagged)} / ${integer(v.n_known)}`,
            selected ? `${integer(selected.n_flagged)} / ${integer(selected.n_known)}` : "—"];
        }))) +
    panel("Matched molecular pairs", `<p>${integer(data.matched_pairs.length)} transformations have reported multiple-testing adjustments. These are exploratory docking comparisons.</p>` +
      table(["Transformation","Pairs","Median RSPI change","Adjusted p-value"], data.matched_pairs.slice(0,8)
        .map(r=>[`${escapeText(r.from)} → ${escapeText(r.to)}`,r.pairs,r.median_rspi,decimal(r.q_value)])));
}

function escapeText(value) {
  return value.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
}

const pages = {budget:budgetView, structures:structureView, models:modelView, ranking:rankingView,
  validation:validationView, system:systemView};
if (data) {
  const r = data.ranking_summary;
  document.querySelector("#headline-stats").innerHTML = metric(integer(r.n_candidates-1),"sorafenib derivatives")
    + metric(r.n_passing,"pass the two-target screen") + metric(r.front_size,"on the first Pareto front");
  document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach(tab => tab.setAttribute("aria-pressed", String(tab === button)));
    pages[button.dataset.view]();
  }));
  document.querySelector("#export-data").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)], {type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "sorafenib-dashboard-data.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  budgetView();
} else {
  view.textContent = "Results data could not load. Keep the dashboard files together.";
}
