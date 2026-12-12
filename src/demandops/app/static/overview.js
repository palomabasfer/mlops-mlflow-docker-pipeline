/* Results: what each retraining policy would have cost in production. */
"use strict";

const POLICY_COLOUR = { baseline: "oracle", never: "bad", monthly: "logistic", sliding: "boosting", gated: "forest", drift: "cal", performance: "accent" };

function renderOverview(root) {
  const r = App.results;
  if (!r.policies) { root.append(noResults()); return; }
  const ids = Object.keys(r.policies).sort((a, b) => r.policies[a].mae - r.policies[b].mae);
  root.append(hero(r), kpis(r, ids[0]), policySection(r, ids), windowSection(r), monthlySection(r), driftSection(r), h("section", { class: "section" }, findingsList(r.findings)));
}

function hero(r) {
  const steps = [["Train", "A gradient-boosting forecaster, one MLflow run each time"], ["Gate and register", "Versions in the model registry; `champion` is what is served"],
    ["Serve", "A FastAPI service loads the champion"], ["Monitor and retrain", "Drift and error watched; policies compared on 18 months"]];
  return h("section", { class: "hero" },
    h("div", {}, h("div", { class: "eyebrow" }, "MLOps · monitoring · retraining"),
      h("h1", {}, "When should a model ", h("span", { class: "grad" }, "be retrained?")),
      h("p", { class: "lede" }, `Hourly bike demand, replayed month by month for ${r.months.length} months. Seven policies, from never retraining to reacting to drift, each judged by the error it would have had in production.`),
      h("div", { class: "hero-actions" }, h("a", { class: "btn primary", href: "#/forecast" }, "Ask the champion"), h("a", { class: "btn", href: "#/registry" }, "Open the registry"))),
    h("div", { class: "card", style: { alignSelf: "stretch", display: "grid", alignContent: "center", gap: "12px" } },
      h("div", { class: "eyebrow" }, "The loop"),
      ...steps.map(([t, d], i) => h("div", { style: { display: "flex", gap: "12px", alignItems: "flex-start" } }, h("span", { class: "badge good num" }, i + 1), h("div", {}, h("div", { style: { fontWeight: 620 } }, t), h("div", { class: "muted", style: { fontSize: "13px" }, html: inline(d) }))))));
}

function kpis(r, best) {
  const p = r.policies;
  const cards = [["Best policy MAE", p[best].mae, 1, p[best].name, "var(--forest)"], ["Never retrained", p.never.mae, 1, "bikes per hour of error", "var(--bad)"],
    ["Months with drift alarm", r.psi_months, 0, `of ${r.months.length}, PSI over 0.2`, "var(--cal)"], ["Versions registered", r.versions.length, 0, "in the MLflow model registry", "var(--logistic)"]];
  const grid = h("div", { class: "grid cols-4", style: { marginTop: "36px" } });
  for (const [lbl, value, digits, sub, colour] of cards) {
    const out = h("div", { class: "value num" }, "–");
    grid.append(h("div", { class: "card kpi", style: { "--kpi": colour } }, h("div", { class: "label" }, lbl), out, h("div", { class: "sub" }, sub)));
    countUp(out, value, digits, "", 900);
  }
  return grid;
}

function policySection(r, ids) {
  const max = Math.max(...ids.map((i) => r.policies[i].mae)) * 1.05;
  const rows = ids.map((i) => { const v = r.policies[i]; return { label: v.name, sub: i === "baseline" ? "no training" : `${v.trainings} trainings · ${v.promotions} promoted`, value: v.mae, text: v.mae.toFixed(1), color: hex(POLICY_COLOUR[i]) }; });
  const paired = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["vs monthly retraining", "MAE difference", "95% interval"].map((t, i) => h("th", { class: i ? "num" : "" }, t)))),
    h("tbody", {}, r.paired.map((x) => h("tr", {}, h("td", {}, r.policies[x.a].name), h("td", { class: "num " + (x.p_adjusted < 0.05 ? "sig" : "insig") }, signed(x.mean, 1)), h("td", { class: "num" }, `${signed(x.low, 1)} to ${signed(x.high, 1)}`)))));
  return h("section", { class: "section" }, sectionHead("Which policy costs least?", "Mean absolute error in bikes per hour across every production hour. Intervals resample whole days."),
    h("div", { class: "two" }, h("div", { class: "card" }, h("p", { class: "sub-title" }, "Production MAE (lower is better)"), barRows(rows, { min: 0, max })),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Paired differences"), paired, h("p", { class: "note" }, "Red: significant after correcting for six comparisons."))));
}

function monthAxis(months) {
  return { domain: [0, months.length - 1], ticks: months.map((_, i) => i).filter((i) => i % 3 === 0), format: (i) => months[Math.round(i)], label: "production month" };
}

function monthlySection(r) {
  const ids = Object.keys(r.policies);
  const series = ids.map((i) => ({ id: i, name: r.policies[i].name, color: hex(POLICY_COLOUR[i]), points: r.policies[i].records.map((x, k) => ({ x: k, y: x.mae })) }));
  const top = Math.ceil(Math.max(...ids.flatMap((i) => r.policies[i].records.map((x) => x.mae))) / 20) * 20;
  const chart = h("div");
  lineChart(chart, { series, height: 340, hidden: ["sliding", "gated"], label: "Monthly error by policy", x: monthAxis(r.months),
    y: { domain: [0, top], ticks: Array.from({ length: top / 20 + 1 }, (_, i) => i * 20), label: "MAE (bikes per hour)", tooltipFormat: (v) => v.toFixed(1) }, tooltipTitle: (x) => r.months[Math.round(x)] });
  return h("section", { class: "section" }, sectionHead("Error month by month", "Click a name in the legend to show or hide a policy."), h("div", { class: "card" }, chart));
}

function driftSection(r) {
  const features = [["temp", "Temperature", "bad"], ["hum", "Humidity", "logistic"], ["windspeed", "Wind", "forest"], ["weathersit", "Weather type", "oracle"]];
  const series = features.map(([k, name, c]) => ({ id: k, name, color: hex(c), points: r.drift.map((d, i) => ({ x: i, y: d.features[k].psi })) }));
  const top = Math.ceil(Math.max(...r.drift.flatMap((d) => features.map(([k]) => d.features[k].psi))) * 2) / 2 || 1;
  series.push({ id: "t", name: "Alarm threshold 0.2", color: hex("text"), dash: "5 4", points: r.drift.map((_, i) => ({ x: i, y: 0.2 })) });
  const chart = h("div");
  lineChart(chart, { series, height: 280, label: "Population stability index by month", x: monthAxis(r.months),
    y: { domain: [0, top], ticks: [0, 0.25, 0.5, 0.75, 1].map((t) => +(t * top).toFixed(2)), label: "PSI vs first training data", tooltipFormat: (v) => v.toFixed(2) }, tooltipTitle: (x) => r.months[Math.round(x)] });
  return h("section", { class: "section" }, sectionHead("Data drift", "How far each month's weather is from the data the first model learned. Weather drifts with the seasons whether or not the model is wrong."), h("div", { class: "card" }, chart));
}

function windowSection(r) {
  const all = r.policies.monthly;
  const rows = [...r.windows.map((w) => ({ label: `Last ${w.months} months`, value: w.mae, bias: w.bias, color: hex("boosting") })), { label: "All history", value: all.mae, bias: all.bias, color: hex("logistic") }];
  const max = Math.max(...rows.map((x) => x.value)) * 1.05;
  return h("section", { class: "section" }, sectionHead("How much history to keep", "Retraining every month in every case: only the training window changes. Bias is mean forecast minus mean demand."),
    h("div", { class: "card" }, barRows(rows.map((x) => ({ label: x.label, sub: `bias ${signed(x.bias, 0)} bikes`, value: x.value, text: x.value.toFixed(1), color: x.color })), { min: 0, max })));
}
