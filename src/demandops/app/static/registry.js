/* Registry: the versions MLflow holds, and which one is served. */
"use strict";

function renderRegistry(root) {
  const r = App.results;
  if (!r.versions) { root.append(noResults()); return; }
  const table = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["Version", "Promoted for", "Trained through", "Rows", "Reference MAE", "MLflow run"].map((t, i) => h("th", { class: i > 2 && i < 5 ? "num" : "" }, t)))),
    h("tbody", {}, [...r.versions].reverse().map((v) => h("tr", {}, h("td", {}, "v" + v.version, v.champion ? h("span", { class: "badge good", style: { marginLeft: "8px" } }, "champion") : ""), h("td", {}, v.month), h("td", {}, v.trained_through), h("td", { class: "num" }, v.rows.toLocaleString("en")), h("td", { class: "num" }, v.reference_mae.toFixed(1)), h("td", {}, h("code", {}, v.run_id.slice(0, 8)))))));
  const daily = r.daily, top = Math.ceil(Math.max(...daily.map((d) => Math.max(d.actual, d.forecast))) / 2000) * 2000;
  const chart = h("div");
  lineChart(chart, { series: [{ id: "a", name: "Actual rentals", color: hex("text"), width: 1.2, points: daily.map((d, i) => ({ x: i, y: d.actual })) }, { id: "f", name: "Forecast by the served policy", color: hex("accent"), width: 1.4, points: daily.map((d, i) => ({ x: i, y: d.forecast })) }],
    height: 300, label: "Daily rentals and forecast", x: { domain: [0, daily.length - 1], ticks: daily.map((_, i) => i).filter((i) => i % 91 === 0), format: (i) => daily[Math.round(i)].date.slice(0, 7), label: "date" },
    y: { domain: [0, top], ticks: [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * top)), format: (v) => compact(v), tooltipFormat: (v) => Math.round(v).toLocaleString("en"), label: "rentals per day" }, tooltipTitle: (x) => daily[Math.round(x)].date });
  root.append(sectionHead("Model registry", `Versions of the model promoted by the serving policy (${r.policies[r.serving_policy].name.toLowerCase()}). The API serves whichever version carries the champion alias.`),
    h("div", { class: "card", style: { overflowX: "auto" } }, table),
    h("section", { class: "section" }, sectionHead("What production looked like", "Daily totals: what happened, and what the model in service that month had forecast."), h("div", { class: "card" }, chart)));
}
