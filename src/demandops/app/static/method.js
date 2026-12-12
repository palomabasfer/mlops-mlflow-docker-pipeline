/* Method: what was done, and what it cannot say. */
"use strict";

function renderMethod(root) {
  const card = (t, items) => h("div", { class: "card" }, h("h3", {}, t), h("ul", { class: "findings" }, items.map((x) => h("li", { html: inline(x) }))));
  root.append(sectionHead("Method and limits", "Everything on these pages is produced by `make data pipeline report`."),
    h("div", { class: "two" },
      card("Replaying production", [
        "**Data**: UCI Bike Sharing, hourly rentals in Washington D.C., 2011 and 2012. The first model learns January to June 2011.",
        "**No peeking**: at the start of each month a policy sees only earlier months, may train, and then forecasts that month.",
        "**Model**: histogram gradient boosting with a Poisson loss on calendar and weather. The year is not a feature.",
      ]),
      card("Policies and monitoring", [
        "**Schedules**: never; monthly on all history; monthly on the last six months.",
        "**Gate**: a challenger replaces the champion only if it beats it on last month.",
        "**Triggers**: population stability index above 0.2 on any weather variable, or last month's error 25% above the champion's own reference error.",
        "**Tracking**: every training is an MLflow run; promoted versions of the best policy are registered and aliased `champion`.",
      ])),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("h3", {}, "What this cannot tell you"), h("ul", { class: "findings" }, [
      "One city and one 18-month replay: the ranking of policies depends on how this series happens to drift.",
      "The serving policy is picked with hindsight from the same replay.",
      "Weather is observed, not forecast: real day-ahead errors would be larger.",
      "Labels arrive at once here; in practice they are delayed, which hurts error-triggered retraining.",
    ].map((x) => h("li", { html: inline(x) })))));
}
