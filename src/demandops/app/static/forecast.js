/* Forecast: ask the champion model for a day. */
"use strict";

const WEATHER_NAMES = { 1: "Clear or few clouds", 2: "Mist or cloudy", 3: "Light rain or snow", 4: "Heavy rain or snow" };

function renderForecast(root) {
  const v = { day: "2012-07-16", weather: 1, temperature: 24, humidity: 55, wind: 12, holiday: false };
  const out = h("div", { class: "card", "aria-live": "polite" });
  let ticket = 0;
  const update = debounce(async () => {
    const mine = ++ticket;
    try {
      const r = await api("/api/predict", v);
      if (mine !== ticket) return;
      const chart = h("div");
      const top = Math.ceil(Math.max(...r.hours) / 100) * 100 || 100;
      out.replaceChildren(h("div", { class: "eyebrow" }, `Champion model v${r.version}`), h("div", { class: "bigp num" }, Math.round(r.total).toLocaleString("en")),
        h("p", { class: "muted" }, `rentals expected on ${v.day}; busiest hour ${r.peak_hour}:00`), chart);
      lineChart(chart, { series: [{ id: "h", name: "Forecast rentals", color: hex("accent"), points: r.hours.map((y, x) => ({ x, y })) }], marker: true, height: 270, label: "Forecast by hour",
        x: { domain: [0, 23], ticks: [0, 4, 8, 12, 16, 20], format: (h) => h + ":00", label: "hour" }, y: { domain: [0, top], ticks: [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * top)), label: "rentals", tooltipFormat: (y) => Math.round(y) }, tooltipTitle: (x) => Math.round(x) + ":00" });
    } catch (error) { if (mine === ticket) out.replaceChildren(h("p", { class: "err" }, error.message)); }
  }, 250);
  const field = (label, input) => h("div", { class: "field" }, h("label", {}, label), input);
  const number = (key, min, max) => h("input", { type: "number", min, max, step: 1, value: v[key], oninput: (e) => { if (e.target.value !== "") { v[key] = +e.target.value; update(); } } });
  const form = h("div", { class: "card form" }, h("div", { class: "fields" },
    field("Date", h("input", { type: "text", class: "field", value: v.day, onchange: (e) => { v.day = e.target.value.trim(); update(); } })),
    field("Weather", h("select", { onchange: (e) => { v.weather = +e.target.value; update(); } }, Object.entries(WEATHER_NAMES).map(([k, n]) => h("option", { value: k }, n)))),
    field("Temperature (°C)", number("temperature", -8, 39)), field("Humidity (%)", number("humidity", 0, 100)), field("Wind (km/h)", number("wind", 0, 67)),
    field("Public holiday", h("select", { onchange: (e) => { v.holiday = e.target.value === "yes"; update(); } }, ["no", "yes"].map((x) => h("option", { value: x }, x))))),
    h("p", { class: "note" }, "The same day of weather is applied to all 24 hours. The model has no year input, so it cannot extrapolate growth."));
  root.append(sectionHead("Forecast a day", "A live call to the model that holds the champion alias in the registry."), h("div", { class: "two" }, form, out));
  update();
}
