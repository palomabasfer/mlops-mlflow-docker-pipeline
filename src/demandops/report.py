"""Turn results/results.json into tables, figures, generated findings and the README results block."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Config
from .simulate import NAMES, POLICIES

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
COLOUR = {
    "baseline": "#94a3b8",
    "never": "#dc2626",
    "monthly": "#2563eb",
    "sliding": "#7c3aed",
    "gated": "#059669",
    "drift": "#d97706",
    "performance": "#0891b2",
}


def policy_table(r):
    rows = [
        "| Policy | Production MAE (bikes per hour) | Worst month | Models trained | Models promoted |",
        "|---|---|---|---|---|",
    ]
    for p, v in sorted(r["policies"].items(), key=lambda kv: kv[1]["mae"]):
        rows.append(
            f"| {v['name']} | {v['mae']:.1f} | {v['worst_month_mae']:.0f} | {v['trainings']} | {v['promotions']} |"
        )
    return "\n".join(rows)


def paired_table(r):
    rows = ["| Compared with retraining every month | MAE difference (95% CI) | p (BH-adjusted) |", "|---|---|---|"]
    for p in r["paired"]:
        verdict = "significant" if p["p_adjusted"] < 0.05 else "not significant"
        rows.append(
            f"| {NAMES[p['a']]} | {p['mean']:+.1f} ({p['low']:+.1f}, {p['high']:+.1f}) | {p['p_adjusted']:.3f} ({verdict}) |"
        )
    return "\n".join(rows)


def findings(r):
    p, paired = r["policies"], {x["a"]: x for x in r["paired"]}
    best = min(p, key=lambda k: p[k]["mae"])
    n = len(r["months"])

    def against(key):
        x = paired[key]
        verdict = "significant" if x["p_adjusted"] < 0.05 else "not significant"
        return f"{x['mean']:+.1f} bikes (95% CI {x['low']:+.1f} to {x['high']:+.1f}; {verdict})"

    out = [
        f"**Retraining matters**: a model trained once has a production error of {p['never']['mae']:.1f} bikes per hour over {n} months; retraining every month gives {p['monthly']['mae']:.1f}. Never retraining against monthly: {against('never')}.",
    ]
    if best != "monthly":
        out.append(
            f"**Lowest error**: {p[best]['name'].lower()} with {p[best]['mae']:.1f} bikes; against monthly retraining {against(best)}."
        )
    if r.get("windows") and p["monthly"]["mae"] - p["sliding"]["mae"] > abs(p["never"]["mae"] - p["monthly"]["mae"]):
        w = ", ".join(f"{x['months']} months {x['mae']:.1f}" for x in r["windows"])
        side = lambda b: f"{abs(b):.0f} bikes per hour {'below' if b < 0 else 'above'} demand"
        out.append(
            f"**What you train on matters more than when**: monthly retraining on all history forecasts on average {side(p['monthly']['bias'])}, "
            f"against {side(p['sliding']['bias'])} with a recent window. Error by window length: {w}; all history {p['monthly']['mae']:.1f}. "
            "The service was growing, and older data holds the model back."
        )
    out.append(
        f"**Without a model**: averaging the same hour over recent weeks gives {p['baseline']['mae']:.1f} bikes; the frozen model gives {p['never']['mae']:.1f}."
    )
    out.append(
        f"**Data drift is a noisy alarm here**: weather shifts with the season, so a PSI above the threshold fires in {r['psi_months']} of {n} months and a Kolmogorov-Smirnov test at 5% in {r['ks_months']} of {n}. "
        f"Retraining on drift trained {p['drift']['trainings']} times and has MAE {p['drift']['mae']:.1f}."
        + (
            " The alarm never stays quiet, so this is just monthly retraining."
            if p["drift"]["trainings"] == p["monthly"]["trainings"]
            else ""
        )
    )
    rho = r["psi_error_spearman"]
    link = "no clear link" if rho["p"] >= 0.05 else ("a positive link" if rho["rho"] > 0 else "a negative link")
    out.append(
        f"**Does drift predict error?** Across months, the frozen model's error and the largest PSI have Spearman {rho['rho']:+.2f} (p = {rho['p']:.2f}): {link}."
    )
    out.append(
        f"**Reacting to error instead** trained {p['performance']['trainings']} times (MAE {p['performance']['mae']:.1f}); the champion/challenger gate trained {p['gated']['trainings']} and promoted {p['gated']['promotions']} (MAE {p['gated']['mae']:.1f})."
    )
    return out


def figures(r, out: Path):
    months = r["months"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for key in POLICIES:
        v = r["policies"][key]
        top.plot(months, [x["mae"] for x in v["records"]], marker="o", ms=3, lw=1.4, color=COLOUR[key], label=v["name"])
    top.set(ylabel="MAE (bikes per hour)", title="Production error by month and retraining policy")
    top.legend(fontsize=8, frameon=False, ncol=2)
    for feature, colour in (
        ("temp", "#dc2626"),
        ("hum", "#2563eb"),
        ("windspeed", "#059669"),
        ("weathersit", "#64748b"),
    ):
        bottom.plot(months, [d["features"][feature]["psi"] for d in r["drift"]], color=colour, lw=1.3, label=feature)
    bottom.axhline(0.2, color="#0f172a", ls="--", lw=1)
    bottom.set(ylabel="PSI vs first training data", title="Data drift")
    bottom.legend(fontsize=8, frameon=False, ncol=4)
    plt.setp(bottom.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    for ax in (top, bottom):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "policies.png", dpi=140)
    plt.close(fig)


def build_report(config: Config, readme: str | Path | None = "README.md") -> dict:
    out = Path(config.results_dir)
    source = out / "results.json"
    if not source.exists():
        return {}
    r = json.loads(source.read_text())
    r["findings"] = findings(r)
    figures(r, out)
    block = "\n".join(
        [
            *[f"- {x}" for x in r["findings"]],
            "",
            (
                f"{len(r['months'])} months of production ({r['months'][0]} to {r['months'][-1]}, {r['hours']:,} hours); the first model is trained on the {r['training_rows_first']:,} hours before. "
                "Intervals resample whole days."
            ),
            "",
            policy_table(r),
            "",
            "Paired differences, Benjamini–Hochberg correction:",
            "",
            paired_table(r),
            "",
            "![error by month and drift](results/policies.png)",
            "",
            f"Serving policy (lowest error): **{r['policies'][r['serving_policy']]['name']}**; {len(r['versions'])} versions in the MLflow registry, the last one aliased `champion`.",
            "",
        ]
    )
    (out / "tables.md").write_text(block)
    source.write_text(json.dumps(r))
    if readme and Path(readme).exists():
        text = Path(readme).read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            Path(readme).write_text(f"{head}{START}\n{block}\n{END}{tail}")
    return r
