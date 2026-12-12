"""The whole run: replay every policy, record trainings in MLflow, register and promote the model."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import tracking
from .config import Config
from .simulate import NAMES, POLICIES, drift_by_month, production_months, simulate
from .statistics import benjamini_hochberg

log = logging.getLogger(__name__)


def day_bootstrap(a: np.ndarray, b: np.ndarray, days: np.ndarray, draws: int, seed: int) -> dict:
    """MAE difference a - b, resampling whole days (hours within a day are not independent)."""
    codes = np.unique(days, return_inverse=True)[1]
    sums = np.bincount(codes, weights=a - b)
    counts = np.bincount(codes)
    idx = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {
        "mean": float((a - b).mean()),
        "low": float(low),
        "high": float(high),
        "p": float(min(1.0, max(p, 1 / draws))),
    }


def run(config: Config, data: pd.DataFrame) -> dict:
    tracking.setup(config)
    log.disabled = False  # MLflow's database migration reconfigures logging
    months = production_months(data, config)
    production = data[data["month"] >= months[0]]
    days = production["date"].to_numpy()
    results, outcomes = {}, {}
    for policy in POLICIES:
        log.info("policy: %s", policy)
        outcomes[policy] = out = simulate(
            data,
            config,
            policy,
            on_train=lambda p, m, model, ok: tracking.log_training(config, p, m, model, ok),
        )
        records = out["records"]
        results[policy] = {
            "name": NAMES[policy],
            "mae": float(out["errors"].mean()),
            "bias": float(out["predictions"].mean() - production["cnt"].mean()),
            "trainings": sum(r["trained"] for r in records),
            "promotions": sum(r["promoted"] for r in records),
            "worst_month_mae": max(r["mae"] for r in records),
            "records": records,
        }

    paired = []
    for policy in POLICIES:
        if policy != "monthly":
            paired.append(
                {
                    "a": policy,
                    "b": "monthly",
                    **day_bootstrap(
                        outcomes[policy]["errors"],
                        outcomes["monthly"]["errors"],
                        days,
                        config.n_bootstrap,
                        config.seed,
                    ),
                }
            )
    for row, adj in zip(paired, benjamini_hochberg([r["p"] for r in paired])):
        row["p_adjusted"] = adj

    # The model that goes to the registry comes from the policy with the lowest production error.
    serving = min((p for p in POLICIES if p != "baseline"), key=lambda p: results[p]["mae"])
    log.info("serving policy: %s", serving)

    def register(policy, month, model, promoted):
        if promoted:
            version = tracking.log_training(config, f"serving:{policy}", month, model, True, sample=data.head(50))
            tracking.promote(config, version)

    simulate(data, config, serving, on_train=register)

    windows = []
    for length in config.sensitivity_windows:
        log.info("window sensitivity: %s months", length)
        out = (
            outcomes["sliding"]
            if length == config.window_months
            else simulate(data, replace(config, window_months=length), "sliding")
        )
        windows.append(
            {
                "months": length,
                "mae": float(out["errors"].mean()),
                "bias": float(out["predictions"].mean() - production["cnt"].mean()),
            }
        )

    drifts = drift_by_month(data, config)
    never = results["never"]["records"]
    association = spearmanr(
        [max(v["psi"] for v in d["features"].values()) for d in drifts],
        [r["mae"] for r in never],
    )
    daily = production.assign(forecast=outcomes[serving]["predictions"]).groupby("date")[["cnt", "forecast"]].sum()
    payload = {
        "fingerprint": config.fingerprint(),
        "months": months,
        "serving_policy": serving,
        "hours": len(production),
        "training_rows_first": int((data["month"] < months[0]).sum()),
        "policies": results,
        "paired": paired,
        "windows": windows,
        "drift": drifts,
        "psi_months": sum(d["psi_flag"] for d in drifts),
        "ks_months": sum(d["ks_flag"] for d in drifts),
        "psi_error_spearman": {
            "rho": float(association.statistic),
            "p": float(association.pvalue),
        },
        "daily": [
            {"date": str(i.date()), "actual": int(r.cnt), "forecast": float(r.forecast)} for i, r in daily.iterrows()
        ],
        "versions": tracking.versions(config),
    }
    path = Path(config.results_dir) / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload
