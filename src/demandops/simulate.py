"""Replay production month by month under different retraining policies.

At the start of month m a policy sees everything up to the end of month m-1, may train, and then
its champion model forecasts month m. Nothing from month m is visible before it is forecast."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .config import Config
from .data import TARGET
from .model import Trained, drift, seasonal_baseline, train

POLICIES = ["baseline", "never", "monthly", "sliding", "gated", "drift", "performance"]
NAMES = {
    "baseline": "No model (same hour, last weeks)",
    "never": "Train once, never again",
    "monthly": "Retrain every month",
    "sliding": "Retrain monthly, recent window",
    "gated": "Champion / challenger gate",
    "drift": "Retrain on data drift",
    "performance": "Retrain on error increase",
}


def production_months(data: pd.DataFrame, config: Config) -> list[str]:
    return [m for m in sorted(data["month"].unique()) if m >= config.first_production_month]


def mae(model: Trained, frame: pd.DataFrame) -> float:
    return float(np.abs(model.predict(frame) - frame[TARGET]).mean())


def simulate(
    data: pd.DataFrame,
    config: Config,
    policy: str,
    on_train: Callable[[str, str, Trained, bool], None] | None = None,
) -> dict:
    """Monthly records and the absolute error of every production hour."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    months = production_months(data, config)
    champion = None
    if policy != "baseline":
        champion = train(data[data["month"] < months[0]], config)
        if on_train:
            on_train(policy, months[0], champion, True)
    records, errors, predictions = [], [], []
    for i, month in enumerate(months):
        history = data[data["month"] < month]
        batch = data[data["month"] == month]
        trained = promoted = False
        reason = "initial model" if i == 0 else ""
        last = history[history["month"] == history["month"].max()]
        score = psi_max = None
        if champion is not None:
            report = drift(champion.reference, last)
            psi_max = max(v["psi"] for v in report.values())
            score = mae(champion, last)
        if i and policy != "baseline" and policy != "never":
            candidate = None
            if policy == "monthly":
                candidate, reason = train(history, config), "schedule"
            elif policy == "sliding":
                recent = sorted(history["month"].unique())[-config.window_months :]
                candidate, reason = (
                    train(history[history["month"].isin(recent)], config),
                    "schedule",
                )
            elif policy == "gated":
                challenger = train(history[history["month"] < last["month"].iloc[0]], config)
                trained = True
                better = mae(challenger, last) < score
                if on_train:
                    on_train(policy, month, challenger, better)
                if better:
                    champion, promoted, reason = (
                        challenger,
                        True,
                        "challenger won on last month",
                    )
            elif policy == "drift" and psi_max > config.psi_threshold:
                candidate, reason = train(history, config), f"PSI {psi_max:.2f}"
            elif policy == "performance" and score > config.performance_ratio * champion.reference_mae:
                candidate = train(history, config)
                reason = f"MAE {score:.0f} vs reference {champion.reference_mae:.0f}"
            if candidate is not None:
                champion, trained, promoted = candidate, True, True
                if on_train:
                    on_train(policy, month, candidate, True)
        if policy == "baseline":
            forecast = seasonal_baseline(history, batch, config.baseline_weeks)
        else:
            forecast = champion.predict(batch)
        error = np.abs(forecast - batch[TARGET].to_numpy())
        errors.append(error)
        predictions.append(forecast)
        records.append(
            {
                "month": month,
                "mae": float(error.mean()),
                "demand": float(batch[TARGET].mean()),
                "bias": float((forecast - batch[TARGET]).mean()),
                "trained": trained or (i == 0 and champion is not None),
                "promoted": promoted or (i == 0 and champion is not None),
                "reason": reason,
                "psi_max": psi_max,
                "last_month_mae": score,
            }
        )
    return {
        "policy": policy,
        "records": records,
        "errors": np.concatenate(errors),
        "predictions": np.concatenate(predictions),
        "champion": champion,
    }


def drift_by_month(data: pd.DataFrame, config: Config) -> list[dict]:
    """Drift of each production month against the data of the first model."""
    months = production_months(data, config)
    reference = data[data["month"] < months[0]]
    out = []
    for month in months:
        report = drift(reference, data[data["month"] == month])
        out.append(
            {
                "month": month,
                "features": report,
                "psi_flag": any(v["psi"] > config.psi_threshold for v in report.values()),
                "ks_flag": any(v["ks_p"] < 0.05 for v in report.values()),
            }
        )
    return out
