"""The forecaster (gradient boosting with a Poisson loss), a no-ML baseline, and drift measures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .config import Config
from .data import FEATURES, TARGET, WEATHER


def new_model(config: Config) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.max_leaf_nodes,
        early_stopping=False,
        random_state=config.seed,
    )


@dataclass
class Trained:
    estimator: HistGradientBoostingRegressor
    reference_mae: float  # error on the last days of its own training window
    reference: pd.DataFrame  # the weather it was trained on, for drift monitoring
    rows: int
    last_date: str

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(frame[FEATURES])


def train(data: pd.DataFrame, config: Config) -> Trained:
    """Measure a reference error on the final `holdout_days`, then refit on the whole window."""
    cut = data["date"].max() - pd.Timedelta(days=config.holdout_days - 1)
    early, late = data[data["date"] < cut], data[data["date"] >= cut]
    # On a few thousand rows one thread is faster than many, and results do not depend on the machine.
    with threadpool_limits(1, user_api="openmp"):
        probe = new_model(config).fit(early[FEATURES], early[TARGET])
        reference_mae = float(np.abs(probe.predict(late[FEATURES]) - late[TARGET]).mean())
        estimator = new_model(config).fit(data[FEATURES], data[TARGET])
    return Trained(
        estimator,
        reference_mae,
        data[WEATHER].copy(),
        len(data),
        str(data["date"].max().date()),
    )


def seasonal_baseline(history: pd.DataFrame, batch: pd.DataFrame, weeks: int) -> np.ndarray:
    """No model: the mean demand at the same weekday and hour over the last few weeks."""
    recent = history[history["date"] > history["date"].max() - pd.Timedelta(weeks=weeks)]
    table = recent.groupby(["weekday", "hr"])[TARGET].mean()
    keys = pd.MultiIndex.from_frame(batch[["weekday", "hr"]])
    return table.reindex(keys).fillna(recent[TARGET].mean()).to_numpy()


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index. Above 0.2 is the usual rule of thumb for a real shift."""
    values = np.unique(reference)
    if len(values) <= bins:
        edges = (values[:-1] + values[1:]) / 2
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    p = np.bincount(np.searchsorted(edges, reference), minlength=len(edges) + 1) / len(reference)
    q = np.bincount(np.searchsorted(edges, current), minlength=len(edges) + 1) / len(current)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(((q - p) * np.log(q / p)).sum())


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Per weather feature: PSI and the Kolmogorov-Smirnov p-value."""
    return {
        c: {
            "psi": psi(reference[c], current[c]),
            "ks_p": float(ks_2samp(reference[c], current[c]).pvalue),
        }
        for c in WEATHER
    }
