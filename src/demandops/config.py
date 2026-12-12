"""Settings. Strict: unknown keys in the YAML file are errors."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    data_path: str = "data/raw/hour.csv"
    results_dir: str = "results"
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "bike-demand"
    model_name: str = "bike-demand"
    seed: int = 0

    first_production_month: str = "2011-07"  # everything before trains the first model
    max_iter: int = 300
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    holdout_days: int = 14  # end of each training window, to measure a reference error
    psi_threshold: float = 0.2
    performance_ratio: float = 1.25  # retrain when last month's MAE exceeds reference × this
    window_months: int = 6  # for the sliding-window policy
    sensitivity_windows: tuple = (3, 6, 9, 12)  # other window lengths, reported as a check
    baseline_weeks: int = 4
    n_bootstrap: int = 2000

    def fingerprint(self) -> str:
        payload = dataclasses.asdict(self)
        for key in ("data_path", "results_dir", "tracking_uri"):
            payload.pop(key)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return Config(**values)
