"""UCI Bike Sharing (hourly rentals in Washington D.C., 2011-2012): download, check, load."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
CSV_SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"

# The year column is left out on purpose: a model in production cannot know how much the service
# will have grown. `casual` and `registered` add up to the target, so they are never features.
FEATURES = [
    "season",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]
WEATHER = [
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]  # monitored for data drift
TARGET = "cnt"


def download(path: str | Path) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.write_bytes(archive.read("hour.csv"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != CSV_SHA256:
        raise RuntimeError(f"Checksum mismatch for {path}; delete it and download again.")
    return path


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the schema and ranges, sort by time and add `date` and `month` columns."""
    missing = set(FEATURES + [TARGET, "dteday"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    d = frame.copy()
    d["date"] = pd.to_datetime(d["dteday"])
    if d[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values in features or target.")
    if not d["hr"].between(0, 23).all() or (d[TARGET] < 0).any():
        raise ValueError("Values out of range (hr must be 0-23, demand cannot be negative).")
    d["month"] = d["date"].dt.strftime("%Y-%m")
    return d.sort_values(["date", "hr"]).reset_index(drop=True)


def load(path: str | Path) -> pd.DataFrame:
    return prepare(pd.read_csv(path))


def toy(days: int = 420, seed: int = 0) -> pd.DataFrame:
    """Invented hourly demand with a daily cycle and growth, for tests and the smoke run only."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2011-01-01", periods=days, freq="D").repeat(24)
    hr = np.tile(np.arange(24), days)
    t = np.arange(len(hr)) / len(hr)
    temp = np.clip(
        0.5 - 0.3 * np.cos(2 * np.pi * dates.dayofyear / 365) + rng.normal(0, 0.05, len(hr)),
        0,
        1,
    )
    rate = (20 + 150 * np.exp(-((hr - 8) ** 2) / 6) + 180 * np.exp(-((hr - 17) ** 2) / 8)) * (0.5 + temp) * (1 + t)
    frame = pd.DataFrame(
        {
            "dteday": dates.strftime("%Y-%m-%d"),
            "season": (dates.month % 12) // 3 + 1,
            "mnth": dates.month,
            "hr": hr,
            "holiday": 0,
            "weekday": dates.dayofweek,
            "workingday": (dates.dayofweek < 5).astype(int),
            "weathersit": rng.choice([1, 2, 3], len(hr), p=[0.65, 0.27, 0.08]),
            "temp": temp,
            "atemp": temp,
            "hum": rng.uniform(0.3, 0.9, len(hr)),
            "windspeed": rng.uniform(0, 0.5, len(hr)),
            "cnt": rng.poisson(rate),
        }
    )
    return prepare(frame)
