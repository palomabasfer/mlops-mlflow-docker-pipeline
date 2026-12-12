"""What the app does, independent of HTTP: serve the champion model and show the pipeline's results."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from .. import tracking
from ..config import Config
from ..data import FEATURES


class AppError(ValueError):
    """A problem the user can fix: shown as a message, not a crash."""


def season_of(day: date) -> int:
    """The dataset's seasons: 1 winter, 2 spring, 3 summer, 4 autumn."""
    key = (day.month, day.day)
    return 2 if (3, 21) <= key < (6, 21) else 3 if (6, 21) <= key < (9, 23) else 4 if (9, 23) <= key < (12, 21) else 1


def rows_for_day(
    day: date, weather: int, temperature: float, humidity: float, wind: float, holiday: bool
) -> pd.DataFrame:
    """24 rows in the dataset's units (temperatures in °C, humidity in %, wind in km/h come in)."""
    weekday = (day.weekday() + 1) % 7  # dataset: 0 = Sunday
    feels = temperature
    base = {
        "season": season_of(day),
        "mnth": day.month,
        "holiday": int(holiday),
        "weekday": weekday,
        "workingday": int(not holiday and weekday not in (0, 6)),
        "weathersit": weather,
        "temp": (temperature + 8) / 47,
        "atemp": (feels + 16) / 66,
        "hum": humidity / 100,
        "windspeed": wind / 67,
    }
    return pd.DataFrame([{**base, "hr": h} for h in range(24)])[FEATURES]


class AppService:
    def __init__(self, config: Config, root: Path, factory=None):
        root = Path(root).resolve()
        uri = os.environ.get("MLFLOW_TRACKING_URI") or config.tracking_uri.replace("sqlite:///", f"sqlite:///{root}/")
        self.config = replace(config, results_dir=str(root / config.results_dir), tracking_uri=uri)
        self.factory = factory or tracking.load_champion
        self._champion = None

    def champion(self):
        if self._champion is None:
            try:
                self._champion = self.factory(self.config)
            except Exception as error:  # MLflow raises many kinds: no registry, no alias, server down
                raise AppError("No champion model in the registry yet: run `make pipeline` first.") from error
        return self._champion

    def reload(self) -> dict:
        self._champion = None
        return self.model_info()

    def model_info(self) -> dict:
        _, version = self.champion()
        return {"name": self.config.model_name, "version": int(version.version), "alias": tracking.ALIAS}

    def results(self) -> dict:
        path = Path(self.config.results_dir) / "results.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def forecast(
        self, day: str, weather: int, temperature: float, humidity: float, wind: float, holiday: bool = False
    ) -> dict:
        try:
            when = date.fromisoformat(day)
        except ValueError as error:
            raise AppError("The date must look like 2012-07-15.") from error
        if weather not in (1, 2, 3, 4):
            raise AppError("Weather is 1 (clear), 2 (mist), 3 (light rain or snow) or 4 (heavy rain).")
        if not -8 <= temperature <= 39 or not 0 <= humidity <= 100 or not 0 <= wind <= 67:
            raise AppError("Temperature -8 to 39 °C, humidity 0 to 100 %, wind 0 to 67 km/h.")
        if not date(2011, 1, 1) <= when <= date(2013, 12, 31):
            raise AppError("The model knows 2011-2012: choose a date between 2011 and 2013.")
        model, version = self.champion()
        values = model.predict(rows_for_day(when, weather, temperature, humidity, wind, holiday))
        return {
            "hours": [float(v) for v in values],
            "total": float(values.sum()),
            "peak_hour": int(values.argmax()),
            "version": int(version.version),
        }
