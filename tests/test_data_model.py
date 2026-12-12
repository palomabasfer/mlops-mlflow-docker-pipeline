import numpy as np
import pandas as pd
import pytest

from demandops.config import Config, load_config
from demandops.data import FEATURES, prepare
from demandops.model import drift, psi, seasonal_baseline, train


def test_no_leaking_or_unknowable_features():
    assert not {"casual", "registered", "cnt", "yr", "instant"} & set(FEATURES)


def test_prepare_rejects_bad_input(data):
    raw = data.drop(columns=["date", "month"])
    with pytest.raises(ValueError, match="Missing columns"):
        prepare(raw.drop(columns=["temp"]))
    with pytest.raises(ValueError, match="range"):
        prepare(raw.assign(cnt=-1))


def test_prepare_sorts_by_time(data):
    shuffled = prepare(data.drop(columns=["date", "month"]).sample(frac=1, random_state=1))
    assert shuffled["date"].is_monotonic_increasing and shuffled["hr"].head(24).tolist() == list(range(24))


def test_psi_is_zero_for_same_data_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, a) == pytest.approx(0)
    assert psi(a, a + 2) > 0.2
    categories = pd.Series([1] * 90 + [2] * 10)
    assert psi(categories, pd.Series([2] * 100)) > 0.2


def test_drift_reports_every_weather_variable(data):
    report = drift(data.head(500), data.tail(500))
    assert set(report) == {"weathersit", "temp", "atemp", "hum", "windspeed"}


def test_model_learns_and_predicts_non_negative(data):
    model = train(data, Config(max_iter=40))
    forecast = model.predict(data.tail(48))
    assert (forecast >= 0).all() and model.reference_mae < data["cnt"].mean() / 2
    assert model.last_date == str(data["date"].max().date())


def test_seasonal_baseline_uses_same_weekday_and_hour(data):
    history, batch = data.iloc[:-24], data.iloc[-24:]
    recent = history[history["date"] > history["date"].max() - pd.Timedelta(weeks=4)]
    expected = recent[(recent["weekday"] == batch["weekday"].iloc[0]) & (recent["hr"] == 8)]["cnt"].mean()
    assert seasonal_baseline(history, batch, 4)[8] == pytest.approx(expected)


def test_unknown_config_key_is_an_error(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seeed: 1\n")
    with pytest.raises(ValueError, match="seeed"):
        load_config(path)
