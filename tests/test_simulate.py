from dataclasses import replace

import numpy as np

from demandops.pipeline import day_bootstrap
from demandops.simulate import production_months, simulate


def test_forecasts_do_not_depend_on_the_future(data, config):
    months = production_months(data, config)
    changed = data.copy()
    changed.loc[changed["month"] > months[0], "cnt"] = 9999
    a, b = simulate(data, config, "monthly"), simulate(changed, config, "monthly")
    first = int((data["month"] == months[0]).sum())
    np.testing.assert_allclose(a["predictions"][:first], b["predictions"][:first])


def test_training_counts(data, config):
    n = len(production_months(data, config))
    assert sum(r["trained"] for r in simulate(data, config, "never")["records"]) == 1
    assert sum(r["trained"] for r in simulate(data, config, "monthly")["records"]) == n
    assert not any(r["trained"] for r in simulate(data, config, "baseline")["records"])


def test_triggers_respect_their_thresholds(data, config):
    for policy, field in (("drift", "psi_threshold"), ("performance", "performance_ratio")):
        quiet = simulate(data, replace(config, **{field: 1e9}), policy)
        assert sum(r["trained"] for r in quiet["records"]) == 1
        eager = simulate(data, replace(config, **{field: 0.0}), policy)
        assert all(r["promoted"] for r in eager["records"])


def test_gate_only_promotes_winners(data, config):
    seen = []
    simulate(data, config, "gated", on_train=lambda p, m, model, ok: seen.append(ok))
    out = simulate(data, config, "gated")
    assert sum(seen) == sum(r["promoted"] for r in out["records"])


def test_day_bootstrap_detects_a_constant_gap():
    days = np.repeat(np.arange(40), 24)
    a = np.random.default_rng(0).random(len(days))
    result = day_bootstrap(a + 1, a, days, 200, 0)
    assert result["mean"] == 1 and result["low"] == result["high"] == 1 and result["p"] < 0.05
