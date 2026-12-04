"""DM tests, interval coverage and cost sensitivity on the saved development grid (spec 015)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis.comparison import run_grid, save_grid
from src.analysis.errors import AnalysisModeError
from src.analysis.settings import load_analysis_settings
from src.analysis.significance import (_break_even, break_even_table, cost_sensitivity_table, coverage_table,
                                       dev_results, dm_table, load_significance_settings)
from src.data.errors import ConfigError
from src.strategy.settings import load_backtest_settings
from tests.analysis._helpers import set_mode


@pytest.fixture
def saved(tiny, fetcher):
    run = run_grid(load_analysis_settings(), fetcher=fetcher)
    save_grid(run)
    return run


@pytest.fixture
def results(saved):
    res, _ = dev_results(load_analysis_settings())
    return res


@pytest.fixture
def sig():
    return load_significance_settings()


def test_settings_load_and_validate(sig, tmp_config_dir):
    assert sig.alpha == 0.05 and sig.loss == "squared" and sig.alternative == "less"
    assert sig.costs_per_side[0] == 0.0 and list(sig.costs_per_side) == sorted(sig.costs_per_side)
    tmp_config_dir.set("significance.yaml", "cost_sensitivity.costs_per_side", [0.01, 0.0])
    with pytest.raises(ConfigError, match="costs_per_side"):
        load_significance_settings()


def test_dm_rows_cover_every_model_and_both_benchmarks(results, sig):
    t = dm_table(results, sig)
    models = {m for (m, _, _) in results if m != "naive"}
    assert set(t["model"]) == models
    assert set(t.loc[t["benchmark"] == "zero", "target"]) <= {"log_return"}
    naive_rows = t[t["benchmark"] == "naive"]
    assert len(naive_rows) == sum(1 for (m, _, _) in results if m != "naive")
    if (t["target"] == "log_return").any():
        assert "zero" in set(t["benchmark"])
    # rmse_ratio and the significance flag follow from the other columns
    assert np.allclose(t["rmse_ratio"], t["rmse_model"] / t["rmse_benchmark"])
    assert (t["significant"] == (t["p_value"] < sig.alpha)).all()


def test_zero_benchmark_error_is_the_realised_return(results, sig):
    t = dm_table(results, sig).set_index(["model", "target", "horizon", "benchmark"])
    (model, target, h), res = next((k, v) for k, v in results.items() if k[0] != "naive" and k[1] == "log_return")
    rec = res.records[res.records["scored"].astype(bool)]
    assert t.loc[(model, target, h, "zero"), "rmse_benchmark"] == pytest.approx(float(np.sqrt((rec["y_true"] ** 2).mean())))


def test_coverage_counts_the_interval_misses(results, sig):
    t = coverage_table(results, sig)
    assert len(t) and "naive" not in set(t["model"])
    row = t.iloc[0]
    rec = results[(row["model"], row["target"], int(row["horizon"]))].records
    rec = rec[rec["scored"].astype(bool)].dropna(subset=["lower", "upper"])
    assert row["n_below"] == int((rec["y_true"] < rec["lower"]).sum())
    assert row["coverage"] == pytest.approx(1 - (row["n_below"] + row["n_above"]) / row["n"])
    assert (t["level"] == 0.95).all()


def test_cost_sensitivity_and_break_even(saved, fetcher, sig):
    t = cost_sensitivity_table(load_analysis_settings(), sig, fetcher=fetcher)
    one = t.groupby(["model", "target", "horizon"]).size()
    assert (one == len(sig.costs_per_side)).all()
    # paying more never helps: net return falls (weakly) with the cost per side
    for _, g in t.groupby(["model", "target", "horizon"]):
        r = g.sort_values("cost_per_side")["total_return_net"].to_numpy()
        assert (np.diff(r) <= 1e-12).all()
    be = break_even_table(t, load_backtest_settings().cost_per_side)
    assert set(be["status"]) <= {"break-even", "loses before costs", "undefined"} | {
        s for s in be["status"] if s.startswith("profitable at every cost")}
    assert ((be["beats_buy_hold"]) == (be["sharpe_default_cost"] > be["buy_hold_sharpe"])).all()


def test_break_even_interpolates_the_zero_crossing():
    costs = np.array([0.0, 0.001, 0.002])
    assert _break_even(costs, np.array([0.6, 0.2, -0.2])) == (pytest.approx(0.0015), "break-even")
    assert _break_even(costs, np.array([-0.1, -0.2, -0.3])) == (0.0, "loses before costs")
    v, status = _break_even(costs, np.array([0.5, 0.4, 0.3]))
    assert math.isnan(v) and status.startswith("profitable at every cost")
    assert _break_even(costs, np.array([np.nan, 1, 2]))[1] == "undefined"


def test_cost_sensitivity_refuses_outside_dev_mode(saved, tiny, fetcher, sig):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        cost_sensitivity_table(load_analysis_settings(), sig, fetcher=fetcher)


def test_dm_and_coverage_read_no_market_data(results, sig, monkeypatch):
    import src.data.loader as loader
    monkeypatch.setattr(loader, "load_series", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no data")))
    assert len(dm_table(results, sig)) and isinstance(coverage_table(results, sig), pd.DataFrame)
