"""Development comparison grid (spec 009 T025; FR-010–FR-012; research R3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.comparison import (backtest_leaderboard, failures_table, forecast_leaderboard,
                                     load_grid, run_grid, save_grid)
from src.analysis.eda import load_dev_frame
from src.analysis.settings import load_analysis_settings
from src.models.garch import GarchForecaster
from src.strategy.compare import BUY_AND_HOLD
from src.strategy.engine import backtest
from src.validation.compare import BASELINE_LABEL
from src.validation.folds import make_fold_spec, make_folds
from src.validation.runner import walk_forward
from tests.analysis._helpers import TINY, write_analysis


@pytest.fixture
def grid(tiny, fetcher):
    return run_grid(load_analysis_settings(), fetcher=fetcher)


def test_one_group_per_target_horizon_with_naive(grid):
    assert set(grid.cells) == {("log_return", 1)}
    g = grid.cells[("log_return", 1)]
    assert set(g.comparison.results) == {"garch", "kalman", BASELINE_LABEL}
    assert g.backtest is not None and BUY_AND_HOLD in g.backtest.table.index
    assert grid.failed == {}
    assert grid.end < pd.Timestamp("2026-06-01")
    assert len(grid.settings_fingerprint) == 64


def test_parity_with_direct_walk_forward(grid, fetcher):
    settings = load_analysis_settings()
    df, _ = load_dev_frame(settings, settings.comparison_start, fetcher=fetcher)
    plan = make_folds(df.index, make_fold_spec(1))
    direct = walk_forward(GarchForecaster("log_return", 1), df, asset="BTC-USD", label="garch", plan=plan)
    mine = grid.cells[("log_return", 1)].comparison.results["garch"]
    pd.testing.assert_frame_equal(mine.records, direct.records)
    pd.testing.assert_series_equal(mine.aggregate, direct.aggregate)


def test_failure_is_recorded_and_others_continue(tiny, fetcher, monkeypatch):
    from src.models.kalman import KalmanForecaster

    def boom(self, train_df):
        raise RuntimeError("synthetic kalman failure")

    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    run = run_grid(load_analysis_settings(), fetcher=fetcher)
    assert "synthetic kalman failure" in run.failed[("kalman", "log_return", 1)]
    g = run.cells[("log_return", 1)]
    assert set(g.comparison.results) == {"garch", BASELINE_LABEL}
    table = failures_table(run)
    assert table.loc[0, "model"] == "kalman"


def test_backtest_error_is_kept_on_the_group(tiny, fetcher, monkeypatch):
    from src.analysis import comparison
    from src.strategy.errors import BacktestError

    def fail(*a, **k):
        raise BacktestError("too few days")

    monkeypatch.setattr(comparison, "backtest_comparison", fail)
    run = run_grid(load_analysis_settings(), fetcher=fetcher)
    g = run.cells[("log_return", 1)]
    assert g.backtest is None and g.backtest_error == "too few days"
    assert backtest_leaderboard(run).empty
    assert "(backtest)" in failures_table(run)["model"].tolist()


def test_save_load_round_trip(grid, fetcher, tmp_path):
    folder = save_grid(grid, tmp_path / "dev")
    back = load_grid(folder)
    assert back.settings_fingerprint == grid.settings_fingerprint
    assert back.failed == grid.failed
    pd.testing.assert_frame_equal(forecast_leaderboard(back), forecast_leaderboard(grid))
    pd.testing.assert_frame_equal(backtest_leaderboard(back, "net"), backtest_leaderboard(grid, "net"),
                                  check_exact=False, rtol=1e-12)
    a = grid.cells[("log_return", 1)].comparison.results["garch"]
    b = back.cells[("log_return", 1)].comparison.results["garch"]
    pd.testing.assert_frame_equal(a.records, b.records, check_freq=False)
    settings = load_analysis_settings()
    df, _ = load_dev_frame(settings, settings.comparison_start, fetcher=fetcher)
    pd.testing.assert_frame_equal(backtest(a, df).summary, backtest(b, df).summary)


def test_leaderboards(grid):
    fl = forecast_leaderboard(grid)
    assert len(fl) == 3 and set(fl["model"]) == {"garch", "kalman", BASELINE_LABEL}
    assert {"rmse", "mae", "dir_acc", "rmse_ratio"} <= set(fl.columns)
    for basis in ("net", "gross"):
        bl = backtest_leaderboard(grid, basis)
        assert BUY_AND_HOLD in bl["model"].tolist()
        assert "sharpe" in bl.columns
    with pytest.raises(ValueError):
        backtest_leaderboard(grid, "both")


def test_mape_not_defined_for_log_returns(grid):
    fl = forecast_leaderboard(grid)
    assert fl["mape"].isna().all()           # spec edge case "Statistic undefined"


def test_tiny_rnn_cell_runs(tiny, fetcher):
    write_analysis(tiny, grid=[{"models": ["rnn"], "targets": ["log_return"], "horizons": [1]}])
    run = run_grid(load_analysis_settings(), fetcher=fetcher, overrides=TINY)
    assert run.failed == {}
    assert np.isfinite(run.cells[("log_return", 1)].comparison.table.loc["rnn", "rmse"])
