"""Development-period volatility evaluation (spec 011, issue #17)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.errors import AnalysisModeError
from src.analysis.settings import load_analysis_settings
from src.analysis.volatility import (TABLE_NAME, run_volatility_eval, save_volatility_outputs,
                                     volatility_leaderboard, volatility_summary)
from src.data.errors import ConfigError
from src.models.volatility import EvaluationConfig
from tests.analysis._helpers import set_mode

BTC_ONLY = EvaluationConfig(assets=("BTC-USD",), horizons=(1,), models=("garch",), reference="ewma")


@pytest.fixture
def run(tiny, fetcher):
    return run_volatility_eval(load_analysis_settings(), fetcher=fetcher, evaluation=BTC_ONLY)


def test_runs_on_development_rows_only(run):
    comp = run.cells[("BTC-USD", 1)]
    assert set(comp.results) == {"garch", "rolling_var", "ewma"}
    start, end = run.spans["BTC-USD"]
    assert end < pd.Timestamp("2026-06-01")
    assert comp.results["garch"].records.index.max() <= end


def test_leaderboard_and_outputs(run, tiny):
    board = volatility_leaderboard(run)
    assert list(board.columns[:4]) == ["asset", "horizon", "model", "n_folds"]
    assert set(board["model"]) == {"garch", "rolling_var", "ewma"}
    assert (board["n_folds"] > 0).all()
    summary = volatility_summary(run)
    assert list(summary.columns) == ["asset", "horizon", "best_qlike", "best_variance_mae",
                                     "garch_qlike_diff", "garch_mae_ratio"]
    assert summary["best_qlike"].isin(["garch", "rolling_var", "ewma"]).all()
    with pytest.raises(ValueError, match="no results"):
        volatility_leaderboard(run, "ETH-USD")
    paths = save_volatility_outputs(run, load_analysis_settings())
    names = {p.name for p in paths}
    assert {f"{TABLE_NAME}.csv", f"{TABLE_NAME}.md", f"{TABLE_NAME}_summary.md", f"{TABLE_NAME}_btc.md",
            "dev_volatility_btc_h1.png"} <= names
    md = next(p for p in paths if p.name == f"{TABLE_NAME}.md").read_text()
    assert md.startswith("BTC-USD · ") and "walk-forward" in md


def test_loads_raw_prices_not_corrected(tiny, btc_frame):
    """The spike correction looks at day t+1, so the evaluation must use raw prices (no look-ahead)."""
    from tests.analysis._helpers import btc_fetcher
    frame = btc_frame.copy()
    spike = frame.index.get_loc(pd.Timestamp("2026-03-10"))
    frame.iloc[spike, frame.columns.get_loc("close")] *= 1.6            # one-day spike that reverses
    run = run_volatility_eval(load_analysis_settings(), fetcher=btc_fetcher(frame), evaluation=BTC_ONLY)
    rec = run.cells[("BTC-USD", 1)].results["ewma"].records
    raw_r = np.log(frame["close"]).diff()
    day = frame.index[spike]
    assert rec.loc[day, "y_true"] == pytest.approx(raw_r.loc[day])      # the spike is kept
    assert rec.loc[day, "y_true"] > 0.3


def test_refuses_outside_dev_mode(tiny, fetcher):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        run_volatility_eval(load_analysis_settings(), fetcher=fetcher, evaluation=BTC_ONLY)
    assert fetcher.calls == []


def test_unknown_or_price_only_model_rejected(tiny, fetcher):
    bad = EvaluationConfig(assets=("BTC-USD",), horizons=(1,), models=("rnn_dir",), reference="ewma")
    with pytest.raises(ConfigError, match="not a registered log-return forecaster"):
        run_volatility_eval(load_analysis_settings(), fetcher=fetcher, evaluation=bad)


def test_the_spike_would_be_corrected_otherwise(tiny, btc_frame):
    """Guards the test above: with price_source corrected, the same spike is removed."""
    import dataclasses
    from tests.analysis._helpers import btc_fetcher
    frame = btc_frame.copy()
    spike = frame.index.get_loc(pd.Timestamp("2026-03-10"))
    frame.iloc[spike, frame.columns.get_loc("close")] *= 1.6
    corrected = dataclasses.replace(BTC_ONLY, price_source="corrected")
    run = run_volatility_eval(load_analysis_settings(), fetcher=btc_fetcher(frame), evaluation=corrected)
    rec = run.cells[("BTC-USD", 1)].results["ewma"].records
    assert abs(rec.loc[frame.index[spike], "y_true"]) < 0.3
