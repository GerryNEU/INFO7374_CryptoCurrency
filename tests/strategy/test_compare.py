"""backtest_comparison leaderboard (spec 007 US4, FR-018, research R11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy import BacktestError, backtest, backtest_comparison
from src.strategy.compare import BUY_AND_HOLD, TABLE_MEASURES
from src.strategy.settings import load_backtest_settings
from tests.strategy.conftest import make_comparison, make_wf_result, random_prices

BASE = "naive (baseline)"


@pytest.fixture
def setup():
    prices = random_prices(120, seed=21)
    idx = prices.index[10:110]
    rng = np.random.default_rng(3)
    results = {
        "garch": make_wf_result(prices, pd.Series(rng.normal(0, .01, 100), index=idx), target="log_return",
                                horizon=1, model="garch"),
        "kalman": make_wf_result(prices, pd.Series(rng.normal(0, .01, 100), index=idx), target="log_return",
                                 horizon=1, model="kalman"),
        BASE: make_wf_result(prices, pd.Series(0.0, index=idx), target="log_return", horizon=1, model=BASE),
    }
    return prices, results, load_backtest_settings().with_overrides(min_days=2)


def test_table_rows_columns_and_equality(setup):
    prices, results, s = setup
    cmp = backtest_comparison(make_comparison(results), prices, settings=s)
    assert list(cmp.table.index) == ["garch", "kalman", BASE, BUY_AND_HOLD]
    expected_cols = [f"{m}_{k}" for m in TABLE_MEASURES for k in ("net", "gross")] + ["n_days"]
    assert list(cmp.table.columns) == expected_cols
    assert cmp.table["n_days"].nunique() == 1
    assert cmp.baseline_label == BASE
    for label, wf in results.items():
        single = backtest(wf, prices, settings=s)
        for m in TABLE_MEASURES:
            assert cmp.table.loc[label, f"{m}_net"] == pytest.approx(single.summary.loc[m, "strategy_net"],
                                                                     nan_ok=True)
            assert cmp.table.loc[label, f"{m}_gross"] == pytest.approx(single.summary.loc[m, "strategy_gross"],
                                                                       nan_ok=True)
        pd.testing.assert_frame_equal(cmp.results[label].ledger, single.ledger)
    bh = backtest(results["garch"], prices, settings=s).summary
    assert cmp.table.loc[BUY_AND_HOLD, "total_return_net"] == bh.loc["total_return", "buy_hold_net"]
    # the zero baseline never trades
    assert cmp.table.loc[BASE, "turnover_net"] == 0.0
    assert (cmp.table["total_return_net"] <= cmp.table["total_return_gross"] + 1e-15).all()


def test_mixed_horizons_rejected(setup):
    prices, results, s = setup
    results = dict(results)
    results["kalman"] = make_wf_result(prices, results["kalman"].records["y_pred"], target="log_return",
                                       horizon=5, model="kalman")
    with pytest.raises(BacktestError, match="horizon"):
        backtest_comparison(make_comparison(results), prices, settings=s)


def test_different_spans_rejected(setup):
    prices, results, s = setup
    results = dict(results)
    short = results["kalman"].records["y_pred"].iloc[:-10]
    results["kalman"] = make_wf_result(prices, short, target="log_return", horizon=1, model="kalman")
    with pytest.raises(BacktestError, match="spans differ"):
        backtest_comparison(make_comparison(results), prices, settings=s)


# ----------------------------------------------------------------------------- spec 010: classifier rows

def test_mixed_comparison_with_classifier(setup):
    from src.validation import make_fold_spec, make_folds, walk_forward_classifier
    from tests.validation._direction_stubs import MomentumStub
    prices, results, settings = setup
    df = prices.copy()
    plan = make_folds(df.index, make_fold_spec(1, train_size=9, test_size=100))
    cls = walk_forward_classifier(MomentumStub(1), df, asset="BTC-USD", plan=plan)
    assert cls.records.index.equals(results["garch"].records.index)
    bc = backtest_comparison(make_comparison({**results, "momentum_dir": cls}), prices, settings=settings)
    assert list(bc.table.index)[-1] == BUY_AND_HOLD
    assert "momentum_dir" in bc.table.index
    spans = {(r.description.start, r.description.end) for r in bc.results.values()}
    assert len(spans) == 1
    d = bc.results["momentum_dir"].description
    assert (d.signal_source, d.cost_per_side, d.fill) == ("class", settings.cost_per_side, settings.fill)
    assert bc.results["garch"].description.signal_source == "forecast"
