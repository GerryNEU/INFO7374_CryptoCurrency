"""End-to-end backtest on live Yahoo Finance data (spec 007 quickstart step 2). Network only."""

from __future__ import annotations

import pytest

from src.data.loader import load_series
from src.models.registry import build
from src.strategy import backtest_comparison
from src.validation import compare_models


@pytest.mark.network
def test_btc_comparison_end_to_end():
    df, _ = load_series("BTC-USD", "2023-01-01", "2025-01-01")
    cmp = compare_models({"garch": build("garch", "log_return", 1),
                          "kalman": build("kalman", "log_return", 1)}, df, asset="BTC-USD", test_size=60)
    bt = backtest_comparison(cmp, df)
    assert list(bt.table.index) == ["garch", "kalman", cmp.baseline_label, "buy_and_hold"]
    assert bt.table["n_days"].nunique() == 1
    assert (bt.table["total_return_net"] <= bt.table["total_return_gross"]).all()
    d = bt.results["garch"].description
    assert (d.asset, d.evaluation, d.fill, d.cost_per_side, d.annualization_factor) == \
        ("BTC-USD", "walk_forward", "close_next", 0.001, 365)
