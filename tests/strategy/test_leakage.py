"""No look-ahead in the backtest (spec 007 FR-007, SC-002; constitution II and VII).

For a cut row *t*: perturb every price after *t* (close and open) and every forecast **decided** on or
after *t* (target row >= t + h). Positions, trades, returns and equity at rows <= t must not change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy.engine import run_backtest
from src.strategy.settings import load_backtest_settings
from tests.strategy.conftest import random_prices

COLS = ["position", "trade", "traded", "gross_return", "cost", "net_return", "equity_gross", "equity_net",
        "bh_position", "bh_gross_return", "bh_cost", "bh_net_return"]


def _inputs(h: int, target: str, seed: int):
    prices = random_prices(160, seed=seed)
    rng = np.random.default_rng(seed + 100)
    idx = prices.index[20:150]
    if target == "log_return":
        f = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    else:
        f = prices["close"].reindex(idx) * np.exp(rng.normal(0, 0.01, len(idx)))
    return prices, f


def _perturb(prices, f, cut: int, h: int, seed: int, target: str):
    rng = np.random.default_rng(seed)
    p = prices.copy()
    after = np.arange(len(p)) > cut
    for col in ("close", "open_raw"):
        p.loc[after, col] = p.loc[after, col] * np.exp(rng.normal(0, 0.05, after.sum()))
    g = f.copy()
    late = prices.index.get_indexer(g.index) - h >= cut      # decided on or after the cut
    noise = rng.normal(0, 0.05, late.sum())
    if target == "price":
        g[late] = g[late] * np.exp(noise)                    # stays positive
    else:
        g[late] = -g[late] + noise
    return p, g


@pytest.mark.parametrize("h", [1, 5, 10])
@pytest.mark.parametrize("fill", ["close_next", "open_next"])
@pytest.mark.parametrize("target", ["price", "log_return"])
def test_future_data_does_not_change_the_past(h, fill, target):
    s = load_backtest_settings().with_overrides(min_days=2, fill=fill)
    prices, f = _inputs(h, target, seed=h)
    base = run_backtest(f, prices, asset="BTC-USD", target=target, horizon=h, settings=s).ledger
    for cut in (40, 77, 120):
        p2, f2 = _perturb(prices, f, cut, h, seed=cut, target=target)
        led = run_backtest(f2, p2, asset="BTC-USD", target=target, horizon=h, settings=s).ledger
        upto = base.index <= prices.index[cut]
        assert upto.any()
        pd.testing.assert_frame_equal(base.loc[upto, COLS], led.loc[upto, COLS], check_exact=True)
        # sanity: the perturbation does change something later
        assert not base.loc[~upto, "net_return"].equals(led.loc[~upto, "net_return"])


@pytest.mark.parametrize("fill", ["close_next", "open_next"])
def test_negative_control_decision_before_cut_is_visible(fill):
    """Changing a forecast decided at t − 1 must change row t or t + 1 (the test can detect leaks)."""
    h = 1
    s = load_backtest_settings().with_overrides(min_days=2, fill=fill)
    prices, f = _inputs(h, "log_return", seed=9)
    base = run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=h, settings=s).ledger
    cut = 60
    target_date = prices.index[cut - 1 + h]                  # decided at cut - 1
    g = f.copy()
    g[target_date] = -np.sign(g[target_date]) * 0.05
    led = run_backtest(g, prices, asset="BTC-USD", target="log_return", horizon=h, settings=s).ledger
    window = prices.index[cut:cut + 2]
    assert not base.loc[window, "position"].equals(led.loc[window, "position"])
