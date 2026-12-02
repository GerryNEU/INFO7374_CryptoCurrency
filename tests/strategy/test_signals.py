"""Implied move, directions, missing policy and sleeve exposure (spec 007 FR-002/003/005/006, research R2/R3/R6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy.errors import BacktestError
from src.strategy.settings import load_backtest_settings
from src.strategy.signals import decision_rows, directions, implied_move, sleeve_exposure
from tests.strategy.conftest import forecast_series, price_frame


@pytest.fixture
def prices():
    return price_frame([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])


def test_log_return_move_is_the_forecast(prices):
    f = forecast_series(prices, [0.01, -0.02, 0.0], first_target=3)
    m = implied_move(f, prices, "log_return", horizon=1)
    assert np.isnan(m[:2]).all()
    np.testing.assert_array_equal(m[2:5], [0.01, -0.02, 0.0])
    assert np.isnan(m[5:]).all()


def test_price_move_uses_close_at_decision_row_not_previous_day(prices):
    # forecast for row 7 with h=5 is decided at row 2 -> reference close 102, not close[6] = 106
    f = forecast_series(prices, [110.0], first_target=7)
    m = implied_move(f, prices, "price", horizon=5)
    assert m[2] == pytest.approx(np.log(110.0 / 102.0), abs=0)
    assert np.isnan(np.delete(m, 2)).all()


def test_price_move_non_positive_is_missing():
    p = price_frame([100, 0.0, 102, 103])
    f = forecast_series(p, [-5.0, 104.0], first_target=1)
    m = implied_move(f, p, "price", horizon=1)
    assert np.isnan(m[0])      # forecast <= 0
    assert np.isnan(m[1])      # reference close <= 0


def test_decision_rows_errors(prices):
    with pytest.raises(BacktestError, match="before the first price row"):
        decision_rows(forecast_series(prices, [1.0], first_target=2), prices, horizon=5)
    other = price_frame([1, 2, 3], start="2030-01-01")
    with pytest.raises(BacktestError, match="not in the price frame"):
        decision_rows(forecast_series(other, [1.0], first_target=1), prices, horizon=1)


def test_directions_sign_band_and_mode():
    s0 = load_backtest_settings()
    move = np.array([np.nan, 0.02, -0.01, 0.0, 0.005, -0.005])
    np.testing.assert_array_equal(directions(move, s0, horizon=1, first=1), [0, 1, -1, 0, 1, -1])
    banded = s0.with_overrides(dead_band=0.005)
    # |m| == band -> flat (FR-003)
    np.testing.assert_array_equal(directions(move, banded, horizon=1, first=1), [0, 1, -1, 0, 0, 0])
    long_only = s0.with_overrides(signal_mode="long_only")
    np.testing.assert_array_equal(directions(move, long_only, horizon=1, first=1), [0, 1, 0, 0, 1, 0])


def test_missing_policy_flat_and_hold():
    s0 = load_backtest_settings()
    nan = np.nan
    #           k: 0    1    2    3    4    5    6    7
    move = np.array([0.1, -0.1, nan, nan, nan, 0.1, nan, nan])
    flat = directions(move, s0, horizon=2, first=0)
    np.testing.assert_array_equal(flat, [1, -1, 0, 0, 0, 1, 0, 0])
    hold = directions(move, s0.with_overrides(missing_forecast="hold"), horizon=2, first=0)
    # sleeve 0 (even k): 1, 1(k2 holds k0), 1(k4), ... ; sleeve 1 (odd k): -1, -1(k3), 1(k5), 1(k7)
    np.testing.assert_array_equal(hold, [1, -1, 1, -1, 1, 1, 1, 1])
    # a sleeve that never had a decision stays flat under hold
    move2 = np.array([0.1, nan, nan, nan])
    np.testing.assert_array_equal(directions(move2, s0.with_overrides(missing_forecast="hold"),
                                             horizon=2, first=0), [1, 0, 1, 0])


def test_rows_before_first_are_flat():
    s0 = load_backtest_settings().with_overrides(missing_forecast="hold")
    move = np.array([np.nan, np.nan, 0.1, np.nan])
    np.testing.assert_array_equal(directions(move, s0, horizon=1, first=2), [0, 0, 1, 1])


@pytest.mark.parametrize("h", [1, 2, 5])
def test_sleeve_exposure_shifts(h):
    rng = np.random.default_rng(h)
    s = rng.choice([-1.0, 0.0, 1.0], size=30)
    close = sleeve_exposure(s, h, "close_next")
    opn = sleeve_exposure(s, h, "open_next")
    for t in range(30):
        exp_close = sum(s[j] for j in range(t - h - 1, t - 1) if j >= 0) / h
        exp_open = sum(s[j] for j in range(t - h, t) if j >= 0) / h
        assert close[t] == pytest.approx(exp_close, abs=1e-15)
        assert opn[t] == pytest.approx(exp_open, abs=1e-15)
    assert np.all(np.abs(close) <= 1) and np.all(np.abs(opn) <= 1)


def test_h1_reduces_to_lagged_signal():
    s = np.array([1.0, -1.0, 0.0, 1.0, 1.0])
    np.testing.assert_array_equal(sleeve_exposure(s, 1, "close_next"), [0, 0, 1, -1, 0])
    np.testing.assert_array_equal(sleeve_exposure(s, 1, "open_next"), [0, 1, -1, 0, 1])


def test_exposure_ramps_up_over_h_days():
    s = np.ones(10)
    np.testing.assert_allclose(sleeve_exposure(s, 5, "open_next")[:7], [0, .2, .4, .6, .8, 1, 1])


# ----------------------------------------------------------------------------- spec 010: class signals

from src.strategy.signals import class_directions  # noqa: E402
from src.strategy.settings import load_backtest_settings as _load  # noqa: E402


def _p(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, index=idx, columns=["p_down", "p_flat", "p_up"])


def test_class_directions_argmax_and_tie():
    p = _p([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.4, 0.2, 0.4], [0.3, 0.35, 0.35]])
    d = class_directions(p, _load())
    np.testing.assert_array_equal(d.to_numpy(), [1, -1, 0, 0, 0])
    assert d.index.equals(p.index)


def test_class_directions_min_confidence_and_long_only():
    p = _p([[0.1, 0.2, 0.7], [0.55, 0.3, 0.15], [0.05, 0.05, 0.9]])
    s = _load().with_overrides(min_confidence=0.6)
    np.testing.assert_array_equal(class_directions(p, s).to_numpy(), [1, 0, 1])
    lo = _load().with_overrides(signal_mode="long_only")
    np.testing.assert_array_equal(class_directions(p, lo).to_numpy(), [1, 0, 1])


def test_raising_min_confidence_never_adds_positions():
    rng = np.random.default_rng(0)
    x = rng.dirichlet([1, 1, 1], 300)
    p = _p(x)
    counts = [int((class_directions(p, _load().with_overrides(min_confidence=c)) != 0).sum())
              for c in (0.0, 0.4, 0.5, 0.6, 0.8, 0.95)]
    assert counts == sorted(counts, reverse=True)
