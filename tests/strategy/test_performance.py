"""Summary measures (spec 007 FR-011, FR-014; research R9; clarification 5)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.strategy.performance import MEASURES, max_drawdown, measures


def _m(r, *, position=None, factor=365, rf=0.0, traded=None, cost=None):
    r = np.asarray(r, float)
    position = np.ones(len(r)) if position is None else np.asarray(position, float)
    traded = np.zeros(len(r)) if traded is None else np.asarray(traded, float)
    cost = np.zeros(len(r)) if cost is None else np.asarray(cost, float)
    return measures(r, gross=r, position=position, traded=traded, cost=cost, factor=factor, risk_free_rate=rf)


def test_all_measures_present():
    assert set(_m([0.01, -0.01, 0.02])) == set(MEASURES)


def test_total_return_and_drawdown():
    r = [0.10, -0.20, 0.05, 0.10]
    m = _m(r)
    eq = np.cumprod(1 + np.array(r))
    assert m["total_return"] == pytest.approx(eq[-1] - 1, abs=1e-15)
    # peak 1.1, trough 0.88 -> 20 %
    assert m["max_drawdown"] == pytest.approx(0.2, abs=1e-15)
    assert max_drawdown(np.array([0.01, 0.02])) == 0.0


def test_drawdown_counts_from_initial_equity():
    assert max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(0.1, abs=1e-15)


def test_activity_measures():
    r = np.array([0.0, 0.01, -0.02, 0.03, 0.0])
    pos = np.array([0.0, 1.0, 0.5, -0.5, 0.0])
    traded = np.array([1.0, 0.5, 1.0, 0.5, 0.0])
    cost = traded * 0.001
    m = _m(r, position=pos, traded=traded, cost=cost)
    assert m["turnover"] == 3.0
    assert m["n_rebalance_days"] == 4
    assert m["exposure_share"] == pytest.approx(3 / 5)
    assert m["mean_abs_exposure"] == pytest.approx(2.0 / 5)
    assert m["hit_rate"] == pytest.approx(2 / 3)            # exposed days: +0.01, -0.02, +0.03
    assert m["total_cost"] == pytest.approx(0.003)
    assert m["n_days"] == 5


@pytest.mark.parametrize("rf", [0.0, 0.05])
def test_annualized_formulas(rf):
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.02, 400)
    N = 252
    m = _m(r, factor=N, rf=rf)
    eq = np.prod(1 + r)
    assert m["annual_return"] == pytest.approx(eq ** (N / 400) - 1, rel=1e-12)
    assert m["annual_vol"] == pytest.approx(np.std(r, ddof=1) * math.sqrt(N), rel=1e-12)
    assert m["sharpe"] == pytest.approx(np.mean(r - rf / N) / np.std(r, ddof=1) * math.sqrt(N), rel=1e-12)
    assert m["calmar"] == pytest.approx(m["annual_return"] / m["max_drawdown"], rel=1e-12)


def test_undefined_values_are_nan():
    flat = _m([0.0, 0.0, 0.0], position=[0, 0, 0])
    assert math.isnan(flat["sharpe"])                 # zero volatility
    assert math.isnan(flat["calmar"])                 # zero drawdown
    assert math.isnan(flat["hit_rate"])               # no exposure days
    assert flat["total_return"] == 0.0
    ruin = _m([0.5, -1.2, 0.1])                       # equity goes negative
    assert math.isnan(ruin["annual_return"])
    assert math.isnan(ruin["calmar"])
    up = _m([0.01, 0.01, 0.01])                       # constant positive returns: std ~ 0
    assert math.isnan(up["sharpe"]) and math.isnan(up["calmar"])
