"""Windowing and early-stopping split: leakage tests (spec 005 FR-011, FR-013, FR-016, US3-3)."""

import math

import numpy as np
import pytest

from src.models.sequence import (TrainingWindowTooShortError, make_samples, prediction_windows,
                                 rows_needed, split_samples)

TARGETS = ["price", "log_return"]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("window", [1, 5])
@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_inputs_end_at_decision_row_and_targets_lie_after(target, window, horizon):
    n = 80
    r = np.arange(n, dtype="float64")  # value == row index
    s = make_samples(r, window=window, horizon=horizon, target=target)
    assert len(s) == n - window + 1 - horizon
    assert np.all(np.diff(s.decision_rows) > 0)
    for t, x, y in zip(s.decision_rows, s.X, s.y):
        assert x.max() <= t and x.max() == t and x.min() == t - window + 1
        if target == "log_return":
            assert y == t + horizon
        else:
            assert y == sum(range(t + 1, t + horizon + 1))
        assert t + horizon <= n - 1
    first, last = s.target_rows()
    assert np.all(first > s.decision_rows) and np.all(last <= n - 1)


@pytest.mark.parametrize("target", TARGETS)
def test_missing_target_is_dropped_and_counted(target):
    r = np.random.default_rng(0).normal(size=60)
    r[30] = np.nan
    s = make_samples(r, window=4, horizon=3, target=target)
    full = make_samples(np.nan_to_num(r), window=4, horizon=3, target=target)
    expected_drop = 1 if target == "log_return" else 3  # sums over t+1..t+3 that touch row 30
    assert s.dropped == expected_drop
    assert len(s) == len(full) - expected_drop
    assert np.all(np.isfinite(s.y))


def test_nan_inputs_are_kept():
    r = np.random.default_rng(0).normal(size=40)
    r[0] = np.nan  # the first log return is always undefined
    s = make_samples(r, window=5, horizon=1, target="log_return")
    assert s.decision_rows[0] == 4 and np.isnan(s.X[0, 0])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("horizon", [1, 5, 10])
@pytest.mark.parametrize("val_fraction", [0.15, 0.3])
def test_split_is_chronological_with_target_gap_of_at_least_h(target, horizon, val_fraction):
    r = np.random.default_rng(1).normal(size=300)
    s = make_samples(r, window=5, horizon=horizon, target=target)
    sp = split_samples(s, val_fraction=val_fraction, min_fit_samples=8)
    N = len(s)
    n_val = max(2, math.ceil(val_fraction * N))
    np.testing.assert_array_equal(sp.val, np.arange(N - n_val, N))
    t_v = s.decision_rows[sp.val[0]]
    assert np.all(s.decision_rows[sp.fit] <= t_v - 2 * horizon)
    assert len(sp.purged) <= 2 * horizon - 1
    assert sorted([*sp.fit, *sp.purged, *sp.val]) == list(range(N))
    _, fit_last = s.target_rows(sp.fit)
    val_first, _ = s.target_rows(sp.val)
    assert val_first.min() - fit_last.max() - 1 >= horizon
    assert sp.last_fit_row == s.decision_rows[sp.fit].max()


@pytest.mark.parametrize("horizon", [1, 10])
def test_too_short_window_reports_needed_and_given(horizon):
    needed = rows_needed(window=5, horizon=horizon, val_fraction=0.15, min_fit_samples=8)
    ok = make_samples(np.zeros(needed), window=5, horizon=horizon, target="price")
    split_samples(ok, val_fraction=0.15, min_fit_samples=8, n_rows=needed)
    short = make_samples(np.zeros(needed - 1), window=5, horizon=horizon, target="price")
    with pytest.raises(TrainingWindowTooShortError) as err:
        split_samples(short, val_fraction=0.15, min_fit_samples=8, n_rows=needed - 1)
    assert err.value.needed == needed and err.value.given == needed - 1
    assert str(needed) in str(err.value)


def test_tiny_series_raises_too_short():
    s = make_samples(np.zeros(6), window=5, horizon=1, target="log_return")
    with pytest.raises(TrainingWindowTooShortError):
        split_samples(s, val_fraction=0.15, min_fit_samples=1)


def test_prediction_windows_slice_and_pad():
    r = np.arange(10, dtype="float64")
    w = prediction_windows(r, np.array([0, 3, 9]), window=3)
    np.testing.assert_array_equal(w[1], [1, 2, 3])
    np.testing.assert_array_equal(w[2], [7, 8, 9])
    assert np.isnan(w[0, 0]) and np.isnan(w[0, 1]) and w[0, 2] == 0


def test_prediction_windows_ignore_rows_after_decision():
    r = np.random.default_rng(2).normal(size=50)
    d = np.arange(10, 40)
    w1 = prediction_windows(r, d, window=6)
    r2 = r.copy()
    r2[25:] += 100.0
    w2 = prediction_windows(r2, d, window=6)
    unaffected = d < 25
    np.testing.assert_array_equal(w1[unaffected], w2[unaffected])
