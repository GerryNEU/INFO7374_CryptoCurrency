"""DM test and interval coverage on known processes (spec 015)."""

import math

import numpy as np
import pytest
from scipy import stats

from src.validation.significance import (diebold_mariano, interval_coverage, kupiec_pof,
                                         long_run_variance)


def test_dm_detects_a_clearly_better_forecast():
    rng = np.random.default_rng(0)
    y = rng.normal(size=600)
    good = y - (y + rng.normal(scale=0.3, size=600))          # small errors
    bad = y - rng.normal(scale=1.5, size=600)                 # large errors
    res = diebold_mariano(good, bad, alternative="less")
    assert res.mean_diff < 0 and res.statistic < -5 and res.p_value < 1e-6
    assert diebold_mariano(bad, good, alternative="less").p_value > 0.99


def test_dm_size_is_about_nominal_under_equal_accuracy():
    rng = np.random.default_rng(1)
    rejections = 0
    reps = 400
    for _ in range(reps):
        e1, e2 = rng.normal(size=200), rng.normal(size=200)
        rejections += diebold_mariano(e1, e2).p_value < 0.05
    assert 0.02 <= rejections / reps <= 0.09


def test_dm_uses_h_minus_one_lags_for_overlapping_forecasts():
    rng = np.random.default_rng(2)
    shocks = rng.normal(size=1205)
    # MA(4) loss differential, as from 5-step forecasts on overlapping windows
    d_like = np.convolve(shocks, np.ones(5), mode="valid")[:1200]
    e1 = np.sqrt(np.abs(d_like) + 1.0)
    e2 = np.ones_like(e1)
    naive_var = np.var(e1 ** 2 - 1.0) / 1200
    assert long_run_variance(e1 ** 2 - 1.0, 4) / 1200 > naive_var       # serial correlation widens it
    h1 = diebold_mariano(e1, e2, horizon=1)
    h5 = diebold_mariano(e1, e2, horizon=5)
    assert abs(h5.statistic) < abs(h1.statistic)


def test_dm_hln_correction_and_t_reference():
    rng = np.random.default_rng(3)
    e1, e2 = rng.normal(size=50), rng.normal(scale=1.2, size=50)
    res = diebold_mariano(e1, e2, horizon=1)
    d = e1 ** 2 - e2 ** 2
    raw = d.mean() / math.sqrt(d.var() / 50)
    assert res.statistic == pytest.approx(raw * math.sqrt((50 + 1 - 2) / 50))
    assert res.p_value == pytest.approx(2 * stats.t(df=49).sf(abs(res.statistic)))


def test_dm_drops_nan_pairs_and_needs_enough_rows():
    e = np.arange(30, dtype=float)
    f = e.copy()
    f[::3] = np.nan
    assert diebold_mariano(e, f + 1).n == 20
    assert math.isnan(diebold_mariano(e[:5], e[:5] + 1).p_value)
    with pytest.raises(ValueError):
        diebold_mariano(e, e[:10])
    with pytest.raises(ValueError):
        diebold_mariano(e, e, loss="huber")


def test_coverage_of_correct_intervals_is_nominal():
    rng = np.random.default_rng(4)
    y = rng.normal(size=5000)
    z = stats.norm.ppf(0.975)
    res = interval_coverage(y, -z * np.ones(5000), z * np.ones(5000), level=0.95)
    assert res.coverage == pytest.approx(0.95, abs=0.01) and res.p_value > 0.01
    assert res.n_below + res.n_above == round((1 - res.coverage) * 5000)
    assert res.mean_width == pytest.approx(2 * z)


def test_too_narrow_intervals_are_rejected():
    rng = np.random.default_rng(5)
    y = rng.normal(size=2000)
    res = interval_coverage(y, -np.ones(2000), np.ones(2000), level=0.95)
    assert res.coverage == pytest.approx(0.683, abs=0.03) and res.p_value < 1e-10


def test_kupiec_edge_cases():
    assert kupiec_pof(100, 5, 0.95)[0] == pytest.approx(0.0, abs=1e-12)
    lr, p = kupiec_pof(100, 0, 0.95)
    assert lr == pytest.approx(-2 * 100 * math.log(0.95)) and 0 < p < 1
    assert math.isnan(kupiec_pof(0, 0, 0.95)[1])
    with pytest.raises(ValueError):
        kupiec_pof(10, 1, 1.0)
