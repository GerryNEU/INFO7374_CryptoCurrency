"""Volatility-targeted position sizing (spec 012, issue #23)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.errors import ConfigError
from src.strategy.engine import LEDGER_COLUMNS, backtest, run_backtest, run_class_backtest
from src.strategy.errors import BacktestError
from src.strategy.settings import load_backtest_settings
from src.strategy.signals import ewma_vol, vol_scale
from tests.strategy.conftest import forecast_series, make_wf_result, random_prices, random_proba

FACTOR = 365   # BTC-USD calendar


def settings(**kw):
    return load_backtest_settings().with_overrides(min_days=2, **kw)


@pytest.fixture
def setup():
    prices = random_prices(200, seed=1)
    rng = np.random.default_rng(2)
    fc = forecast_series(prices, rng.normal(0, 0.01, 150), first_target=40)
    sigma = pd.Series(rng.uniform(0.01, 0.06, len(fc)), index=fc.index, name="sigma")
    return prices, fc, sigma


def run(prices, fc, sigma=None, h=1, **kw):
    return run_backtest(fc, prices, asset="BTC-USD", target="log_return", horizon=h,
                        settings=settings(**kw), sigma=sigma)


# --------------------------------------------------------------------------------- unit helpers

def test_vol_scale_hand_values():
    vol = np.array([0.02, 0.001, 0.0, np.nan])
    got = vol_scale(vol, target_vol=0.2, max_leverage=1.5, factor=FACTOR)
    assert got[0] == pytest.approx(0.2 / (0.02 * np.sqrt(FACTOR)))
    assert got[1] == 1.5 and got[2] == 1.5          # capped; zero vol gets the cap
    assert np.isnan(got[3])


def test_ewma_vol_uses_only_past_closes():
    close = random_prices(120, seed=3)["close"].to_numpy()
    ref = ewma_vol(close, lam=0.94, init_obs=20, first=30)
    bumped = close.copy()
    bumped[80:] *= np.exp(np.linspace(0.1, 1, 40))
    got = ewma_vol(bumped, lam=0.94, init_obs=20, first=30)
    np.testing.assert_array_equal(got[:80], ref[:80])   # row k sees returns up to k only
    assert got[80] != ref[80]


def test_ewma_seed_comes_from_before_the_first_decision():
    close = random_prices(120, seed=3)["close"].to_numpy()
    ref = ewma_vol(close, lam=0.94, init_obs=50, first=10)
    later = close.copy()
    later[12:] *= 1.5
    assert ewma_vol(later, lam=0.94, init_obs=50, first=10)[10] == ref[10]


# ------------------------------------------------------------------------------------ engine

def test_sign_mode_is_unchanged(setup):
    prices, fc, sigma = setup
    a = run_backtest(fc, prices, asset="BTC-USD", target="log_return", horizon=1, settings=settings())
    b = run(prices, fc, sigma, sizing="sign", target_vol=0.5)       # sizing knobs ignored under sign
    pd.testing.assert_frame_equal(a.ledger, b.ledger)
    assert list(b.ledger.columns) == list(LEDGER_COLUMNS)
    assert b.description.sizing == "sign" and b.description.target_vol is None


def test_constant_vol_scales_every_position(setup):
    prices, fc, _ = setup
    const = pd.Series(0.03, index=fc.index)
    sign = run(prices, fc)
    sized = run(prices, fc, const, sizing="vol_target", target_vol=0.2, max_leverage=5.0)
    k = 0.2 / (0.03 * np.sqrt(FACTOR))
    np.testing.assert_allclose(sized.ledger["position"], k * sign.ledger["position"], atol=1e-15)
    np.testing.assert_allclose(sized.ledger["traded"], k * sign.ledger["traded"], atol=1e-15)
    np.testing.assert_allclose(sized.ledger["gross_return"], k * sign.ledger["gross_return"], atol=1e-15)
    assert sized.description.sizing == "vol_target" and sized.description.vol_source == "forecast"
    assert "size" in sized.ledger.columns


@pytest.mark.parametrize("h", [1, 5])
def test_positions_stay_within_the_cap(setup, h):
    prices, fc, _ = setup
    tiny = pd.Series(1e-4, index=fc.index)                         # would size far above the cap
    res = run(prices, fc, tiny, h=h, sizing="vol_target", max_leverage=1.0)
    assert res.ledger["position"].abs().max() <= 1.0 + 1e-12
    res2 = run(prices, fc, tiny, h=h, sizing="vol_target", max_leverage=2.0)
    assert res2.ledger["position"].abs().max() == pytest.approx(2.0)


def test_costs_follow_the_change_in_position(setup):
    prices, fc, sigma = setup
    res = run(prices, fc, sigma, sizing="vol_target", max_leverage=3.0)
    led = res.ledger
    np.testing.assert_allclose(led["cost"], 0.001 * led["traded"] * (1 + led["gross_return"]))
    np.testing.assert_allclose(led["net_return"], led["gross_return"] - led["cost"])
    # with varying sizes the position changes on days where the direction does not
    same_sign = np.sign(led["position"]) == np.sign(led["position"].shift())
    assert (led.loc[same_sign & (led["position"] != 0), "traded"] > 0).any()


def test_size_uses_the_sigma_decided_with_the_forecast(setup):
    """The size at decision row k comes from the sigma of target row k + h, nothing later."""
    prices, fc, sigma = setup
    h = 1
    ref = run(prices, fc, sigma, h=h, sizing="vol_target")
    cut = 100
    later = sigma.copy()
    later[later.index > prices.index[cut]] *= 3.0                  # decided at rows >= cut
    got = run(prices, fc, later, h=h, sizing="vol_target")
    upto = prices.index[cut - 1]
    np.testing.assert_array_equal(got.ledger.loc[:upto, "size"], ref.ledger.loc[:upto, "size"])
    # a decision at row k is filled at the close of k+1 and earns the return of k+2
    assert np.array_equal(got.ledger.loc[:prices.index[cut], "position"],
                          ref.ledger.loc[:prices.index[cut], "position"])


def test_ewma_sizing_has_no_look_ahead(setup):
    prices, fc, _ = setup
    ref = run(prices, fc, sizing="vol_target", vol_source="ewma")
    cut = 120
    bumped = prices.copy()
    bumped.iloc[cut + 1:, bumped.columns.get_loc("close")] *= 1.3
    got = run(bumped, fc, sizing="vol_target", vol_source="ewma")
    upto = prices.index[cut]
    np.testing.assert_array_equal(got.ledger.loc[:upto, "size"], ref.ledger.loc[:upto, "size"])


def test_missing_sigma_goes_flat_and_is_counted(setup):
    prices, fc, sigma = setup
    holes = sigma.copy()
    holes.iloc[[5, 6, 7]] = np.nan
    res = run(prices, fc, holes, sizing="vol_target")
    expected = int((np.sign(fc.iloc[[5, 6, 7]]) != 0).sum())
    assert res.description.n_missing_vol_days == expected
    rows = [prices.index.get_loc(d) - 1 for d in fc.index[[5, 6, 7]]]
    assert (res.ledger["size"].reindex(prices.index[rows]) == 0).all()


def test_forecast_source_needs_sigma(setup):
    prices, fc, _ = setup
    with pytest.raises(BacktestError, match="needs the forecast's sigma"):
        run(prices, fc, None, sizing="vol_target", vol_source="forecast")


def test_forecast_source_rejects_price_target(setup):
    prices, fc, sigma = setup
    price_fc = prices["close"].reindex(fc.index)
    with pytest.raises(BacktestError, match="log_return target"):
        run_backtest(price_fc, prices, asset="BTC-USD", target="price", horizon=1,
                     settings=settings(sizing="vol_target"), sigma=sigma)


def test_ewma_source_works_for_class_signals(setup):
    prices, fc, _ = setup
    proba = random_proba(fc.index, seed=4)
    res = run_class_backtest(proba, prices, asset="BTC-USD", horizon=1,
                             settings=settings(sizing="vol_target", vol_source="ewma"))
    assert res.description.sizing == "vol_target" and res.description.signal_source == "class"
    assert res.ledger["position"].abs().max() <= 1.0 + 1e-12


def test_backtest_passes_the_records_sigma(setup):
    prices, fc, sigma = setup
    wf = make_wf_result(prices, fc, target="log_return", horizon=1)
    wf.records["sigma"] = sigma.to_numpy()
    direct = run(prices, fc, sigma, sizing="vol_target")
    via = backtest(wf, prices, settings=settings(sizing="vol_target"))
    np.testing.assert_array_equal(via.ledger["position"], direct.ledger["position"])
    assert "vol target 0.2 cap 1 (forecast sigma)" in str(via.description)


# ---------------------------------------------------------------------------------- settings

@pytest.mark.parametrize("key,value,match", [
    ("sizing", "kelly", "must be one of"),
    ("target_vol", 0.0, "> 0"),
    ("max_leverage", -1.0, "> 0"),
    ("vol_source", "garch", "must be one of"),
])
def test_invalid_sizing_settings(key, value, match):
    with pytest.raises(ConfigError, match=match):
        settings(**{key: value})


def test_default_settings_are_sign():
    s = load_backtest_settings()
    assert (s.sizing, s.target_vol, s.max_leverage, s.vol_source) == ("sign", 0.2, 1.0, "forecast")


# ------------------------------------------------------------------- Codex review follow-ups

def test_ewma_without_history_goes_flat_instead_of_failing():
    """Prices start at the first decision row: no return exists yet there, so that decision goes
    flat and is counted; later decisions are sized once the EWMA has a causal seed."""
    prices = random_prices(120, seed=5)
    fc = forecast_series(prices, np.full(100, 0.01), first_target=1)       # first decision at row 0
    res = run(prices, fc, sizing="vol_target", vol_source="ewma")
    assert res.description.n_missing_vol_days == 1
    assert (res.ledger["size"].iloc[1:] > 0).all()                         # ledger starts at row 1


def test_ewma_vol_is_nan_until_the_first_return():
    close = np.array([np.nan, 100.0, 101.0, 99.0, 100.0])
    v = ewma_vol(close, lam=0.94, init_obs=20, first=0)
    assert np.isnan(v[:2]).all() and np.isfinite(v[2:]).all()
    assert np.isnan(ewma_vol(np.full(4, np.nan), lam=0.94, init_obs=20, first=0)).all()


def test_total_exposure_can_differ_from_sign_but_stays_within_the_cap(setup):
    """With h > 1, opposite sleeves of different size no longer cancel (the report says so)."""
    prices, _, _ = setup
    h = 5
    fc = forecast_series(prices, np.tile([0.01, 0.01, -0.01, -0.01, 0.0], 30), first_target=40)
    vol = pd.Series(np.tile([0.001, 0.001, 0.5, 0.5, 0.001], 30), index=fc.index)
    sign = run(prices, fc, h=h)
    sized = run(prices, fc, vol, h=h, sizing="vol_target", max_leverage=1.0)
    cancel = sign.ledger["position"].abs() < 1e-12                         # sign-only sleeves cancel
    assert cancel.sum() > 10
    assert sized.ledger.loc[cancel, "position"].abs().max() > 0.3          # sized ones do not
    assert sized.ledger["position"].abs().max() <= 1.0 + 1e-12
