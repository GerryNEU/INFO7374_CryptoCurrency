"""Variance baselines (spec 011, issue #17): hand values, causality and config."""

import numpy as np
import pandas as pd
import pytest

from src.data.errors import ConfigError
from src.models.base import check_conformance
from src.models.garch import GarchForecaster
from src.models.volatility import (EwmaVarianceForecaster, RollingVarianceForecaster, VarianceFitError,
                                   ewma_variance, load_volatility_config, rolling_variance)
from tests.models.test_base import TEST, TRAIN

BASELINES = [RollingVarianceForecaster, EwmaVarianceForecaster]


# ------------------------------------------------------------------------------- recursions

def test_rolling_variance_hand_values():
    r = np.array([0.1, -0.2, 0.3, np.nan, 0.1])
    out = rolling_variance(r, 2)
    expected = [0.01, (0.01 + 0.04) / 2, (0.04 + 0.09) / 2, 0.09, 0.01]   # NaN skipped
    np.testing.assert_allclose(out, expected)


def test_ewma_variance_hand_values():
    r = np.array([0.1, np.nan, -0.2])
    lam, v0 = 0.9, 0.02
    v1 = 0.9 * 0.02 + 0.1 * 0.01
    v3 = 0.9 * v1 + 0.1 * 0.04
    np.testing.assert_allclose(ewma_variance(r, lam, v0), [v1, v1, v3])    # NaN holds the state


# ----------------------------------------------------------------------------- forecasters

def _expected(model, h):
    """Variance forecast of every test row computed by hand from the full return series."""
    cfg = model.config
    r = np.concatenate([TRAIN["log_return"].to_numpy(), TEST["log_return"].to_numpy()])
    n_tr = len(TRAIN)
    if isinstance(model, RollingVarianceForecaster):
        one = [np.mean(r[max(0, t - cfg.rolling_window + 1):t + 1] ** 2) for t in range(len(r))]
    else:
        v = np.mean(r[:cfg.ewma_init_obs] ** 2)
        one = []
        for x in r:
            v = cfg.ewma_lambda * v + (1 - cfg.ewma_lambda) * x * x
            one.append(v)
    return np.array([one[n_tr + i - h] for i in range(len(TEST))])


@pytest.mark.parametrize("cls", BASELINES)
@pytest.mark.parametrize("h", [1, 3])
def test_values_match_hand_calculation(cls, h):
    model = cls("log_return", h)
    out = model.fit(TRAIN).predict(TEST)
    np.testing.assert_allclose(out["sigma"].to_numpy() ** 2, _expected(model, h), rtol=1e-12)
    assert list(out.columns) == ["y_pred", "sigma"]
    assert (out["y_pred"] == 0).all()
    assert out.attrs == {"model": cls.name, "target": "log_return", "horizon": h}


@pytest.mark.parametrize("cls", BASELINES)
@pytest.mark.parametrize("h", [1, 5])
def test_passes_conformance(cls, h):
    check_conformance(cls("log_return", h), TRAIN, TEST)


def _sigma_leak_check(make, h, train=TRAIN, test=TEST):
    """sigma at row i must not change when test rows from i - h + 1 on are perturbed, and must
    change when row i - h (the origin) is perturbed."""
    ref = make().fit(train).predict(test)["sigma"].to_numpy()
    rng = np.random.default_rng(0)
    for i in range(h, len(test), 7):
        later = test.copy()
        later.iloc[i - h + 1:, later.columns.get_loc("log_return")] += rng.normal(0, 0.05, len(test) - (i - h + 1))
        got = make().fit(train).predict(later)["sigma"].to_numpy()
        assert got[i] == pytest.approx(ref[i], rel=0, abs=1e-15), f"leak at position {i}"
        origin = test.copy()
        origin.iloc[i - h, origin.columns.get_loc("log_return")] = 0.5
        assert make().fit(train).predict(origin)["sigma"].iloc[i] != pytest.approx(ref[i])


@pytest.mark.parametrize("cls", BASELINES)
@pytest.mark.parametrize("h", [1, 3])
def test_sigma_uses_only_returns_up_to_origin(cls, h):
    _sigma_leak_check(lambda: cls("log_return", h), h)


def test_garch_sigma_obeys_the_same_rule():
    """The scoring compares like with like: GARCH sigma has the same information set."""
    _sigma_leak_check(lambda: GarchForecaster("log_return", 1, min_train_obs=30), 1)


@pytest.mark.parametrize("cls", BASELINES)
def test_price_target_rejected(cls):
    with pytest.raises(ValueError, match="only supports target 'log_return'"):
        cls("price", 1)


@pytest.mark.parametrize("cls", BASELINES)
def test_too_few_training_returns(cls):
    with pytest.raises(VarianceFitError, match="at least 20"):
        cls("log_return", 1).fit(TRAIN.iloc[:10])


def test_predict_before_fit():
    from src.models.base import NotFittedError
    with pytest.raises(NotFittedError):
        EwmaVarianceForecaster("log_return", 1).predict(TEST)


def test_ewma_seed_uses_training_window_only():
    m = EwmaVarianceForecaster("log_return", 1).fit(TRAIN)
    assert m._v0 == pytest.approx(np.mean(TRAIN["log_return"].to_numpy()[:20] ** 2))


# ------------------------------------------------------------------------------------ config

def test_default_config():
    cfg = load_volatility_config()
    b, e = cfg.baselines, cfg.evaluation
    assert (b.rolling_window, b.ewma_lambda, b.ewma_init_obs, b.min_train_obs) == (20, 0.94, 20, 20)
    assert e.assets[0] == "BTC-USD" and e.horizons == (1, 5, 10)
    assert e.models == ("garch",) and e.reference == "ewma" and e.price_source == "raw"


def test_overrides_reach_the_model():
    assert RollingVarianceForecaster("log_return", 1, rolling_window=5).config.rolling_window == 5


@pytest.mark.parametrize("path,value,match", [
    ("baselines.ewma_lambda", 1.0, "strictly between 0 and 1"),
    ("baselines.rolling_window", 0, "integer >= 1"),
    ("evaluation.reference", "garch", "must be one of"),
    ("evaluation.horizons", [1, 1], "duplicates"),
    ("evaluation.assets", [], "non-empty list"),
    ("evaluation.price_source", "clean", "must be one of"),
])
def test_invalid_config(tmp_config_dir, path, value, match):
    tmp_config_dir.set("volatility.yaml", path, value)
    with pytest.raises(ConfigError, match=match):
        load_volatility_config()


def test_unknown_key(tmp_config_dir):
    content = tmp_config_dir.read("volatility.yaml")
    content["baselines"]["window"] = 3
    tmp_config_dir.write("volatility.yaml", content)
    with pytest.raises(ConfigError, match="unknown key"):
        load_volatility_config()


def test_unknown_override():
    with pytest.raises(ConfigError, match="unknown override"):
        RollingVarianceForecaster("log_return", 1, window=3)


def test_missing_returns_are_skipped():
    test = TEST.copy()
    test.iloc[4, test.columns.get_loc("log_return")] = np.nan
    out = EwmaVarianceForecaster("log_return", 1).fit(TRAIN).predict(test)
    assert np.isfinite(out["sigma"]).all()
    assert out["sigma"].iloc[5] == pytest.approx(out["sigma"].iloc[4])     # state held over the gap
    assert isinstance(out.index, pd.DatetimeIndex)
