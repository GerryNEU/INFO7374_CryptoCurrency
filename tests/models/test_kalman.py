"""Tests for the Kalman filter forecaster (spec 004; quickstart.md scenario keywords in test names)."""

from __future__ import annotations

import inspect
import time
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents

import src.models.kalman as kalman_module
from src.data.errors import ConfigError
from src.models.base import NotFittedError, check_conformance
from src.models.kalman import (FittedKalman, KalmanConfig, KalmanConvergenceWarning, KalmanForecaster,
                               load_kalman_config)
from src.models.naive import NaiveForecaster
from src.validation import compare_models
from tests.models._kalman_sim import (as_frame, as_price_frame, simulate_local_level,
                                      simulate_local_linear_trend, split)

TARGETS = ("price", "log_return")
HORIZONS = (1, 5, 10)
STATE_MODELS = ("local_level", "local_linear_trend")
DEFAULTS = dict(state_model="local_level", price_space="log", interval_level=0.95,
                min_train_size=30, maxiter=200)


def make(target="price", horizon=1, **kw) -> KalmanForecaster:
    """A forecaster with every setting given explicitly (the config file is not read)."""
    return KalmanForecaster(target, horizon, **{**DEFAULTS, **kw})


def price_frame(n=360, seed=1, q=1e-4, h=2.5e-5, level=np.log(30_000.0)) -> pd.DataFrame:
    return as_price_frame(simulate_local_level(n, q, h, seed, start_level=level))


def trend_price_frame(n=360, seed=2) -> pd.DataFrame:
    y = np.log(100.0) + simulate_local_linear_trend(n, q_level=1e-4, q_slope=1e-6, h=2.5e-5, seed=seed)
    return as_price_frame(y)


FRAME = price_frame()
TRAIN, TEST = split(FRAME, 300)
TRAIN_LR = TRAIN.iloc[1:]  # the first log return is NaN; keep both forms covered elsewhere


# ============================================================================ config (US5, FR-021/022)

def test_config_shipped_file_loads_to_defaults():
    assert load_kalman_config() == KalmanConfig(**DEFAULTS)


@pytest.mark.parametrize("key,value", [
    ("state_model", "arima"), ("price_space", "sqrt"), ("interval_level", 1.0),
    ("interval_level", 0), ("interval_level", "high"), ("min_train_size", 0),
    ("min_train_size", 2.5), ("maxiter", 0), ("maxiter", True),
])
def test_config_invalid_value_names_key(tmp_config_dir, key, value):
    tmp_config_dir.set("models/kalman.yaml", key, value)
    with pytest.raises(ConfigError, match=f"models/kalman.yaml: {key}:"):
        load_kalman_config()


def test_config_unknown_state_model_lists_allowed(tmp_config_dir):
    tmp_config_dir.set("models/kalman.yaml", "state_model", "arima")
    with pytest.raises(ConfigError, match="local_level.*local_linear_trend"):
        KalmanForecaster.from_config("price")


def test_config_unknown_key_rejected(tmp_config_dir):
    tmp_config_dir.set("models/kalman.yaml", "smoothing", True)
    with pytest.raises(ConfigError, match="unknown key"):
        load_kalman_config()


def test_config_missing_key_and_file(tmp_config_dir):
    content = tmp_config_dir.read("models/kalman.yaml")
    del content["maxiter"]
    tmp_config_dir.write("models/kalman.yaml", content)
    with pytest.raises(ConfigError, match="maxiter: missing"):
        load_kalman_config()
    (tmp_config_dir.dir / "models" / "kalman.yaml").unlink()
    with pytest.raises(ConfigError, match="file not found"):
        load_kalman_config()


def test_config_overrides_win_and_full_overrides_skip_file(tmp_config_dir):
    tmp_config_dir.set("models/kalman.yaml", "interval_level", 0.8)
    m = KalmanForecaster.from_config("price", state_model="local_linear_trend")
    assert m.config.state_model == "local_linear_trend" and m.config.interval_level == 0.8
    assert m.horizon == 1  # from experiment.yaml
    (tmp_config_dir.dir / "models" / "kalman.yaml").unlink()
    assert make().config == KalmanConfig(**DEFAULTS)  # every key given: file not read


@pytest.mark.parametrize("kw", [{"state_model": "x"}, {"interval_level": 1.5}, {"maxiter": -1}])
def test_config_invalid_override_raises_value_error(kw):
    with pytest.raises(ValueError, match=list(kw)[0]):
        KalmanForecaster("price", 1, **kw)


def test_config_summary_before_fit_raises():
    with pytest.raises(NotFittedError):
        make().summary


# ============================================================================ US1: local level, both targets

@pytest.mark.filterwarnings("ignore:non-positive price")
@pytest.mark.parametrize("target", TARGETS)
def test_conformance_local_level_h1(target):
    check_conformance(make(target, 1), TRAIN, TEST)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        make().predict(TEST)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("price_space", ["log", "level"])
def test_output_schema_and_invariants(target, price_space):
    m = make(target, 1, price_space=price_space).fit(TRAIN)
    out = m.predict(TEST)
    assert list(out.columns) == ["y_pred", "sigma", "lower", "upper"]
    assert out.attrs == {"model": "kalman", "target": target, "horizon": 1}
    assert np.isfinite(out.to_numpy()).all()
    assert (out["sigma"] > 0).all()
    assert (out["lower"] <= out["y_pred"]).all() and (out["y_pred"] <= out["upper"]).all()


@pytest.mark.parametrize("target,price_space", [("log_return", "log"), ("price", "level")])
@pytest.mark.parametrize("level", [0.8, 0.95])
def test_symmetric_interval_width_matches_level(target, price_space, level):
    out = make(target, 1, price_space=price_space, interval_level=level).fit(TRAIN).predict(TEST)
    q = norm.ppf((1 + level) / 2)
    np.testing.assert_allclose(out["upper"] - out["y_pred"], q * out["sigma"], rtol=1e-10)
    np.testing.assert_allclose(out["y_pred"] - out["lower"], q * out["sigma"], rtol=1e-10)


def test_log_space_price_is_lognormal_median_and_quantiles():
    m = make("price", 1).fit(TRAIN)
    out = m.predict(TEST)
    mu, s = np.log(out["y_pred"]), (np.log(out["upper"]) - np.log(out["lower"])) / (2 * norm.ppf(0.975))
    np.testing.assert_allclose(np.log(out["upper"]) - mu, mu - np.log(out["lower"]), rtol=1e-9)
    np.testing.assert_allclose(out["sigma"], np.sqrt(np.expm1(s ** 2) * np.exp(2 * mu + s ** 2)), rtol=1e-9)
    assert (out["upper"] - out["y_pred"] > out["y_pred"] - out["lower"]).all()  # asymmetric


def test_fit_does_not_mutate_train_and_summary_fields():
    train = TRAIN.copy(deep=True)
    m = make("price", 1).fit(train)
    pd.testing.assert_frame_equal(train, TRAIN)
    s = m.summary
    assert isinstance(s, FittedKalman)
    assert s.state_model == "local_level" and s.observed == "log_price"
    assert set(s.params) == {"sigma2_irregular", "sigma2_level"}
    assert np.isfinite(s.loglike) and isinstance(s.converged, bool)
    assert s.n_obs == len(TRAIN) and s.train_end == TRAIN.index[-1] and s.scale > 0
    assert make("log_return", 1).fit(TRAIN).summary.observed == "log_return"
    assert make("price", 1, price_space="level").fit(TRAIN).summary.observed == "price"


def test_compare_models_runs_against_naive():
    df = price_frame(n=420, seed=3)
    result = compare_models([make("price", 1)], df, asset="SIM", train_size=200, test_size=50)
    assert set(result.table.index) == {"kalman", result.baseline_label}
    for label in ("kalman", result.baseline_label):
        fm = result.results[label].fold_metrics
        assert len(fm) >= 3 and fm["rmse"].notna().all()
    assert np.isfinite(result.table.loc["kalman", "rmse_ratio"])


# ============================================================================ US2: filtered only (leakage)

@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("horizon", HORIZONS)
def test_leak_append_rows_bit_for_bit(target, horizon):
    m = make(target, horizon).fit(TRAIN)
    short, full = m.predict(TEST.iloc[:30]), m.predict(TEST)
    assert np.array_equal(short.to_numpy(), full.iloc[:30].to_numpy())


@pytest.mark.parametrize("horizon", HORIZONS)
def test_leak_perturbation_all_columns(horizon):
    m = make("price", horizon).fit(TRAIN)
    ref = m.predict(TEST)
    rng = np.random.default_rng(0)
    for i in (0, horizon - 1, horizon, 25, len(TEST) - 1):
        cut = max(i - horizon + 1, 0)
        pert = TEST.copy(deep=True)
        pert.iloc[cut:, :] = pert.iloc[cut:, :].to_numpy() * rng.uniform(0.5, 1.5, pert.iloc[cut:, :].shape)
        assert np.array_equal(m.predict(pert).iloc[i].to_numpy(), ref.iloc[i].to_numpy()), i


def test_leak_parameters_immutable_after_predict():
    m = make("price", 5).fit(TRAIN)
    before = dict(m.summary.params)
    m.predict(TEST)
    m.predict(TEST.iloc[10:40])
    m.standardized_innovations(TEST)
    assert m.summary.params == before


def test_leak_train_side_causality():
    m = make("price", 1).fit(TRAIN)
    pert = TRAIN.copy(deep=True)
    pert.iloc[-20:, pert.columns.get_loc("close")] *= 1.5
    a = m.standardized_innovations()
    b = m._filter(np.log(pert["close"].to_numpy()) / m.summary.scale)
    np.testing.assert_array_equal(m._filter(m._y_train).filtered_state[:, :-20], b.filtered_state[:, :-20])
    assert a.index.equals(TRAIN.index)


def test_smooth_spy_never_called(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("smoother was called")
    monkeypatch.setattr(MLEModel, "smooth", boom)
    for sm in STATE_MODELS:
        m = make("price", 5, state_model=sm).fit(TRAIN)
        m.predict(TEST)
        m.standardized_innovations()
        m.standardized_innovations(TEST)


def test_smooth_static_token_absent():
    assert "smooth" not in inspect.getsource(kalman_module).lower()


# ============================================================================ US3: multi-step horizons

@pytest.mark.filterwarnings("ignore:non-positive price")
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("horizon", (5, 10))
def test_conformance_local_level_horizon(target, horizon):
    check_conformance(make(target, horizon), TRAIN, TEST)


@pytest.mark.parametrize("target", TARGETS)
def test_horizon_sigma_increases(target):
    sig = [make(target, h).fit(TRAIN).predict(TEST)["sigma"].iloc[20] for h in HORIZONS]
    assert make(target, 1).fit(TRAIN).summary.params["sigma2_level"] > 0
    assert sig[0] < sig[1] < sig[2]


def test_horizon_short_test_window():
    out = make("price", 10).fit(TRAIN).predict(TEST.iloc[:8])
    assert len(out) == 8 and np.isfinite(out.to_numpy()).all()


def test_horizon_local_level_mean_is_filtered_level_and_h1_variance_is_F():
    m = make("price", 1, price_space="level").fit(TRAIN)
    out = m.predict(TEST)
    y = np.r_[m._y_train, TEST["close"].to_numpy() / m.summary.scale]
    res = UnobservedComponents(y, level="local level", use_exact_diffuse=True).filter(m._params)
    n = len(TRAIN)
    c = m.summary.scale
    np.testing.assert_allclose(out["y_pred"], res.filtered_state[0, n - 1:n - 1 + len(TEST)] * c, rtol=1e-12)
    np.testing.assert_allclose(out["sigma"] ** 2, res.forecasts_error_cov[0, 0, n:n + len(TEST)] * c ** 2, rtol=1e-9)


def test_horizon_origin_inside_diffuse_start_raises():
    tiny = TRAIN.iloc[:4]
    m = make("price", 10, min_train_size=3).fit(tiny)
    with pytest.raises(ValueError, match="too short for horizon 10"):
        m.predict(TEST)


# ============================================================================ US4: parameter recovery

# seed 11 at Q/H = 10: the exact MLE (plain statsmodels gives the same value) puts H at 0.68x the
# truth, a 32% miss. At high signal-to-noise H is weakly identified with n = 2000. The tolerance
# is not loosened and the seed is not swapped (research R10); the case is a strict xfail.
_WEAK_H = pytest.mark.xfail(strict=True, reason="seed 11, Q/H=10: MLE H is 0.68x the truth (32% > 25%)")


@pytest.mark.parametrize("seed", [11, 12, 13])
@pytest.mark.parametrize("snr", [0.1, 1.0, 10.0])
def test_recover_local_level(request, seed, snr):
    if (seed, snr) == (11, 10.0):
        request.applymarker(_WEAK_H)
    h = 1e-4
    q = snr * h
    df = as_frame(simulate_local_level(2000, q, h, seed), "log_return")
    p = make("log_return", 1).fit(df).summary.params
    for name, true in (("sigma2_irregular", h), ("sigma2_level", q)):
        assert abs(p[name] / true - 1) <= 0.25, f"seed={seed} snr={snr} {name}: {p[name]:.3g} vs {true:.3g}"


def test_recover_pure_random_walk_matches_naive():
    y = np.log(50.0) + simulate_local_level(2000, 1e-4, 0.0, seed=21)
    df = as_price_frame(y)
    train, test = split(df, 1800)
    m = make("price", 1, price_space="level").fit(train)
    p = m.summary.params
    assert p["sigma2_irregular"] < 0.05 * p["sigma2_level"]
    out = m.predict(test)
    naive = NaiveForecaster("price", 1).fit(train).predict(test)
    np.testing.assert_allclose(out["y_pred"], naive["y_pred"], rtol=2e-3)
    assert np.isfinite(out.to_numpy()).all() and (out["sigma"] > 0).all()


# ============================================================================ US5: local linear trend

@pytest.mark.filterwarnings("ignore:non-positive price")
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("horizon", HORIZONS)
def test_conformance_local_linear_trend_from_config(tmp_config_dir, target, horizon):
    tmp_config_dir.set("models/kalman.yaml", "state_model", "local_linear_trend")
    tmp_config_dir.set("experiment.yaml", "horizon", horizon)
    train, test = split(trend_price_frame(), 300)
    model = KalmanForecaster.from_config(target)
    assert model.config.state_model == "local_linear_trend" and model.horizon == horizon
    check_conformance(model, train, test)


def test_config_local_linear_trend_summary():
    train, _ = split(trend_price_frame(), 300)
    s = make("price", 1, state_model="local_linear_trend").fit(train).summary
    assert s.state_model == "local_linear_trend"
    assert set(s.params) == {"sigma2_irregular", "sigma2_level", "sigma2_trend"}
    assert np.isfinite(s.loglike) and isinstance(s.converged, bool) and s.n_obs == 300


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_recover_local_linear_trend(seed):
    h, ql, qs = 1.0, 1.0, 0.01
    df = as_frame(simulate_local_linear_trend(2000, ql, qs, h, seed), "close")
    p = make("price", 1, price_space="level", state_model="local_linear_trend").fit(df).summary.params
    assert abs(p["sigma2_irregular"] / h - 1) <= 0.25, f"seed={seed} H={p['sigma2_irregular']:.3g}"
    assert abs(p["sigma2_level"] / ql - 1) <= 0.25, f"seed={seed} level={p['sigma2_level']:.3g}"
    assert abs(p["sigma2_trend"] / qs - 1) <= 0.50, f"seed={seed} slope={p['sigma2_trend']:.3g}"


@pytest.mark.parametrize("h", HORIZONS)
def test_horizon_local_linear_trend_mean_is_level_plus_h_slope(h):
    train, test = split(trend_price_frame(), 300)
    m = make("price", h, price_space="level", state_model="local_linear_trend").fit(train)
    out = m.predict(test)
    y = np.r_[m._y_train, test["close"].to_numpy() / m.summary.scale]
    res = UnobservedComponents(y, level="local linear trend", use_exact_diffuse=True).filter(m._params)
    o = len(train) + np.arange(len(test)) - h
    expected = (res.filtered_state[0, o] + h * res.filtered_state[1, o]) * m.summary.scale
    np.testing.assert_allclose(out["y_pred"], expected, rtol=1e-12)


# ============================================================================ US6: innovations

def test_innovation_shape_and_missing():
    test = TEST.copy()
    test.iloc[5, test.columns.get_loc("close")] = np.nan
    m = make("price", 1).fit(TRAIN)
    tr, te = m.standardized_innovations(), m.standardized_innovations(test)
    assert tr.name == te.name == "innovation"
    assert tr.index.equals(TRAIN.index) and te.index.equals(test.index)
    assert np.isnan(tr.iloc[0]) and tr.iloc[1:].notna().all()  # diffuse start
    assert np.isnan(te.iloc[5]) and te.drop(te.index[5]).notna().all()


def test_innovation_distribution_near_standard_normal():
    df = as_frame(simulate_local_level(2600, 1e-4, 1e-4, seed=41), "log_return")
    train, test = split(df, 2000)
    z = make("log_return", 1).fit(train).standardized_innovations(test)
    assert abs(z.mean()) <= 0.1 and abs(z.var() - 1) <= 0.15


def test_innovation_causal():
    m = make("price", 1).fit(TRAIN)
    ref = m.standardized_innovations(TEST)
    pert = TEST.copy(deep=True)
    pert.iloc[20:, pert.columns.get_loc("close")] *= 3.0
    np.testing.assert_array_equal(m.standardized_innovations(pert).iloc[:20].to_numpy(), ref.iloc[:20].to_numpy())


def test_innovation_window_must_follow_training():
    m = make("price", 1).fit(TRAIN)
    with pytest.raises(ValueError, match="must start after the training window"):
        m.standardized_innovations(TRAIN.iloc[-10:])
    with pytest.raises(ValueError, match="must start after the training window"):
        m.predict(FRAME.iloc[250:])


def test_innovation_not_in_forecast_table_and_requires_fit():
    out = make("price", 1).fit(TRAIN).predict(TEST)
    assert not any("innov" in c for c in out.columns)
    with pytest.raises(NotFittedError):
        make().standardized_innovations()


# ============================================================================ edge cases (spec Edge Cases)

def test_edge_missing_values_in_train_and_test():
    train, test = TRAIN.copy(), TEST.copy()
    train.iloc[[10, 50, 51], train.columns.get_loc("close")] = np.nan
    test.iloc[[3, 4], test.columns.get_loc("close")] = np.nan
    m = make("price", 1).fit(train)
    assert m.summary.n_obs == len(train) - 3
    out = m.predict(test)
    assert np.isfinite(out.to_numpy()).all()
    assert out["sigma"].iloc[5] > out["sigma"].iloc[3]  # uncertainty grows across the gap


def test_edge_log_return_with_leading_nan():
    out = make("log_return", 1).fit(TRAIN).predict(TEST)  # TRAIN.log_return[0] is NaN
    assert np.isfinite(out.to_numpy()).all()


def test_edge_purge_rows_as_history():
    """Leading unscored rows (purge gap) are just more observed history for later forecasts."""
    m = make("price", 1).fit(TRAIN)
    with_purge = m.predict(TEST)
    assert np.array_equal(with_purge.iloc[:5].to_numpy(), m.predict(TEST.iloc[:5]).to_numpy())


def test_edge_train_too_short_and_constant():
    with pytest.raises(ValueError, match="at least 30 .* found 20"):
        make().fit(TRAIN.iloc[:20])
    const = TRAIN.copy()
    const["close"] = 100.0
    with pytest.raises(ValueError, match="constant"):
        make().fit(const)


def test_edge_non_positive_price_train_raises_test_warns():
    bad = TRAIN.copy()
    bad.iloc[100, bad.columns.get_loc("close")] = -5.0
    with pytest.raises(ValueError, match=f"{bad.index[100].date()}.*price_space: level"):
        make().fit(bad)
    make(price_space="level").fit(bad)  # level space accepts it
    m = make("price", 1).fit(TRAIN)
    ref = m.predict(TEST)
    test = TEST.copy()
    test.iloc[10, test.columns.get_loc("close")] = -1.0
    with pytest.warns(UserWarning, match="Treated as a missing observation"):
        out = m.predict(test)
    assert np.array_equal(out.iloc[:11].to_numpy(), ref.iloc[:11].to_numpy())
    assert np.isfinite(out.to_numpy()).all()


def test_edge_non_convergence_warns_and_returns():
    with pytest.warns(KalmanConvergenceWarning):
        m = make("price", 1, state_model="local_linear_trend", maxiter=1).fit(TRAIN)
    assert m.summary.converged is False
    assert np.isfinite(m.predict(TEST).to_numpy()).all()


@pytest.mark.parametrize("level", [1.1, 60_000.0])
def test_edge_wide_price_levels_default_config(level):
    df = price_frame(n=400, seed=5, q=4e-5 if level < 2 else 1.6e-3, h=1e-5, level=np.log(level))
    train, test = split(df, 340)
    with warnings.catch_warnings():
        warnings.simplefilter("error", KalmanConvergenceWarning)
        out = KalmanForecaster.from_config("price").fit(train).predict(test)
    rel = np.abs(out["y_pred"] / test["close"] - 1)
    assert np.isfinite(out.to_numpy()).all() and rel.median() < 0.05


# ============================================================================ polish: coverage, determinism, timing

def test_coverage_95_interval():
    df = as_frame(simulate_local_level(1300, 1e-4, 1e-4, seed=51), "log_return")
    train, test = split(df, 800)
    out = make("log_return", 1).fit(train).predict(test)
    y = test["log_return"]
    cover = ((y >= out["lower"]) & (y <= out["upper"])).mean()
    assert 0.92 <= cover <= 0.98, cover


def test_determinism_two_fits_identical():
    a, b = make("price", 5).fit(TRAIN), make("price", 5).fit(TRAIN)
    assert a.summary.params == b.summary.params
    assert np.array_equal(a.predict(TEST).to_numpy(), b.predict(TEST).to_numpy())


def test_timing_fit_2000_predict_30():
    df = price_frame(n=2030, seed=61)
    train, test = split(df, 2000)
    t0 = time.perf_counter()
    make("price", 1).fit(train).predict(test)
    assert time.perf_counter() - t0 < 5.0


# ============================================================================ review fixes

@pytest.mark.parametrize("seed", [2, 3, 4, 5, 6, 7])
def test_edge_boundary_variances_count_as_converged(seed):
    """White-noise returns put the level/slope variances on the zero boundary. Those fits are
    optimal (KKT), so they must not be flagged as non-converged."""
    rng = np.random.default_rng(seed)
    df = as_frame(rng.standard_t(4, 1400) * 0.02, "log_return")
    with warnings.catch_warnings():
        warnings.simplefilter("error", KalmanConvergenceWarning)
        m = make("log_return", 1, state_model="local_linear_trend").fit(df)
    assert m.summary.converged is True
    p = m.summary.params
    assert p["sigma2_trend"] < 1e-6 * p["sigma2_irregular"]


def test_edge_polish_improves_on_flagged_lbfgs():
    rng = np.random.default_rng(3)
    y = rng.standard_t(4, 1400) * 0.02
    m = make("log_return", 1, state_model="local_linear_trend").fit(as_frame(y, "log_return"))
    raw = UnobservedComponents(y / m.summary.scale, level="local linear trend", use_exact_diffuse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lbfgs_only = raw.fit(method="lbfgs", maxiter=200, disp=False, return_params=True)
    assert m.summary.loglike >= raw.filter(lbfgs_only).llf - 1e-9


def test_edge_empty_windows():
    m = make("price", 5).fit(TRAIN)
    out = m.predict(TEST.iloc[0:0])
    assert out.empty and list(out.columns) == ["y_pred", "sigma", "lower", "upper"]
    assert out.attrs == {"model": "kalman", "target": "price", "horizon": 5}
    z = m.standardized_innovations(TEST.iloc[0:0])
    assert z.empty and z.name == "innovation"


def test_config_hyperparams_record_resolved_settings(tmp_config_dir):
    tmp_config_dir.set("models/kalman.yaml", "state_model", "local_linear_trend")
    m = KalmanForecaster.from_config("price", interval_level=0.9)
    assert m.hyperparams == {**DEFAULTS, "state_model": "local_linear_trend", "interval_level": 0.9}
