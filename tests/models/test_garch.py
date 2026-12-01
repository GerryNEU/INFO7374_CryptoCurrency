"""GARCH(1,1) forecaster (spec 003): helpers, US1–US4 and edge cases."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.models.garch import initial_variance, garch_filter, multi_step_variance

# --- helpers ---------------------------------------------------------------------------------

W, A, B = 1e-5, 0.08, 0.90


@pytest.mark.parametrize("mode, expected", [
    ("unconditional", W / (1 - A - B)),
    ("guideline", W / (1 - A)),
])
def test_initial_variance_formulas(mode, expected):
    v, fb = initial_variance(W, A, B, mode=mode, tol=1e-6, fallback=123.0)
    assert v == pytest.approx(expected, rel=1e-12)
    assert fb is False


@pytest.mark.parametrize("mode", ["unconditional", "guideline"])
def test_initial_variance_fallback_on_degenerate_denominator(mode):
    alpha = 1.0 if mode == "guideline" else 0.3
    beta = 0.0 if mode == "guideline" else 0.7
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # no RuntimeWarning may escape
        assert initial_variance(W, alpha, beta, mode=mode, tol=1e-6, fallback=7.0) == (7.0, True)
        a2, b2 = ((1 - 5e-7), 0.0) if mode == "guideline" else (0.3, 0.7 - 5e-7)
        assert initial_variance(W, a2, b2, mode=mode, tol=1e-6, fallback=7.0) == (7.0, True)


def test_initial_variance_fallback_on_non_positive_value():
    assert initial_variance(-1e-5, A, B, mode="unconditional", tol=1e-6, fallback=2.0) == (2.0, True)
    assert initial_variance(np.inf, A, B, mode="guideline", tol=1e-6, fallback=2.0) == (2.0, True)


def test_garch_filter_matches_hand_recursion():
    mu, r = 0.001, np.array([0.01, -0.02, 0.005, 0.03, -0.01])
    s2_start, e_start = 2e-4, 0.015
    s1 = garch_filter(r, mu, W, A, B, s2_start, e_start)
    s2 = W + A * e_start**2 + B * s2_start
    expected = []
    for x in r:
        s2 = W + A * (x - mu) ** 2 + B * s2
        expected.append(s2)
    np.testing.assert_allclose(s1, expected, rtol=1e-14)


def test_garch_filter_missing_return_takes_expected_step():
    mu, s2_start = 0.0, 2e-4
    s1 = garch_filter(np.array([0.01, np.nan, 0.02]), mu, W, A, B, s2_start, None)
    s2_0 = W + (A + B) * s2_start                      # resid_start=None → expected step
    s1_0 = W + A * 0.01**2 + B * s2_0
    s1_1 = W + (A + B) * s1_0                          # NaN return → expected step
    s1_2 = W + A * 0.02**2 + B * s1_1
    np.testing.assert_allclose(s1, [s1_0, s1_1, s1_2], rtol=1e-14)
    assert np.isfinite(s1).all()


def test_multi_step_variance_h1_is_identity():
    s1 = np.array([1e-4, 3e-4])
    v, S = multi_step_variance(s1, W, A + B, 1)
    np.testing.assert_array_equal(v, s1)
    np.testing.assert_array_equal(S, s1)


def test_multi_step_variance_closed_form_and_sum():
    phi, s1 = A + B, np.array([1e-4, 2e-3])
    V = W / (1 - phi)
    for h in (2, 5, 10):
        v, S = multi_step_variance(s1, W, phi, h)
        np.testing.assert_allclose(v, V + phi ** (h - 1) * (s1 - V), rtol=1e-12)
        total = sum(V + phi ** (k - 1) * (s1 - V) for k in range(1, h + 1))
        np.testing.assert_allclose(S, total, rtol=1e-12)


def test_multi_step_variance_integrated_case():
    s1 = np.array([1e-4])
    v, S = multi_step_variance(s1, W, 1.0, 10)
    np.testing.assert_allclose(v, s1 + 9 * W, rtol=1e-12)
    np.testing.assert_allclose(S, sum(s1 + (k - 1) * W for k in range(1, 11)), rtol=1e-12)


# --- US1 -------------------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.data.errors import NotFittedError  # noqa: E402
from src.models.base import check_conformance  # noqa: E402
from src.models.garch import GarchFitError, GarchForecaster  # noqa: E402
from tests.conftest import load_fixture  # noqa: E402
from tests.models.garch_sim import returns_frame, simulate_garch  # noqa: E402

TRUE = dict(mu=5e-4, omega=1e-5, alpha=0.08, beta=0.90)
N_TRAIN = 2500


def split(df: pd.DataFrame, n_train: int = N_TRAIN) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df.iloc[:n_train], df.iloc[n_train:]


@pytest.fixture(scope="module")
def sim_df() -> pd.DataFrame:
    return returns_frame(simulate_garch(3000, seed=7, **TRUE))


@pytest.fixture(scope="module")
def fitted_ret(sim_df):
    train, _ = split(sim_df)
    return GarchForecaster("log_return", 1).fit(train)


def test_parameter_recovery_over_seeds():
    """SC-001: alpha, beta within ±0.05 and persistence within ±0.03 in ≥ 9 of 10 seeds."""
    good = 0
    for seed in range(10):
        train, _ = split(returns_frame(simulate_garch(3000, seed=seed, **TRUE)))
        st = GarchForecaster("log_return", 1).fit(train).fitted_
        good += (abs(st.alpha - TRUE["alpha"]) <= 0.05 and abs(st.beta - TRUE["beta"]) <= 0.05
                 and abs(st.persistence - (TRUE["alpha"] + TRUE["beta"])) <= 0.03)
    assert good >= 9


def test_conformance_log_return_h1(sim_df):
    train, test = split(sim_df)
    check_conformance(GarchForecaster("log_return", 1), train, test.iloc[:200])


def test_output_schema_and_values(sim_df, fitted_ret):
    _, test = split(sim_df)
    out = fitted_ret.predict(test)
    assert list(out.columns) == ["y_pred", "sigma", "lower", "upper"]
    assert out.index.equals(test.index)
    assert out.attrs == {"model": "garch", "target": "log_return", "horizon": 1}
    assert np.isfinite(out.to_numpy()).all()
    np.testing.assert_allclose(out["y_pred"], fitted_ret.fitted_.mu, rtol=0, atol=0)
    assert (out["lower"] < out["y_pred"]).all() and (out["y_pred"] < out["upper"]).all()
    assert (out["sigma"] > 0).all()


def test_fit_is_deterministic(sim_df):
    train, test = split(sim_df)
    a = GarchForecaster("log_return", 1).fit(train).predict(test)
    b = GarchForecaster("log_return", 1).fit(train).predict(test)
    pd.testing.assert_frame_equal(a, b)


def test_sigma_reacts_to_shocks(sim_df, fitted_ret):
    _, test = split(sim_df)
    test = test.iloc[:50].copy()
    sd = float(np.sqrt(fitted_ret.fitted_.long_run_variance))
    calm, shocked = test.copy(), test.copy()
    calm.iloc[20, calm.columns.get_loc("log_return")] = 0.0
    shocked.iloc[20, shocked.columns.get_loc("log_return")] = 10 * sd
    s_calm = fitted_ret.predict(calm)["sigma"].iloc[21]
    s_shock = fitted_ret.predict(shocked)["sigma"].iloc[21]
    assert s_shock > 2 * s_calm
    np.testing.assert_array_equal(fitted_ret.predict(calm)["sigma"].iloc[:21],
                                  fitted_ret.predict(shocked)["sigma"].iloc[:21])


def test_sigma_decays_toward_long_run_level_when_calm(sim_df, fitted_ret):
    _, test = split(sim_df)
    st = fitted_ret.fitted_
    calm = test.iloc[:60].copy()
    calm.iloc[0, calm.columns.get_loc("log_return")] = 10 * np.sqrt(st.long_run_variance)
    calm.iloc[1:, calm.columns.get_loc("log_return")] = st.mu          # zero residuals after
    sigma = fitted_ret.predict(calm)["sigma"].to_numpy()[1:]
    assert (np.diff(sigma) < 0).all()
    assert sigma[-1] > 0 and sigma[0] > np.sqrt(st.long_run_variance)


def test_one_step_coverage(sim_df, fitted_ret):
    """SC-002: 95 % one-step coverage within [0.92, 0.98] over ≥ 500 test rows."""
    _, test = split(sim_df)
    out = fitted_ret.predict(test)
    y = test["log_return"]
    hit = ((y >= out["lower"]) & (y <= out["upper"])).mean()
    assert len(test) >= 500
    assert 0.92 <= hit <= 0.98


def test_filter_reproduces_arch_conditional_variance(sim_df, fitted_ret):
    st = fitted_ret.fitted_
    train, _ = split(sim_df)
    r = train["log_return"].to_numpy()
    phi = st.alpha + st.beta
    bc = (st.init_variance - st.omega) / phi            # arch's backcast for sigma2[0] = init_variance
    s1 = garch_filter(r, st.mu, st.omega, st.alpha, st.beta, bc, None)
    sigma2 = np.concatenate([[st.omega + phi * bc], s1[:-1]])
    np.testing.assert_allclose(sigma2, st.conditional_volatility.to_numpy() ** 2, rtol=1e-8)


def test_outputs_are_raw_units(sim_df, fitted_ret):
    _, test = split(sim_df)
    sigma = fitted_ret.predict(test)["sigma"]
    assert 1e-3 < sigma.median() < 1e-1                # ~1.6e-2, not ~1.6 (scale=100 must not leak)
    st = fitted_ret.fitted_
    assert st.omega == pytest.approx(TRUE["omega"], rel=1.0)
    assert abs(st.mu) < 5e-3


def test_student_t_nu_recovery():
    for seed in range(10):
        train, _ = split(returns_frame(simulate_garch(3000, nu=6.0, seed=100 + seed, **TRUE)))
        nu = GarchForecaster("log_return", 1, dist="t").fit(train).fitted_.nu
        assert abs(nu - 6.0) <= 3.0


def test_student_t_quantile_and_conformance(sim_df, fitted_ret):
    assert fitted_ret.fitted_.nu is None
    train, test = split(sim_df)
    m = GarchForecaster("log_return", 1, dist="t").fit(train)
    nu = m.fitted_.nu
    out = m.predict(test)
    q = stats.t.ppf(0.975, nu) * np.sqrt((nu - 2) / nu)
    np.testing.assert_allclose((out["upper"] - out["y_pred"]) / out["sigma"], q, rtol=1e-10)
    q_norm = (fitted_ret.predict(test)["upper"] - fitted_ret.fitted_.mu) / fitted_ret.predict(test)["sigma"]
    np.testing.assert_allclose(q_norm, stats.norm.ppf(0.975), rtol=1e-10)
    check_conformance(GarchForecaster("log_return", 1, dist="t"), train, test.iloc[:100])


# --- US1 edge cases ----------------------------------------------------------------------------

def test_too_few_observations(sim_df):
    with pytest.raises(GarchFitError, match=r"250.*\b100\b"):
        GarchForecaster("log_return", 1).fit(sim_df.iloc[:100])


def test_constant_returns_rejected(sim_df):
    flat = sim_df.iloc[:400].copy()
    flat["log_return"] = 0.001
    with pytest.raises(GarchFitError, match="constant"):
        GarchForecaster("log_return", 1).fit(flat)


def test_optimizer_failure_raises(monkeypatch, sim_df):
    import src.models.garch as garch_mod
    fake = SimpleNamespace(convergence_flag=4,
                           optimization_result=SimpleNamespace(message="Iteration limit reached"))
    monkeypatch.setattr(garch_mod.ConstantMean, "fit", lambda self, **kw: fake)
    with pytest.raises(GarchFitError, match="Iteration limit reached"):
        GarchForecaster("log_return", 1).fit(sim_df.iloc[:N_TRAIN])


def test_arch_warning_is_captured(monkeypatch, sim_df):
    import src.models.garch as garch_mod
    original = garch_mod.ConstantMean.fit

    def noisy_fit(self, **kw):
        warnings.warn("synthetic optimizer warning", UserWarning)
        return original(self, **kw)

    monkeypatch.setattr(garch_mod.ConstantMean, "fit", noisy_fit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = GarchForecaster("log_return", 1).fit(sim_df.iloc[:N_TRAIN])
    assert any("synthetic optimizer warning" in w for w in m.fitted_.warnings)


def test_missing_returns(sim_df):
    train, test = split(sim_df)
    train, test = train.copy(), test.copy()
    col = train.columns.get_loc("log_return")
    train.iloc[0, col] = np.nan
    train.iloc[700, col] = np.nan
    m = GarchForecaster("log_return", 1).fit(train)
    assert m.fitted_.n_obs == N_TRAIN - 2
    test.iloc[[3, 4, 50], test.columns.get_loc("log_return")] = np.nan
    out = m.predict(test)
    assert np.isfinite(out.to_numpy()).all()


def test_predict_before_fit(sim_df):
    m = GarchForecaster("log_return", 1)
    with pytest.raises(NotFittedError):
        m.predict(sim_df)
    with pytest.raises(NotFittedError):
        _ = m.fitted_


def test_fx_scale_fits_without_warning_escaping():
    eur = returns_frame(simulate_garch(1500, mu=0.0, omega=2e-7, alpha=0.04, beta=0.94, seed=3),
                        calendar="weekday", p0=1.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = GarchForecaster("log_return", 1).fit(eur.iloc[:1200])
        out = m.predict(eur.iloc[1200:])
    assert np.isfinite(out.to_numpy()).all()
    assert 1e-3 < out["sigma"].median() < 2e-2


# --- US2 -------------------------------------------------------------------------------------

from src.models.garch import GarchForecastError  # noqa: E402


@pytest.fixture(scope="module")
def fitted_px(sim_df):
    train, _ = split(sim_df)
    return GarchForecaster("price", 1).fit(train)


def test_price_formulas_h1(sim_df, fitted_px):
    train, test = split(sim_df)
    st = fitted_px.fitted_
    out = fitted_px.predict(test)
    assert out.attrs == {"model": "garch", "target": "price", "horizon": 1}
    origin = np.concatenate([[train["close"].iloc[-1]], test["close"].to_numpy()[:-1]])
    np.testing.assert_allclose(out["y_pred"], origin * np.exp(st.mu), rtol=1e-12)
    # cumulative variance for h = 1 is the one-step variance from the return model
    ret = GarchForecaster("log_return", 1).fit(train).predict(test)
    S = ret["sigma"].to_numpy() ** 2
    q = stats.norm.ppf(0.975)
    np.testing.assert_allclose(out["lower"], origin * np.exp(st.mu - q * np.sqrt(S)), rtol=1e-10)
    np.testing.assert_allclose(out["upper"], origin * np.exp(st.mu + q * np.sqrt(S)), rtol=1e-10)
    m = np.log(origin) + st.mu
    np.testing.assert_allclose(out["sigma"], np.exp(m + S / 2) * np.sqrt(np.expm1(S)), rtol=1e-10)
    assert (out["lower"] < out["y_pred"]).all() and (out["y_pred"] < out["upper"]).all()


def test_price_path_is_a_drift_line(sim_df):
    train, test = split(sim_df)
    for h in (1, 5):
        m = GarchForecaster("price", h).fit(train)
        out = m.predict(test)
        ratio = (out["y_pred"] / test["close"].shift(h)).iloc[h:]
        np.testing.assert_allclose(ratio, np.exp(h * m.fitted_.mu), rtol=1e-12)


def test_price_interval_wider_when_volatile(sim_df, fitted_px):
    _, test = split(sim_df)
    test = test.iloc[:80].copy()
    col = test.columns.get_loc("log_return")
    test.iloc[:40, col] = fitted_px.fitted_.mu                 # calm stretch
    test.iloc[40:45, col] = [0.08, -0.09, 0.07, -0.08, 0.1]    # volatile burst
    out = fitted_px.predict(test)
    rel = (out["upper"] - out["lower"]) / out["y_pred"]
    assert rel.iloc[41:50].mean() > 2 * rel.iloc[30:40].mean()


def test_conformance_price_h1(sim_df):
    train, test = split(sim_df)
    check_conformance(GarchForecaster("price", 1), train, test.iloc[:200])


def test_non_positive_origin_close_falls_back_to_last_positive():
    cl = load_fixture("cl_negative")
    df = pd.DataFrame({"close": cl["close"]})
    bad = np.where(df["close"] <= 0)[0]
    assert len(bad) > 0
    train, test = df.iloc[:20], df.iloc[20:]
    m = GarchForecaster("price", 1, min_train_obs=15).fit(train)
    out = m.predict(test)
    assert np.isfinite(out.to_numpy()).all()
    i = int(bad[0]) - 20 + 1                                   # forecast whose origin is the bad close
    last_positive = df["close"].iloc[: bad[0]][df["close"].iloc[: bad[0]] > 0].iloc[-1]
    assert out["y_pred"].iloc[i] == pytest.approx(last_positive * np.exp(m.fitted_.mu), rel=1e-12)


def test_no_positive_origin_close_raises(sim_df):
    train, test = split(sim_df)
    train, test = train.copy(), test.iloc[:10].copy()
    m = GarchForecaster("price", 1).fit(train)
    object.__setattr__(m.fitted_, "tail_close", np.array([np.nan]))
    test["close"] = -1.0
    with pytest.raises(GarchForecastError, match=str(test.index[0].date())):
        m.predict(test)


def test_returns_derived_from_close_when_no_log_return_column(sim_df):
    train, test = split(sim_df)
    # diff(log(close)) leaves the first training return missing; give the explicit frame the same gap
    explicit = train.copy()
    explicit.iloc[0, explicit.columns.get_loc("log_return")] = np.nan
    full = GarchForecaster("price", 1).fit(explicit).predict(test)
    close_only = GarchForecaster("price", 1).fit(train[["close"]]).predict(test[["close"]])
    pd.testing.assert_frame_equal(full, close_only, rtol=1e-6)   # optimizer rounding only


# --- US3 -------------------------------------------------------------------------------------

from src.data.errors import ConfigError  # noqa: E402


@pytest.mark.parametrize("mode", ["unconditional", "guideline"])
def test_first_in_sample_variance_matches_formula(sim_df, mode):
    """SC-004: |sigma_1² / formula(θ̂) − 1| < 1e-6 under each convention (US3-1, US3-2)."""
    train, _ = split(sim_df)
    st = GarchForecaster("log_return", 1, init_variance=mode).fit(train).fitted_
    formula = st.omega / (1 - st.alpha - st.beta) if mode == "unconditional" else st.omega / (1 - st.alpha)
    assert st.init_variance_mode == mode
    assert st.init_fallback is False
    assert abs(st.init_variance / formula - 1) < 1e-6
    assert abs(st.conditional_volatility.iloc[0] ** 2 / formula - 1) < 1e-6


def test_guideline_start_is_smaller_than_unconditional(sim_df):
    train, _ = split(sim_df)
    unc = GarchForecaster("log_return", 1).fit(train).fitted_
    gl = GarchForecaster("log_return", 1, init_variance="guideline").fit(train).fitted_
    assert unc.init_variance_mode == "unconditional"                 # default (US3-4)
    assert gl.conditional_volatility.iloc[0] < unc.conditional_volatility.iloc[0]
    assert gl.init_variance < unc.init_variance / 3                   # β ≈ 0.9 → several times smaller


def test_invalid_convention_rejected_at_build():
    with pytest.raises(ConfigError, match="unconditional"):
        GarchForecaster("log_return", 1, init_variance="ARCH")


def test_fallback_to_sample_variance_is_recorded(sim_df):
    """FR-007: a degenerate denominator (here forced via init_denominator_tol) falls back."""
    train, _ = split(sim_df)
    st = GarchForecaster("log_return", 1, init_denominator_tol=0.5).fit(train).fitted_
    assert st.init_fallback is True
    assert st.init_variance == pytest.approx(float(np.var(train["log_return"].to_numpy())), rel=1e-12)
    assert st.conditional_volatility.iloc[0] ** 2 == pytest.approx(st.init_variance, rel=1e-6)
    assert st.long_run_variance is None                               # 1 − persistence < tol
    out = GarchForecaster("log_return", 5, init_denominator_tol=0.5).fit(train).predict(sim_df.iloc[N_TRAIN:])
    assert np.isfinite(out.to_numpy()).all()


# --- US4 -------------------------------------------------------------------------------------

@pytest.mark.parametrize("dist", ["normal", "t"])
@pytest.mark.parametrize("h", [1, 5, 10])
@pytest.mark.parametrize("target", ["log_return", "price"])
def test_conformance_all_targets_horizons(sim_df, target, h, dist):
    """SC-003 / US4-1: contract + perturbation leakage test for 2 targets × 3 horizons × 2 dists."""
    train, test = split(sim_df)
    check_conformance(GarchForecaster(target, h, dist=dist), train, test.iloc[:120])
    out = GarchForecaster(target, h, dist=dist).fit(train).predict(test.iloc[:120])
    assert out.attrs["horizon"] == h
    assert np.isfinite(out.to_numpy()).all()


def test_multi_step_variance_matches_arch_analytic_forecast(sim_df):
    train, _ = split(sim_df)
    m = GarchForecaster("log_return", 10).fit(train)
    st, s = m.fitted_, m.config.scale
    v = [multi_step_variance(st.tail_s1[-1:], st.omega, st.persistence, k)[0][0] for k in range(1, 11)]
    arch_v = m._arch_result.forecast(horizon=10, method="analytic", reindex=False).variance.iloc[-1]
    np.testing.assert_allclose(v, arch_v.to_numpy() / s**2, rtol=1e-6)


def test_variance_reverts_toward_long_run_from_high_origin(sim_df):
    train, test = split(sim_df)
    test = test.iloc[:40].copy()
    st = GarchForecaster("log_return", 1).fit(train).fitted_
    test.iloc[25, test.columns.get_loc("log_return")] = 12 * np.sqrt(st.long_run_variance)
    one = GarchForecaster("log_return", 1).fit(train).predict(test)["sigma"] ** 2
    ten = GarchForecaster("log_return", 10).fit(train).predict(test)["sigma"] ** 2
    s1_origin = one.iloc[26]                          # one-step variance formed at the shocked origin
    v10 = ten.iloc[35]                                # 10-step forecast from that same origin
    assert st.long_run_variance < v10 < s1_origin


def test_price_interval_widens_with_horizon(sim_df):
    train, test = split(sim_df)
    w = {}
    for h in (1, 10):
        out = GarchForecaster("price", h).fit(train).predict(test)
        w[h] = (out["upper"] - out["lower"]) / out["y_pred"]
    # same origin o: h=1 row o+1 vs h=10 row o+10
    for o in (0, 50, 200):
        assert w[10].iloc[o + 10] > w[1].iloc[o + 1]


def test_first_h_rows_use_training_tails(sim_df):
    train, test = split(sim_df)
    for h in (5, 10):
        m = GarchForecaster("price", h).fit(train)
        st = m.fitted_
        assert len(st.tail_s1) == h and len(st.tail_close) == h
        out = m.predict(test)
        np.testing.assert_allclose(out["y_pred"].iloc[:h],
                                   train["close"].iloc[-h:].to_numpy() * np.exp(h * st.mu), rtol=1e-12)


def test_training_set_shorter_than_horizon_rejected():
    df = returns_frame(simulate_garch(30, seed=1, **TRUE))
    with pytest.raises(GarchFitError, match="horizon=40"):
        GarchForecaster("log_return", 40, min_train_obs=10).fit(df)


# --- performance -----------------------------------------------------------------------------

def test_fit_and_predict_2000_rows_under_5s():
    """SC-006."""
    import time

    df = returns_frame(simulate_garch(2300, seed=11, **TRUE))
    t0 = time.perf_counter()
    for target in ("log_return", "price"):
        GarchForecaster(target, 10).fit(df.iloc[:2000]).predict(df.iloc[2000:])
    assert time.perf_counter() - t0 < 5.0
