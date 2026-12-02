"""Statistics and hypothesis tests (spec 009 T015, T048; research R1, R12; SC-003)."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis import stats
from src.analysis.settings import load_analysis_settings
from src.analysis.stats import (UNDEFINED, acf_pacf, adf_test, arch_lm, jarque_bera, kpss_test,
                                ljung_box, return_summary, stationarity_table)
from tests.models.garch_sim import simulate_garch

ALPHA = 0.05


def white_noise(n: int, seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0, 0.02, n))


def random_walk(n: int, seed: int) -> pd.Series:
    return pd.Series(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, n)) + 10.0)


def garch(n: int, seed: int) -> pd.Series:
    return pd.Series(simulate_garch(n, mu=0.0, omega=1e-5, alpha=0.10, beta=0.85, seed=seed))


# --------------------------------------------------------------------------------- structure
def test_result_fields_and_reject_rule():
    r = adf_test(white_noise(500, 1), series="wn", regression="c", alpha=ALPHA)
    assert r.test == "adf" and r.series == "wn"
    assert r.reject == (r.p_value < ALPHA)
    assert isinstance(r.lag, int)
    assert r.params["regression"] == "c" and r.params["autolag"] == "AIC"


def test_p_equal_to_alpha_is_not_rejected(monkeypatch):
    monkeypatch.setattr(stats.sps, "jarque_bera",
                        lambda v: SimpleNamespace(statistic=3.0, pvalue=ALPHA))
    r = jarque_bera(white_noise(100, 2), series="x", alpha=ALPHA)
    assert r.p_value == ALPHA
    assert r.reject is False
    assert r.verdict == "normal"


def test_verdict_wording():
    rw, wn, g = random_walk(800, 3), white_noise(800, 3), garch(3000, 3)
    assert adf_test(wn, series="wn", regression="c", alpha=ALPHA).verdict == "stationary"
    assert kpss_test(rw, series="rw", regression="c", alpha=ALPHA).verdict == "non-stationary"
    lb = ljung_box(g, series="g", lags=[10], alpha=ALPHA, squared=True)[0]
    assert lb.test == "ljung_box_sq" and lb.series == "g^2" and lb.verdict == "autocorrelated"
    assert arch_lm(g, series="g", nlags=10, alpha=ALPHA).verdict == "ARCH effects"
    assert jarque_bera(g, series="g", alpha=ALPHA).verdict == "non-normal"


def test_kpss_bounded_pvalue_and_no_warning_escapes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = kpss_test(white_noise(800, 4), series="wn", regression="c", alpha=ALPHA)
    assert r.p_value_bounded is True        # white noise → p is clipped at 0.10
    assert r.p_value == pytest.approx(0.1)
    assert r.note


def test_too_few_observations_is_not_defined():
    x = white_noise(10, 5)
    for r in (adf_test(x, series="x", regression="c", alpha=ALPHA),
              kpss_test(x, series="x", regression="c", alpha=ALPHA),
              arch_lm(x, series="x", nlags=5, alpha=ALPHA),
              jarque_bera(x, series="x", alpha=ALPHA),
              *ljung_box(x, series="x", lags=[5, 10], alpha=ALPHA)):
        assert r.verdict == UNDEFINED
        assert r.note
        assert np.isnan(r.statistic) and np.isnan(r.p_value)
        assert r.reject is False


def test_nans_are_dropped_and_counted():
    x = white_noise(300, 6)
    x.iloc[[0, 5, 9]] = np.nan
    r = adf_test(x, series="x", regression="c", alpha=ALPHA)
    assert r.params["n_dropped"] == 3
    lb = ljung_box(x, series="x", lags=[5], alpha=ALPHA)[0]
    assert lb.params["n_dropped"] == 3


def test_acf_pacf_frame():
    out = acf_pacf(white_noise(400, 7), max_lag=20, alpha=ALPHA)
    assert list(out.columns) == ["acf", "acf_lo", "acf_hi", "pacf", "pacf_lo", "pacf_hi"]
    assert out.index[-1] == 20 and out.loc[0, "acf"] == pytest.approx(1.0)


def test_tests_frame_columns():
    df = stats.tests_frame(ljung_box(white_noise(300, 8), series="x", lags=[5, 10], alpha=ALPHA))
    assert len(df) == 2
    assert {"test", "series", "lag", "statistic", "p_value", "reject", "verdict"} <= set(df.columns)


def test_stationarity_table_rows_and_combined():
    settings = load_analysis_settings()
    lp = random_walk(1000, 11)
    lr = lp.diff()
    t = stationarity_table(lp, lr, settings)
    assert list(zip(t["series"], t["test"])) == [("log_price", "adf"), ("log_price", "kpss"),
                                                 ("log_return", "adf"), ("log_return", "kpss")]
    assert "combined" in t.columns
    assert t.loc[t["series"] == "log_return", "combined"].iloc[0] == "both agree: stationary"
    assert t.loc[t["series"] == "log_price", "combined"].iloc[0] == "both agree: non-stationary"


@pytest.mark.parametrize(("asset", "factor"), [("BTC-USD", 365), ("EURUSD=X", 252)])
def test_return_summary_annualization(asset, factor):
    settings = load_analysis_settings()
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    frame = pd.DataFrame({"log_return": white_noise(500, 10).to_numpy()}, index=idx)
    s = return_summary(frame, asset=asset, settings=settings, n_corrected=2)
    assert s.annualization == factor
    assert s.ann_vol == pytest.approx(s.std * np.sqrt(factor))
    assert s.n == 500 and s.n_corrected == 2
    table = s.to_frame()
    assert "skewness" in table.index and "excess kurtosis" in table.index


# ------------------------------------------------------------------------ verdict rates (R12)
def _rate(make, check, reps: int, n: int) -> float:
    return float(np.mean([check(make(n, seed)) for seed in range(reps)]))


def _rates(reps: int) -> dict[str, float]:
    adf_c = lambda x: adf_test(x, series="x", regression="c", alpha=ALPHA)  # noqa: E731
    return {
        # power checks (null false)
        "adf_rejects_white_noise": _rate(white_noise, lambda x: adf_c(x).reject, reps, 1000),
        "lb_sq_rejects_garch": _rate(garch, lambda x: ljung_box(x, series="g", lags=[10], alpha=ALPHA,
                                                                squared=True)[0].reject, reps, 2000),
        "arch_lm_rejects_garch": _rate(garch, lambda x: arch_lm(x, series="g", nlags=10,
                                                                alpha=ALPHA).reject, reps, 2000),
        "kpss_rejects_random_walk": _rate(random_walk, lambda x: kpss_test(
            x, series="rw", regression="c", alpha=ALPHA).reject, reps, 1000),
        # size checks (null true)
        "lb_keeps_white_noise": _rate(white_noise, lambda x: not ljung_box(
            x, series="x", lags=[10], alpha=ALPHA)[0].reject, reps, 1000),
        "adf_keeps_random_walk": _rate(random_walk, lambda x: not adf_c(x).reject, reps, 1000),
    }


POWER = ("adf_rejects_white_noise", "lb_sq_rejects_garch", "arch_lm_rejects_garch",
         "kpss_rejects_random_walk")
SIZE = ("lb_keeps_white_noise", "adf_keeps_random_walk")


def test_verdict_rates_fast():
    rates = _rates(20)
    for key in POWER + SIZE:
        assert rates[key] >= 0.80, (key, rates[key])


@pytest.mark.slow
def test_verdict_rates_sc003():
    """SC-003: power ≥ 95 %, size (true null kept) ≥ 90 % over 200 seeded reps (research R12)."""
    rates = _rates(200)
    for key in POWER:
        assert rates[key] >= 0.95, (key, rates[key])
    for key in SIZE:
        assert rates[key] >= 0.90, (key, rates[key])
