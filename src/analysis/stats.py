"""Return statistics and hypothesis tests (spec 009 FR-001–FR-003; research R1).

Pure functions: no data loading, no guard. Every test returns a ``TestResult`` (data-model.md);
the verdict is ``reject iff p_value < alpha`` and its wording follows the test's null hypothesis.
A series too short for a test gives a result with NaN statistic, ``verdict == "not defined"`` and a
``note``, never an exception.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from src.data.assets import resolve_asset
from src.strategy.settings import annualization_factor

__all__ = ["TestResult", "ReturnSummary", "return_summary", "adf_test", "kpss_test",
           "stationarity_table", "ljung_box", "arch_lm", "jarque_bera", "acf_pacf", "tests_frame",
           "UNDEFINED"]

UNDEFINED = "not defined"
# Below this many observations none of these asymptotic tests is meaningful.
_MIN_OBS = 20

# (verdict when the null is rejected, verdict when it is kept)
_VERDICTS = {
    "adf": ("stationary", "non-stationary"),
    "kpss": ("non-stationary", "stationary"),
    "ljung_box": ("autocorrelated", "no autocorrelation"),
    "ljung_box_sq": ("autocorrelated", "no autocorrelation"),
    "arch_lm": ("ARCH effects", "no ARCH effects"),
    "jarque_bera": ("non-normal", "normal"),
}


@dataclass(frozen=True)
class TestResult:
    """One hypothesis-test outcome (data-model.md TestResult)."""

    __test__ = False  # not a pytest test class

    test: str
    series: str
    statistic: float
    p_value: float
    lag: int | None
    params: dict[str, Any]
    alpha: float
    reject: bool
    verdict: str
    p_value_bounded: bool = False
    note: str | None = None


def _make(test: str, series: str, stat: float, p: float, lag: int | None, params: dict[str, Any],
          alpha: float, *, bounded: bool = False, note: str | None = None) -> TestResult:
    if not (math.isfinite(stat) and math.isfinite(p)):
        return TestResult(test, series, float("nan"), float("nan"), lag, params, alpha, False,
                          UNDEFINED, bounded, note or "the test could not be computed")
    reject = bool(p < alpha)
    verdict = _VERDICTS[test][0 if reject else 1]
    return TestResult(test, series, float(stat), float(p), lag, params, alpha, reject, verdict,
                      bounded, note)


def _undefined(test: str, series: str, lag: int | None, params: dict[str, Any], alpha: float,
               note: str) -> TestResult:
    return TestResult(test, series, float("nan"), float("nan"), lag, params, alpha, False,
                      UNDEFINED, False, note)


def _prep(x: Any) -> tuple[np.ndarray, int]:
    s = pd.Series(x, dtype="float64")
    s = s.replace([np.inf, -np.inf], np.nan)
    n_dropped = int(s.isna().sum())
    return s.dropna().to_numpy(), n_dropped


def _too_short(values: np.ndarray, needed: int) -> str | None:
    if len(values) < needed:
        return f"too few observations ({len(values)} < {needed})"
    return None


# ----------------------------------------------------------------------------------- tests
def adf_test(x: pd.Series, *, series: str, regression: str, alpha: float) -> TestResult:
    """Augmented Dickey-Fuller; null = unit root. ``autolag="AIC"``."""
    v, n_dropped = _prep(x)
    params = {"regression": regression, "autolag": "AIC", "nobs": len(v), "n_dropped": n_dropped}
    short = _too_short(v, _MIN_OBS)
    if short:
        return _undefined("adf", series, None, params, alpha, short)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            stat, p, lag, nobs, *_ = adfuller(v, regression=regression, autolag="AIC")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return _undefined("adf", series, None, params, alpha, f"ADF failed: {exc}")
    params["nobs"] = int(nobs)
    return _make("adf", series, stat, p, int(lag), params, alpha)


def kpss_test(x: pd.Series, *, series: str, regression: str, alpha: float) -> TestResult:
    """KPSS; null = (trend-)stationary. statsmodels clips the p-value to [0.01, 0.10]."""
    reg = "ct" if regression == "ct" else "c"     # KPSS has no 'n' variant
    v, n_dropped = _prep(x)
    params = {"regression": reg, "nlags": "auto", "nobs": len(v), "n_dropped": n_dropped}
    short = _too_short(v, _MIN_OBS)
    if short:
        return _undefined("kpss", series, None, params, alpha, short)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        warnings.simplefilter("ignore", FutureWarning)   # statsmodels return-type deprecation notice
        try:
            stat, p, lag, _crit = kpss(v, regression=reg, nlags="auto")
        except (ValueError, np.linalg.LinAlgError) as exc:
            return _undefined("kpss", series, None, params, alpha, f"KPSS failed: {exc}")
    bounded = any(issubclass(w.category, InterpolationWarning) for w in caught) or p in (0.01, 0.1)
    note = "p-value is at the edge of the KPSS table (true value is beyond it)" if bounded else None
    return _make("kpss", series, stat, p, int(lag), params, alpha, bounded=bounded, note=note)


def ljung_box(x: pd.Series, *, series: str, lags: Sequence[int], alpha: float,
              squared: bool = False) -> list[TestResult]:
    """Ljung-Box at each lag; with ``squared`` it tests the squared demeaned series."""
    test = "ljung_box_sq" if squared else "ljung_box"
    v, n_dropped = _prep(x)
    if squared:
        v = (v - v.mean()) ** 2 if len(v) else v
    name = f"{series}^2" if squared else series
    out = []
    for k in lags:
        params = {"nobs": len(v), "n_dropped": n_dropped}
        short = _too_short(v, max(_MIN_OBS, k + 2))
        if short:
            out.append(_undefined(test, name, int(k), params, alpha, short))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            res = acorr_ljungbox(v, lags=[int(k)], return_df=True)
        out.append(_make(test, name, float(res["lb_stat"].iloc[0]), float(res["lb_pvalue"].iloc[0]),
                         int(k), params, alpha))
    return out


def arch_lm(x: pd.Series, *, series: str, nlags: int, alpha: float) -> TestResult:
    """Engle's ARCH-LM test; null = no ARCH effects."""
    v, n_dropped = _prep(x)
    params = {"nobs": len(v), "n_dropped": n_dropped}
    short = _too_short(v, max(_MIN_OBS, 2 * nlags + 2))
    if short:
        return _undefined("arch_lm", series, int(nlags), params, alpha, short)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)   # statsmodels return-type deprecation notice
        lm, lm_p, _f, _fp = het_arch(v - v.mean(), nlags=int(nlags))
    return _make("arch_lm", series, lm, lm_p, int(nlags), params, alpha)


def jarque_bera(x: pd.Series, *, series: str, alpha: float) -> TestResult:
    """Jarque-Bera; null = normal."""
    v, n_dropped = _prep(x)
    params = {"nobs": len(v), "n_dropped": n_dropped}
    short = _too_short(v, _MIN_OBS)
    if short:
        return _undefined("jarque_bera", series, None, params, alpha, short)
    res = sps.jarque_bera(v)
    return _make("jarque_bera", series, float(res.statistic), float(res.pvalue), None, params, alpha)


def acf_pacf(x: pd.Series, *, max_lag: int, alpha: float) -> pd.DataFrame:
    """ACF and PACF with (1 − alpha) confidence bounds, lags 0..max_lag (fewer for short series)."""
    v, _ = _prep(x)
    nlags = int(min(max_lag, len(v) // 2 - 1))
    if nlags < 1:
        return pd.DataFrame(columns=["acf", "acf_lo", "acf_hi", "pacf", "pacf_lo", "pacf_hi"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)   # statsmodels return-type deprecation notice
        a, a_ci = acf(v, nlags=nlags, alpha=alpha, fft=True)
        p, p_ci = pacf(v, nlags=nlags, alpha=alpha, method="ywadjusted")
    out = pd.DataFrame({"acf": a, "acf_lo": a_ci[:, 0], "acf_hi": a_ci[:, 1],
                        "pacf": p, "pacf_lo": p_ci[:, 0], "pacf_hi": p_ci[:, 1]})
    out.index.name = "lag"
    return out


def tests_frame(results: Iterable[TestResult]) -> pd.DataFrame:
    """One row per result, in a fixed column order (``params`` as compact JSON)."""
    rows = []
    for r in results:
        d = asdict(r)
        d["params"] = json.dumps(d["params"], sort_keys=True, default=str)
        rows.append(d)
    cols = ["test", "series", "lag", "statistic", "p_value", "alpha", "reject", "verdict",
            "p_value_bounded", "note", "params"]
    return pd.DataFrame(rows, columns=cols)


def _combined(adf: TestResult, kpss_r: TestResult) -> str:
    if UNDEFINED in (adf.verdict, kpss_r.verdict):
        return UNDEFINED
    if adf.verdict == kpss_r.verdict:
        return f"both agree: {adf.verdict}"
    return f"conflict (ADF: {adf.verdict}, KPSS: {kpss_r.verdict})"


def stationarity_table(log_price: pd.Series, log_return: pd.Series, settings) -> pd.DataFrame:
    """ADF and KPSS on log price and log return, with a combined reading per series."""
    rows, combined = [], []
    for name, series in (("log_price", log_price), ("log_return", log_return)):
        reg = settings.adf_regression[name]
        a = adf_test(series, series=name, regression=reg, alpha=settings.alpha)
        k = kpss_test(series, series=name, regression=reg, alpha=settings.alpha)
        rows += [a, k]
        combined += [_combined(a, k)] * 2
    table = tests_frame(rows)
    table.insert(table.columns.get_loc("verdict") + 1, "combined", combined)
    return table


# ---------------------------------------------------------------------------------- summary
@dataclass(frozen=True)
class ReturnSummary:
    """Descriptive statistics of log returns (data-model.md ReturnSummary)."""

    n: int
    start: pd.Timestamp
    end: pd.Timestamp
    mean: float
    std: float
    ann_vol: float
    skew: float
    excess_kurtosis: float
    min: float
    min_date: pd.Timestamp
    max: float
    max_date: pd.Timestamp
    jarque_bera: TestResult
    annualization: int
    calendar: str
    n_corrected: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        rows = {
            "observations": self.n,
            "first date": self.start.date().isoformat(),
            "last date": self.end.date().isoformat(),
            "mean daily log return": self.mean,
            "std of daily log return": self.std,
            f"annualized volatility (x sqrt {self.annualization}, {self.calendar} calendar)": self.ann_vol,
            "skewness": self.skew,
            "excess kurtosis": self.excess_kurtosis,
            "minimum": self.min,
            "minimum date": self.min_date.date().isoformat(),
            "maximum": self.max,
            "maximum date": self.max_date.date().isoformat(),
            "Jarque-Bera statistic": self.jarque_bera.statistic,
            "Jarque-Bera p-value": self.jarque_bera.p_value,
            "Jarque-Bera verdict": self.jarque_bera.verdict,
            "corrected spike bars": self.n_corrected,
        }
        return pd.DataFrame({"value": pd.Series(rows, dtype=object)})


def return_summary(frame: pd.DataFrame, *, asset: str, settings, n_corrected: int = 0) -> ReturnSummary:
    """Summary of ``frame["log_return"]``; annualization from the asset's calendar."""
    r = frame["log_return"].astype("float64").replace([np.inf, -np.inf], np.nan).dropna()
    factor = annualization_factor(asset)
    calendar = resolve_asset(asset).calendar
    std = float(r.std())
    return ReturnSummary(
        n=int(len(r)), start=r.index[0], end=r.index[-1], mean=float(r.mean()), std=std,
        ann_vol=std * math.sqrt(factor), skew=float(r.skew()), excess_kurtosis=float(r.kurt()),
        min=float(r.min()), min_date=r.idxmin(), max=float(r.max()), max_date=r.idxmax(),
        jarque_bera=jarque_bera(r, series="log_return", alpha=settings.alpha),
        annualization=factor, calendar=calendar, n_corrected=int(n_corrected),
    )
