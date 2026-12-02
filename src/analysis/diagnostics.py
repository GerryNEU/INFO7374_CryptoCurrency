"""In-sample residual diagnostics for GARCH and the Kalman filter (spec 009 FR-004; research R2).

Uses only the public model surface: ``fit``, ``GarchForecaster.fitted_`` and
``KalmanForecaster.standardized_innovations()`` / ``summary``. Target and horizon come from
``analysis.yaml → diagnostics`` (constitution V). Results are in-sample by design and labelled so;
no forecast or metric is derived from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.eda import load_dev_frame
from src.analysis.labels import RunLabel
from src.analysis.settings import AnalysisSettings
from src.analysis.stats import TestResult, jarque_bera, ljung_box, tests_frame
from src.data.fetch import Fetcher

__all__ = ["GarchDiagnostics", "KalmanDiagnostics", "garch_diagnostics", "kalman_diagnostics",
           "fit_for_diagnostics", "garch_params_table", "diagnostics_table", "diagnostics_label",
           "INIT_VARIANCE_MODES"]

INIT_VARIANCE_MODES = ("unconditional", "guideline")


@dataclass(frozen=True, eq=False)
class GarchDiagnostics:
    init_variance_mode: str
    params: dict[str, Any]
    std_resid: pd.Series
    tests: tuple[TestResult, ...]
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    in_sample: bool = field(default=True)


@dataclass(frozen=True, eq=False)
class KalmanDiagnostics:
    state_model: str
    params: dict[str, Any]
    innovations: pd.Series
    tests: tuple[TestResult, ...]
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    in_sample: bool = field(default=True)


def _residual_tests(z: pd.Series, name: str, settings: AnalysisSettings) -> tuple[TestResult, ...]:
    return tuple(ljung_box(z, series=name, lags=settings.ljung_box_lags, alpha=settings.alpha)
                 + ljung_box(z, series=name, lags=settings.ljung_box_lags, alpha=settings.alpha,
                             squared=True)
                 + [jarque_bera(z, series=name, alpha=settings.alpha)])


def garch_diagnostics(model, train_df: pd.DataFrame, settings: AnalysisSettings) -> GarchDiagnostics:
    """Standardized residuals ``z_t = (r_t − mu) / sigma_t`` on the training rows of a fitted model."""
    st = model.fitted_
    sigma = st.conditional_volatility
    if "log_return" in train_df.columns:
        r = train_df["log_return"].astype("float64")
    else:
        r = np.log(train_df["close"].astype("float64")).diff()
    z = ((r.reindex(sigma.index) - st.mu) / sigma).rename("garch_std_resid")
    params = {"mu": st.mu, "omega": st.omega, "alpha": st.alpha, "beta": st.beta, "nu": st.nu,
              "persistence": st.persistence, "long_run_variance": st.long_run_variance,
              "init_variance": st.init_variance, "init_fallback": st.init_fallback, "n_obs": st.n_obs}
    return GarchDiagnostics(init_variance_mode=st.init_variance_mode, params=params, std_resid=z,
                            tests=_residual_tests(z, "garch_std_resid", settings),
                            fit_start=train_df.index[0], fit_end=train_df.index[-1])


def kalman_diagnostics(model, settings: AnalysisSettings) -> KalmanDiagnostics:
    """One-step standardized innovations of a fitted Kalman forecaster (filtered, never smoothed)."""
    z = model.standardized_innovations().rename("kalman_innovation")
    s = model.summary
    params = {**{f"var_{k}": v for k, v in s.params.items()}, "loglike": s.loglike,
              "converged": s.converged, "n_obs": s.n_obs, "observed": s.observed}
    return KalmanDiagnostics(state_model=s.state_model, params=params, innovations=z,
                             tests=_residual_tests(z, "kalman_innovation", settings),
                             fit_start=z.index[0], fit_end=z.index[-1])


def fit_for_diagnostics(settings: AnalysisSettings, *, fetcher: Fetcher | None = None
                        ) -> tuple[list[GarchDiagnostics], KalmanDiagnostics]:
    """Fit GARCH (both init-variance modes) and the Kalman filter once on the comparison range."""
    from src.models.registry import build   # lazy: pulls in torch

    df, _ = load_dev_frame(settings, settings.comparison_start, fetcher=fetcher)   # guard inside
    target, horizon = settings.diagnostics_target, settings.diagnostics_horizon
    garch = []
    for mode in INIT_VARIANCE_MODES:
        model = build("garch", target, horizon, init_variance=mode).fit(df)
        garch.append(garch_diagnostics(model, df, settings))
    kalman = build("kalman", target, horizon).fit(df)
    return garch, kalman_diagnostics(kalman, settings)


def garch_params_table(diags: list[GarchDiagnostics]) -> pd.DataFrame:
    """Fitted parameters with one column per init-variance mode, side by side."""
    return pd.DataFrame({d.init_variance_mode: pd.Series(d.params, dtype=object) for d in diags})


def diagnostics_table(diag: GarchDiagnostics | KalmanDiagnostics) -> pd.DataFrame:
    table = tests_frame(diag.tests)
    if isinstance(diag, GarchDiagnostics):
        table.insert(0, "init_variance", diag.init_variance_mode)
    return table


def diagnostics_label(diag: GarchDiagnostics | KalmanDiagnostics, settings: AnalysisSettings) -> RunLabel:
    """FR-008 label: in-sample diagnostics over the fit range, no trading."""
    return RunLabel(settings.asset, diag.fit_start, diag.fit_end, "in-sample diagnostics",
                    target=settings.diagnostics_target, horizon=settings.diagnostics_horizon)
