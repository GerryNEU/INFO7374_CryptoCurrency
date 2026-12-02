"""BTC exploratory analysis on development data (spec 009 US1, FR-001–FR-003, FR-007, FR-011a)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.analysis.guard import require_dev_mode
from src.analysis.settings import AnalysisSettings
from src.analysis.stats import arch_lm, ljung_box, return_summary, stationarity_table, tests_frame
from src.data.errors import DataUnavailableError
from src.data.fetch import Fetcher
from src.data.loader import load_series
from src.strategy.settings import annualization_factor

__all__ = ["EdaData", "load_eda_series", "load_dev_frame", "rolling_volatility", "squared_returns",
           "eda_report"]


@dataclass(frozen=True, eq=False)
class EdaData:
    """Development-period series for the EDA (data-model.md EdaData)."""

    asset: str
    start: pd.Timestamp
    end: pd.Timestamp
    price_source: str
    frame: pd.DataFrame          # close, log_return
    n_corrected: int
    settings: AnalysisSettings


def load_dev_frame(settings: AnalysisSettings, start: date, *, fetcher: Fetcher | None = None
                   ) -> tuple[pd.DataFrame, int]:
    """Clean development rows ``[start, cutoff)`` via ``load_series``; guard first.

    Raises ``DataUnavailableError`` naming the ticker and range when part of it could not be
    downloaded (spec edge case "Data unavailable offline"), and refuses any row on or after the
    cutoff. Returns ``(frame, n_corrected)``.
    """
    require_dev_mode()
    df, report = load_series(settings.asset, start, settings.dev_end,
                             price_source=settings.price_source, fetcher=fetcher)
    failures = report.unavailable.get("download")
    if failures:
        spans = ", ".join(f"{f['start']}..{f['end']}" for f in failures)
        reason = failures[0].get("reason", "")
        raise DataUnavailableError(
            f"{settings.asset}: could not obtain {spans} (not in the cache and the download "
            f"failed: {reason}). Connect to the network once to fill the cache, then re-run.")
    if len(df) and df.index.max() >= pd.Timestamp(settings.cutoff):
        raise RuntimeError("development frame reaches the holdout cutoff; refusing to continue")
    return df, len(report.corrected)


def load_eda_series(settings: AnalysisSettings, *, fetcher: Fetcher | None = None) -> EdaData:
    """BTC development series from ``eda_start`` to the day before the cutoff."""
    df, n_corrected = load_dev_frame(settings, settings.eda_start, fetcher=fetcher)
    frame = df[["close", "log_return"]].copy()
    return EdaData(asset=settings.asset, start=frame.index[0], end=frame.index[-1],
                   price_source=settings.price_source, frame=frame, n_corrected=n_corrected,
                   settings=settings)


def rolling_volatility(frame: pd.DataFrame, settings: AnalysisSettings, *, asset: str) -> pd.Series:
    """Annualized rolling std of log returns over ``rolling_vol_window`` rows."""
    w = settings.rolling_vol_window
    factor = annualization_factor(asset)
    vol = frame["log_return"].rolling(w, min_periods=w).std() * math.sqrt(factor)
    vol.name = f"rolling {w}-day annualized volatility"
    vol.attrs = {"asset": asset, "window": w, "annualization": factor}
    return vol


def squared_returns(data: EdaData) -> pd.Series:
    """Squared demeaned log returns (for the volatility-clustering ACF)."""
    r = data.frame["log_return"]
    out = (r - r.mean()) ** 2
    out.name = "squared demeaned log return"
    return out


def eda_report(data: EdaData) -> dict[str, pd.DataFrame]:
    """Summary, stationarity, Ljung-Box (returns and squared returns) and ARCH-LM tables."""
    s = data.settings
    r = data.frame["log_return"]
    log_price = np.log(data.frame["close"])
    summary = return_summary(data.frame, asset=data.asset, settings=s, n_corrected=data.n_corrected)
    lb = (ljung_box(r, series="log_return", lags=s.ljung_box_lags, alpha=s.alpha)
          + ljung_box(r, series="log_return", lags=s.ljung_box_lags, alpha=s.alpha, squared=True))
    return {
        "summary": summary.to_frame(),
        "stationarity": stationarity_table(log_price, r, s),
        "ljung_box": tests_frame(lb),
        "arch_lm": tests_frame([arch_lm(r, series="log_return", nlags=s.arch_lm_lags, alpha=s.alpha)]),
    }
