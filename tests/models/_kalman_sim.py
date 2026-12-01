"""Seeded simulators for the Kalman tests (spec 004, research R10). Not a test module."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["simulate_local_level", "simulate_local_linear_trend", "as_frame", "as_price_frame"]


def _index(n: int, start: str = "2015-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D")


def simulate_local_level(n: int, q: float, h: float, seed: int, start_level: float = 0.0) -> np.ndarray:
    """``y_t = mu_t + eps_t``, ``mu_t = mu_{t-1} + eta_t``, with ``Var(eta) = q`` and ``Var(eps) = h``."""
    rng = np.random.default_rng(seed)
    level = start_level + np.cumsum(rng.normal(0.0, np.sqrt(q), n))
    return level + rng.normal(0.0, np.sqrt(h), n) if h > 0 else level


def simulate_local_linear_trend(n: int, q_level: float, q_slope: float, h: float, seed: int) -> np.ndarray:
    """``mu_t = mu_{t-1} + nu_{t-1} + eta_t``, ``nu_t = nu_{t-1} + zeta_t``, ``y_t = mu_t + eps_t``."""
    rng = np.random.default_rng(seed)
    slope = np.cumsum(rng.normal(0.0, np.sqrt(q_slope), n))
    level = np.cumsum(np.r_[0.0, slope[:-1]] + rng.normal(0.0, np.sqrt(q_level), n))
    return level + rng.normal(0.0, np.sqrt(h), n)


def as_frame(y: np.ndarray, column: str, start: str = "2015-01-01") -> pd.DataFrame:
    """A one-column frame on a daily index (the observed series used as-is)."""
    return pd.DataFrame({column: np.asarray(y, dtype="float64")}, index=_index(len(y), start))


def as_price_frame(y_log: np.ndarray, start: str = "2015-01-01") -> pd.DataFrame:
    """``close = exp(y_log)`` plus ``log_return = diff(log close)`` (first row NaN), like the data layer."""
    close = np.exp(np.asarray(y_log, dtype="float64"))
    df = pd.DataFrame({"close": close}, index=_index(len(close), start))
    df["log_return"] = np.log(df["close"]).diff()
    return df


def split(df: pd.DataFrame, n_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df.iloc[:n_train].copy(), df.iloc[n_train:].copy()
