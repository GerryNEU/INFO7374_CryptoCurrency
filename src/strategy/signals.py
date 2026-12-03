"""Forecasts -> implied moves -> directions -> staggered-sleeve exposure (spec 007, research R2, R3, R6).

All series here are indexed by **row position** of the price frame. A forecast for target row ``d``
with horizon ``h`` is decided at row ``k = d − h`` (``src/models/base.py``: a forecast at row *i*
uses rows ``<= i − h``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.errors import BacktestError
from src.strategy.settings import BacktestSettings

__all__ = ["decision_rows", "implied_move", "directions", "sleeve_exposure", "class_directions",
           "CLASS_COLUMNS", "forecast_vol", "ewma_vol", "vol_scale"]

CLASS_COLUMNS = ("p_down", "p_flat", "p_up")
_TIE_TOL = 1e-12


def decision_rows(forecast: pd.Series, prices: pd.DataFrame, horizon: int) -> np.ndarray:
    """Row position of the decision behind each forecast (``position(target) − horizon``)."""
    pos = prices.index.get_indexer(forecast.index)
    if (pos < 0).any():
        missing = forecast.index[pos < 0]
        raise BacktestError(f"{len(missing)} forecast date(s) are not in the price frame, "
                            f"first {missing[0].date()}")
    k = pos - horizon
    if (k < 0).any():
        first = forecast.index[np.argmax(k < 0)]
        raise BacktestError(f"the forecast for {first.date()} was decided {horizon} rows earlier, "
                            f"before the first price row {prices.index[0].date()}")
    return k


def implied_move(forecast: pd.Series, prices: pd.DataFrame, target: str, horizon: int) -> np.ndarray:
    """Implied log-return move per price row, NaN where no (usable) decision was made (R2).

    ``log_return`` target: the forecast itself. ``price`` target: ``log(y_pred / C_k)`` with ``C_k``
    the close at the decision row; a non-positive forecast or close makes the decision missing.
    """
    if target not in ("price", "log_return"):
        raise BacktestError(f"target must be 'price' or 'log_return', got {target!r}")
    k = decision_rows(forecast, prices, horizon)
    y = forecast.to_numpy(dtype="float64")
    if target == "log_return":
        m = y
    else:
        ref = prices["close"].to_numpy(dtype="float64")[k]
        ok = (y > 0) & (ref > 0)
        m = np.full(len(y), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            m[ok] = np.log(y[ok] / ref[ok])
    out = np.full(len(prices), np.nan)
    out[k] = m
    return out


def directions(move: np.ndarray, settings: BacktestSettings, *, horizon: int, first: int) -> np.ndarray:
    """Directions ``s_k`` in {−1, 0, +1} per row; rows before ``first`` are 0 (R2, R6).

    Missing decisions (NaN) at or after ``first`` follow ``settings.missing_forecast``: ``flat`` → 0,
    ``hold`` → the same sleeve's previous direction ``s_{k−h}`` (0 if it never had one).
    """
    s = np.where(np.abs(move) > settings.dead_band, np.sign(move), 0.0)
    s = np.where(np.isnan(move), np.nan, s)
    if settings.signal_mode == "long_only":
        s = np.where(s < 0, 0.0, s)
    s[:first] = 0.0
    if settings.missing_forecast == "hold":
        tail = pd.Series(s[first:])
        sleeve = np.arange(len(tail)) % horizon
        s[first:] = tail.groupby(sleeve).ffill().to_numpy()
    return np.nan_to_num(s, nan=0.0)


def forecast_vol(sigma: pd.Series, prices: pd.DataFrame, horizon: int) -> np.ndarray:
    """Daily volatility forecast per decision row from a forecast's ``sigma`` (spec 012).

    ``sigma`` is indexed by target date like ``y_pred``; the value for target row ``d`` was made at
    ``k = d − h``, so it is placed at row ``k``. Rows without a usable value are NaN.
    """
    k = decision_rows(sigma, prices, horizon)
    v = sigma.to_numpy(dtype="float64")
    v = np.where(np.isfinite(v) & (v >= 0), v, np.nan)
    out = np.full(len(prices), np.nan)
    out[k] = v
    return out


def ewma_vol(close: np.ndarray, *, lam: float, init_obs: int, first: int) -> np.ndarray:
    """Daily EWMA volatility per row from closes; row ``k`` uses log returns up to row ``k`` (spec 012).

    The seed is the mean squared return of the first ``init_obs`` returns at or before row
    ``seed_row = max(first, first row with a return)``, so no return after a decision enters any
    earlier decision. Rows before ``seed_row`` are NaN (no volatility yet: those decisions go flat);
    with no return at all every row is NaN.
    """
    from src.models.volatility import ewma_variance   # the #17 baseline recursion

    c = np.asarray(close, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(np.where(c > 0, c, np.nan)), prepend=np.nan)
    r[~np.isfinite(r)] = np.nan
    valid = np.flatnonzero(np.isfinite(r))
    if valid.size == 0:
        return np.full(r.size, np.nan)
    seed_row = max(int(first), int(valid[0]))
    seed = r[:seed_row + 1]
    seed = seed[np.isfinite(seed)][:init_obs]
    out = np.sqrt(ewma_variance(r, lam, float(np.mean(seed ** 2))))
    out[:seed_row] = np.nan
    return out


def vol_scale(vol: np.ndarray, *, target_vol: float, max_leverage: float, factor: int) -> np.ndarray:
    """Size per decision row: ``min(target_vol / (vol · sqrt(factor)), max_leverage)``; NaN stays NaN.

    A zero volatility forecast gets the cap.
    """
    annual = np.asarray(vol, dtype="float64") * np.sqrt(factor)
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.where(annual > 0, target_vol / annual, np.inf)
    size = np.minimum(size, max_leverage)
    return np.where(np.isnan(annual), np.nan, size)


def sleeve_exposure(s: np.ndarray, horizon: int, fill: str) -> np.ndarray:
    """Exposure from ``h`` staggered 1/h sleeves (R3).

    ``close_next``: exposure over row *t*'s close-to-close return is ``mean(s_{t−h−1} .. s_{t−2})``.
    ``open_next``: exposure from the open of *t* is ``mean(s_{t−h} .. s_{t−1})``.
    """
    window = pd.Series(s).rolling(horizon, min_periods=1).sum().to_numpy() / horizon
    lag = 2 if fill == "close_next" else 1
    out = np.zeros(len(s))
    out[lag:] = window[:-lag]
    return out


def class_directions(proba: pd.DataFrame, settings: BacktestSettings) -> pd.Series:
    """Class probabilities -> directions in {−1, 0, +1} by target date (spec 010, research R8).

    Argmax class (down −1, flat 0, up +1); flat when the top two probabilities differ by less than
    1e-12, when the largest is below ``settings.min_confidence``, and for "down" in ``long_only``
    mode. The dead band is never applied to class signals.
    """
    missing = [c for c in CLASS_COLUMNS if c not in proba.columns]
    if missing:
        raise BacktestError(f"class probabilities need columns {list(CLASS_COLUMNS)}; missing {missing}")
    p = proba[list(CLASS_COLUMNS)].to_numpy(dtype="float64")
    if p.size and (not np.all(np.isfinite(p)) or (p < 0).any() or (p > 1).any()):
        raise BacktestError("class probabilities must be finite and in [0, 1]")
    if p.size and np.max(np.abs(p.sum(axis=1) - 1.0)) > 1e-6:
        raise BacktestError("class probabilities must sum to 1 in every row (within 1e-6)")
    if p.shape[0] == 0:
        return pd.Series(np.empty(0), index=proba.index, name="direction")
    order = np.sort(p, axis=1)
    top = order[:, -1]
    d = np.array([-1.0, 0.0, 1.0])[np.argmax(p, axis=1)]
    d = np.where(order[:, -1] - order[:, -2] < _TIE_TOL, 0.0, d)
    d = np.where(top < settings.min_confidence, 0.0, d)
    if settings.signal_mode == "long_only":
        d = np.where(d < 0, 0.0, d)
    return pd.Series(d, index=proba.index, name="direction")
