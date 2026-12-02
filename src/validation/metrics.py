"""Forecast error metrics (spec FR-011–FR-013; research.md R6, R7).

Every function takes aligned 1-D array-likes, scores only rows where ``y_true`` is not NaN, and
has no side effects. An empty selection gives NaN, never 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["rmse", "mae", "mape", "directional_accuracy", "compute_metrics", "variance_mae", "qlike"]

TARGETS = ("price", "log_return")


def _arrays(*values: Any) -> list[np.ndarray]:
    arrays = [np.asarray(v, dtype="float64").ravel() for v in values]
    if len({a.shape for a in arrays}) > 1:
        raise ValueError(f"inputs must have the same length, got {[a.size for a in arrays]}")
    return arrays


def _errors(y_true: Any, y_pred: Any) -> np.ndarray:
    y, p = _arrays(y_true, y_pred)
    keep = ~np.isnan(y)
    return p[keep] - y[keep]


def rmse(y_true: Any, y_pred: Any) -> float:
    e = _errors(y_true, y_pred)
    return float(np.sqrt(np.mean(e * e))) if e.size else float("nan")


def mae(y_true: Any, y_pred: Any) -> float:
    e = _errors(y_true, y_pred)
    return float(np.mean(np.abs(e))) if e.size else float("nan")


def mape(y_true: Any, y_pred: Any) -> tuple[float, int]:
    """Mean absolute percentage error in percent, over rows with ``y_true > 0``.

    Returns ``(value, n_excluded)``, where ``n_excluded`` counts scored rows with ``y_true <= 0``.
    """
    y, p = _arrays(y_true, y_pred)
    scored = ~np.isnan(y)
    valid = scored & (y > 0)
    n_excluded = int(scored.sum() - valid.sum())
    if not valid.any():
        return float("nan"), n_excluded
    return float(100.0 * np.mean(np.abs(p[valid] - y[valid]) / y[valid])), n_excluded


def directional_accuracy(y_true: Any, y_pred: Any, ref: Any = None) -> tuple[float, int]:
    """Share of rows where the forecast change has the sign of the actual change.

    ``ref=None`` uses the log-return rule (the values are the changes). With ``ref`` (the price at
    the forecast origin), changes are measured from it. Scored rows with a missing value or a zero
    change on either side are excluded and counted. Returns ``(value, n_excluded)``; the value is
    NaN when no rows remain.
    """
    if ref is None:
        y, p = _arrays(y_true, y_pred)
        actual, forecast = y, p
    else:
        y, p, r = _arrays(y_true, y_pred, ref)
        actual, forecast = y - r, p - r
    scored = ~np.isnan(y)
    usable = scored & np.isfinite(actual) & np.isfinite(forecast) & (actual != 0) & (forecast != 0)
    n_excluded = int(scored.sum() - usable.sum())
    if not usable.any():
        return float("nan"), n_excluded
    hits = np.sign(actual[usable]) == np.sign(forecast[usable])
    return float(hits.mean()), n_excluded


def _variance_pairs(y_sq: Any, var_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Scored rows (``y_sq`` not NaN); the forecast must be finite and > 0 on every scored row."""
    y, p = _arrays(y_sq, var_pred)
    keep = ~np.isnan(y)
    y, p = y[keep], p[keep]
    if np.any(y < 0):
        raise ValueError("realized variance (squared return) must be >= 0")
    if not np.all(np.isfinite(p) & (p > 0)):
        raise ValueError("variance forecasts must be finite and > 0 on every scored row")
    return y, p


def variance_mae(y_sq: Any, var_pred: Any) -> float:
    """Mean absolute error between the variance forecast and the realized squared return."""
    y, p = _variance_pairs(y_sq, var_pred)
    return float(np.mean(np.abs(p - y))) if y.size else float("nan")


def qlike(y_sq: Any, var_pred: Any) -> float:
    """QLIKE loss ``mean(log(p) + y / p)``; lower is better and the value can be negative.

    ``y`` is the realized squared return and ``p`` the variance forecast. QLIKE is robust to the
    noise in ``y`` as a proxy for the true variance (Patton 2011) and penalizes under-prediction more
    than over-prediction.
    """
    y, p = _variance_pairs(y_sq, var_pred)
    return float(np.mean(np.log(p) + y / p)) if y.size else float("nan")


def compute_metrics(y_true: Any, y_pred: Any, *, target: str, ref: Any = None) -> dict[str, float | int]:
    """All metrics for one target. ``ref`` (price at ``t - horizon``) is required for price."""
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    if target == "price" and ref is None:
        raise ValueError("price targets need ref, the price at the forecast origin (t - horizon)")
    y, _ = _arrays(y_true, y_pred)
    out: dict[str, float | int] = {
        "n_scored": int((~np.isnan(y)).sum()),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }
    if target == "price":
        out["mape"], out["n_mape_excluded"] = mape(y_true, y_pred)
        out["dir_acc"], out["n_dir_excluded"] = directional_accuracy(y_true, y_pred, ref)
    else:
        out["dir_acc"], out["n_dir_excluded"] = directional_accuracy(y_true, y_pred)
    return out
