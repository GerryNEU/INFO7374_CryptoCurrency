"""Performance measures for one return stream (spec 007 FR-011, FR-014; research R9).

Undefined values (division by zero, no exposure days, non-positive final equity) are NaN, never 0 or
infinity. The annualization factor is always passed in; it comes from ``configs/backtest.yaml``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["MEASURES", "measures", "max_drawdown"]

MEASURES: tuple[str, ...] = (
    "total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown", "calmar",
    "turnover", "n_rebalance_days", "exposure_share", "mean_abs_exposure", "hit_rate",
    "total_cost", "n_days",
)
_ZERO_STD = 1e-14


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough fall of equity (starting at 1), as a fraction of the peak."""
    eq = np.concatenate([[1.0], np.cumprod(1.0 + returns)])
    peak = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, 1.0 - eq / peak, np.nan)
    return float(np.nanmax(dd)) if np.isfinite(dd).any() else math.nan


def measures(returns: np.ndarray, *, gross: np.ndarray, position: np.ndarray, traded: np.ndarray,
             cost: np.ndarray, factor: int, risk_free_rate: float) -> dict[str, float]:
    """All summary measures for ``returns`` (gross or net); activity measures use the shared ledger.

    ``hit_rate`` is the share of non-zero-exposure days with a positive **gross** return, so it is the
    same in the gross and net columns.
    """
    r = np.asarray(returns, dtype="float64")
    n = len(r)
    eq_final = float(np.prod(1.0 + r))
    total = eq_final - 1.0
    annual = eq_final ** (factor / n) - 1.0 if eq_final > 0 and n > 0 else math.nan
    std = float(np.std(r, ddof=1)) if n > 1 else math.nan
    vol = std * math.sqrt(factor) if n > 1 else math.nan
    if n > 1 and std > _ZERO_STD:
        sharpe = float(np.mean(r - risk_free_rate / factor)) / std * math.sqrt(factor)
    else:
        sharpe = math.nan
    mdd = max_drawdown(r)
    calmar = annual / mdd if (mdd > 0 and math.isfinite(annual)) else math.nan

    exposed = np.abs(position) > 0
    hit = float(np.mean(gross[exposed] > 0)) if exposed.any() else math.nan
    return {
        "total_return": total,
        "annual_return": annual,
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "turnover": float(np.sum(traded)),
        "n_rebalance_days": float(np.count_nonzero(traded > 0)),
        "exposure_share": float(np.mean(exposed)) if n else math.nan,
        "mean_abs_exposure": float(np.mean(np.abs(position))) if n else math.nan,
        "hit_rate": hit,
        "total_cost": float(np.sum(cost)),
        "n_days": float(n),
    }


def summary_frame(columns: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Measures as rows, one column per stream (``strategy_net``, ``strategy_gross``, ...)."""
    frame = pd.DataFrame(columns, index=list(MEASURES), dtype="float64")
    frame.index.name = "measure"
    return frame
