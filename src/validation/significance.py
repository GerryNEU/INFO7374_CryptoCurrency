"""Forecast-comparison and interval-calibration tests (spec 015).

* ``diebold_mariano``: is one forecast's loss significantly different from another's?
  Diebold & Mariano (1995) with a Bartlett-weighted (Newey–West) long-run variance of the loss
  differential using ``h - 1`` lags, and the Harvey, Leybourne & Newbold (1997) small-sample
  correction, compared with a Student-t on ``n - 1`` degrees of freedom.
* ``interval_coverage``: how often the realised value falls inside a central prediction interval,
  with Kupiec's (1995) proportion-of-failures likelihood-ratio test of the nominal coverage.

Pure functions on arrays; no data loading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

Loss = Literal["squared", "absolute"]
Alternative = Literal["two-sided", "less", "greater"]


@dataclass(frozen=True)
class DMResult:
    n: int
    mean_diff: float        # mean of loss(a) - loss(b); negative means a has the lower loss
    statistic: float        # HLN-corrected DM statistic
    p_value: float
    alternative: str
    loss: str
    horizon: int


def _loss(e: np.ndarray, loss: Loss) -> np.ndarray:
    if loss == "squared":
        return e ** 2
    if loss == "absolute":
        return np.abs(e)
    raise ValueError(f"loss must be 'squared' or 'absolute', got {loss!r}")


def long_run_variance(d: np.ndarray, lags: int) -> float:
    """Bartlett-weighted autocovariance sum of ``d`` (non-negative by construction)."""
    d = d - d.mean()
    n = len(d)
    lrv = float(d @ d) / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1.0 - k / (lags + 1)
        lrv += 2.0 * w * float(d[k:] @ d[:-k]) / n
    return max(lrv, 0.0)


def diebold_mariano(errors_a, errors_b, *, horizon: int = 1, loss: Loss = "squared",
                    alternative: Alternative = "two-sided") -> DMResult:
    """Compare forecast errors ``a`` and ``b`` made on the same targets (NaN pairs are dropped).

    ``alternative="less"`` tests whether ``a`` has a lower expected loss than ``b``.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    a, b = np.asarray(errors_a, dtype=float), np.asarray(errors_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("errors_a and errors_b must have the same length")
    keep = np.isfinite(a) & np.isfinite(b)
    d = _loss(a[keep], loss) - _loss(b[keep], loss)
    n = len(d)
    if n < max(10, 2 * horizon + 1):
        return DMResult(n, float(d.mean()) if n else math.nan, math.nan, math.nan, alternative, loss, horizon)
    mean = float(d.mean())
    var = long_run_variance(d, horizon - 1) / n
    if var <= 0:
        stat = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    else:
        stat = mean / math.sqrt(var)
    correction = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat *= correction
    t = stats.t(df=n - 1)
    if alternative == "two-sided":
        p = 2 * t.sf(abs(stat))
    elif alternative == "less":
        p = t.cdf(stat)
    elif alternative == "greater":
        p = t.sf(stat)
    else:
        raise ValueError(f"alternative must be two-sided, less or greater, got {alternative!r}")
    return DMResult(n, mean, float(stat), float(p), alternative, loss, horizon)


@dataclass(frozen=True)
class CoverageResult:
    n: int
    level: float            # nominal coverage, e.g. 0.95
    coverage: float         # share of realised values inside [lower, upper]
    n_below: int
    n_above: int
    mean_width: float
    lr_statistic: float     # Kupiec proportion-of-failures likelihood ratio
    p_value: float


def kupiec_pof(n: int, failures: int, level: float) -> tuple[float, float]:
    """Kupiec's LR test that the failure rate equals ``1 - level``; returns (LR, p-value)."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if n <= 0:
        return math.nan, math.nan
    p = 1.0 - level
    x = failures
    phat = x / n

    def ll(rate: float) -> float:
        out = 0.0
        if n - x:
            out += (n - x) * math.log(1.0 - rate) if rate < 1 else -math.inf
        if x:
            out += x * math.log(rate) if rate > 0 else -math.inf
        return out

    lr = -2.0 * (ll(p) - ll(phat))
    lr = max(lr, 0.0)
    return lr, float(stats.chi2.sf(lr, df=1))


def interval_coverage(y, lower, upper, *, level: float) -> CoverageResult:
    """Coverage of central ``level`` intervals ``[lower, upper]`` for realised ``y`` (NaN rows dropped)."""
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y, lower, upper))
    keep = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    y, lo, hi = y[keep], lo[keep], hi[keep]
    n = len(y)
    below, above = int((y < lo).sum()), int((y > hi).sum())
    inside = n - below - above
    lr, p = kupiec_pof(n, below + above, level)
    return CoverageResult(n, level, inside / n if n else math.nan, below, above,
                          float((hi - lo).mean()) if n else math.nan, lr, p)
