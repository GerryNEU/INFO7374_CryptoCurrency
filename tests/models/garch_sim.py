"""Seeded GARCH(1,1) simulator for the GARCH tests (test helper only; never imported by ``src/``)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_garch(n: int, *, mu: float = 5e-4, omega: float = 1e-5, alpha: float = 0.08,
                   beta: float = 0.90, nu: float | None = None, seed: int = 0) -> np.ndarray:
    """Simulate ``n`` returns ``r_t = mu + sigma_t z_t`` from the long-run variance.

    ``z_t`` is standard normal, or a unit-variance Student-t with ``nu`` degrees of freedom.
    """
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = omega / (1.0 - alpha - beta)
    for t in range(n):
        z = rng.standard_normal() if nu is None else rng.standard_t(nu) * np.sqrt((nu - 2.0) / nu)
        r[t] = mu + np.sqrt(s2) * z
        s2 = omega + alpha * (r[t] - mu) ** 2 + beta * s2
    return r


def returns_frame(r: np.ndarray, *, start: str = "2015-01-01", calendar: str = "7d",
                  p0: float = 100.0) -> pd.DataFrame:
    """Frame with ``log_return`` and ``close = p0 * exp(cumsum(r))`` on a daily index."""
    n = len(r)
    dates = (pd.date_range(start, periods=n, freq="D") if calendar == "7d"
             else pd.bdate_range(start, periods=n))
    close = p0 * np.exp(np.cumsum(r))
    return pd.DataFrame({"close": close, "log_return": np.asarray(r, dtype="float64")},
                        index=pd.DatetimeIndex(dates, name="date"))
