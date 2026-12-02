"""Synthetic processes for the direction-classifier tests (spec 010, research R10, SC-001).

* ``regime_drift``: Markov-switching drift ``±mu`` (stay probability ``persistence`` per bar) plus
  Gaussian noise, so the sign of the next moves is predictable from the recent past.
* ``random_walk``: i.i.d. Gaussian returns, so no direction is predictable.

Both return a ``load_series``-shaped frame: ``close`` and ``log_return`` (first return NaN).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _frame(r: np.ndarray, start: str = "2016-01-01", p0: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(r) + 1, freq="D", name="date")
    close = p0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    df = pd.DataFrame({"close": close}, index=idx)
    df["log_return"] = np.log(df["close"]).diff()
    return df


def regime_drift(n: int, *, mu: float = 0.005, sigma: float = 0.01, persistence: float = 0.98,
                 seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    state = np.empty(n)
    s = 1.0
    for t in range(n):
        if rng.random() > persistence:
            s = -s
        state[t] = s
    r = mu * state + rng.normal(0.0, sigma, n)
    return _frame(r)


def random_walk(n: int, *, sigma: float = 0.01, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return _frame(rng.normal(0.0, sigma, n))
