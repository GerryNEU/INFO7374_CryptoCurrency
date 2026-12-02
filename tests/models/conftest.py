"""Fixtures for the recurrent-model tests (spec 005; research R12).

* ``tiny_overrides``: settings that make one fit take well under a second. Fast tests pass these
  explicitly; the production values in ``configs/models/*.yaml`` are never lowered for speed.
* ``ar1_returns`` / ``price_frame``: synthetic processes with known structure.
* A 5-second guard on every unmarked test in the recurrent test modules (SC-005).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

FAST_LIMIT_S = 5.0
GUARDED = ("test_sequence.py", "test_recurrent", "test_rnn.py", "test_lstm.py", "test_direction")

TINY = dict(n_layers=1, hidden_size=4, window=5, max_epochs=3, patience=2, batch_size=32,
            min_fit_samples=8)
# Direction classifiers (spec 010): the same tiny network, used by the test_direction* modules.
TINY_DIR = dict(TINY)


@pytest.fixture
def tiny_overrides() -> dict:
    return dict(TINY)


@pytest.fixture
def tiny_dir() -> dict:
    return dict(TINY_DIR)


def ar1_returns(n: int, phi: float = 0.5, sigma: float = 0.01, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sigma, n)
    r = np.empty(n)
    r[0] = e[0]
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return r


def price_frame(returns: np.ndarray, p0: float = 100.0, calendar: str = "7d",
                start: str = "2018-01-01") -> pd.DataFrame:
    """Frame with ``close`` and ``log_return`` (first return NaN, as the data layer produces)."""
    n = len(returns) + 1
    idx = (pd.date_range(start, periods=n, freq="D") if calendar == "7d"
           else pd.bdate_range(start, periods=n))
    close = p0 * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    df = pd.DataFrame({"close": close}, index=pd.DatetimeIndex(idx, name="date"))
    df["log_return"] = np.log(df["close"]).diff()
    return df


@pytest.fixture(autouse=True)
def _fast_test_time_guard(request):
    path = str(request.node.fspath)
    guarded = any(g in path for g in GUARDED) and request.node.get_closest_marker("slow") is None
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if guarded and elapsed > FAST_LIMIT_S:
        pytest.fail(f"fast test took {elapsed:.2f}s > {FAST_LIMIT_S}s; use tiny_overrides or mark it slow")
