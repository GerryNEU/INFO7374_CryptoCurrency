"""Leakage-safe sequence windowing shared by the RNN and LSTM forecasters (spec 005, FR-011/FR-013/FR-016).

NumPy only. A *sample* has a decision row ``t``: its inputs are the ``window`` log returns
``r[t-L+1 .. t]`` and its target lies strictly after ``t``:

* ``target="log_return"``: ``r[t+h]`` (the single return the forecast table scores);
* ``target="price"``: ``sum(r[t+1 .. t+h])`` (the cumulative return used to rebuild the price).

``split_samples`` cuts the chronological tail off as the early-stopping validation slice and purges
the samples in between so that at least ``h`` rows separate fit targets from validation targets
(research R6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = ["SequenceSamples", "SampleSplit", "TrainingWindowTooShortError", "make_samples",
           "split_samples", "prediction_windows", "rows_needed"]

TargetKind = Literal["price", "log_return"]


class TrainingWindowTooShortError(ValueError):
    """The training window cannot yield enough fit samples plus a validation slice."""

    def __init__(self, needed: int, given: int, detail: str = ""):
        self.needed = int(needed)
        self.given = int(given)
        msg = f"training window too short: needs at least {self.needed} rows, got {self.given}"
        super().__init__(f"{msg} ({detail})" if detail else msg)


@dataclass(frozen=True)
class SequenceSamples:
    """Windowed samples (data-model.md SequenceSamples)."""

    decision_rows: np.ndarray  # int[N], strictly increasing
    X: np.ndarray              # float64[N, L]; may contain NaN (filled after scaling)
    y: np.ndarray              # float64[N]; always finite
    dropped: int               # candidates dropped for a missing target
    window: int
    horizon: int
    target: str

    def __len__(self) -> int:
        return int(self.decision_rows.shape[0])

    def target_rows(self, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """First and last row covered by each sample's target."""
        t = self.decision_rows if idx is None else self.decision_rows[idx]
        first = t + (self.horizon if self.target == "log_return" else 1)
        return first, t + self.horizon


@dataclass(frozen=True)
class SampleSplit:
    """Chronological fit / purge / validation split (data-model.md SampleSplit)."""

    fit: np.ndarray
    purged: np.ndarray
    val: np.ndarray
    last_fit_row: int


def _check_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def make_samples(r: np.ndarray, *, window: int, horizon: int, target: TargetKind) -> SequenceSamples:
    """All samples whose inputs and target fit inside ``r`` (FR-011, FR-013)."""
    if target not in ("price", "log_return"):
        raise ValueError(f"target must be 'price' or 'log_return', got {target!r}")
    L = _check_int("window", window, 1)
    h = _check_int("horizon", horizon, 1)
    r = np.asarray(r, dtype="float64")
    n = r.shape[0]
    t = np.arange(L - 1, n - h, dtype=np.int64)
    if t.size == 0:
        empty = np.empty((0, L))
        return SequenceSamples(t, empty, np.empty(0), 0, L, h, target)
    X = r[t[:, None] + np.arange(-L + 1, 1)[None, :]]
    if target == "log_return":
        y = r[t + h]
    else:
        y = r[t[:, None] + np.arange(1, h + 1)[None, :]].sum(axis=1)  # NaN if any term is NaN
    keep = np.isfinite(y)
    return SequenceSamples(t[keep], X[keep], y[keep], int((~keep).sum()), L, h, target)


def _n_val(n_samples: int, val_fraction: float) -> int:
    return max(2, math.ceil(val_fraction * n_samples))


def rows_needed(*, window: int, horizon: int, val_fraction: float, min_fit_samples: int) -> int:
    """Smallest gap-free training window that ``split_samples`` accepts."""
    n = 1
    while n - _n_val(n, val_fraction) - (2 * horizon - 1) < min_fit_samples:
        n += 1
    return n + window - 1 + horizon


def split_samples(samples: SequenceSamples, *, val_fraction: float, min_fit_samples: int,
                  n_rows: int | None = None) -> SampleSplit:
    """Validation = chronological tail; fit = decision rows ``<= t_v - 2h`` (research R6)."""
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")
    h = samples.horizon
    N = len(samples)
    needed = rows_needed(window=samples.window, horizon=h, val_fraction=val_fraction,
                         min_fit_samples=min_fit_samples)
    given = n_rows if n_rows is not None else N + samples.window - 1 + h
    n_val = _n_val(N, val_fraction)
    if N < n_val + 1:
        raise TrainingWindowTooShortError(needed, given, f"{N} usable samples")
    idx = np.arange(N)
    val = idx[N - n_val:]
    t_v = int(samples.decision_rows[val[0]])
    before = idx[: N - n_val]
    fit_mask = samples.decision_rows[before] <= t_v - 2 * h
    fit, purged = before[fit_mask], before[~fit_mask]
    if fit.size < min_fit_samples:
        raise TrainingWindowTooShortError(
            needed, given, f"{fit.size} fit samples after the purge, minimum {min_fit_samples}")
    return SampleSplit(fit=fit, purged=purged, val=val, last_fit_row=int(samples.decision_rows[fit[-1]]))


def prediction_windows(r: np.ndarray, decision_rows: np.ndarray, *, window: int) -> np.ndarray:
    """``r[d-L+1 .. d]`` for every decision row ``d``; rows before 0 are NaN."""
    L = _check_int("window", window, 1)
    r = np.asarray(r, dtype="float64")
    d = np.asarray(decision_rows, dtype=np.int64)
    if d.size and (d.max() >= r.shape[0]):
        raise ValueError("decision row beyond the end of the series")
    padded = np.concatenate([np.full(L - 1, np.nan), r])
    return padded[d[:, None] + np.arange(0, L)[None, :]]
