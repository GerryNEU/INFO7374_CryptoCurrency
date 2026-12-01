"""Walk-forward fold settings and generation (spec 002 US1; research.md R1).

Folds are pure position arithmetic on the rows of the input frame, so every size is counted in
rows of the asset's own calendar. Each fold is ``train | purge | test`` with no overlap and a
purge gap of at least the forecast horizon (Constitution II).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, TypedDict

import pandas as pd

from src.config import SCHEMES, ValidationCfg, load_config
from src.validation.errors import FoldConfigError

__all__ = ["FoldOverrides", "FoldSpec", "Fold", "FoldPlan", "make_fold_spec", "make_folds"]


class FoldOverrides(TypedDict, total=False):
    scheme: str
    train_size: int
    test_size: int
    step: int
    purge_gap: int
    min_last_test_fraction: float
    max_folds: int


_OVERRIDE_KEYS = frozenset(FoldOverrides.__annotations__)


@dataclass(frozen=True)
class FoldSpec:
    """Resolved settings for one run (data-model.md "FoldSpec")."""

    scheme: str
    train_size: int
    test_size: int
    step: int
    purge_gap: int
    horizon: int
    min_last_test: int
    max_folds: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Fold:
    """One fold: half-open position ranges plus the first/last date of each part."""

    number: int
    train: range
    purge: range
    test: range
    train_dates: tuple[pd.Timestamp, pd.Timestamp]
    purge_dates: tuple[pd.Timestamp, pd.Timestamp]
    test_dates: tuple[pd.Timestamp, pd.Timestamp]


@dataclass(frozen=True)
class FoldPlan:
    spec: FoldSpec
    folds: tuple[Fold, ...]
    n_rows: int
    dropped_last: range | None = None


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise FoldConfigError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def make_fold_spec(horizon: int, *, cfg: ValidationCfg | None = None, **overrides: Any) -> FoldSpec:
    """Merge ``validation.yaml`` with per-call overrides and validate the result.

    ``train_size`` maps to ``min_train_size`` (expanding) or ``train_window`` (rolling).
    """
    unknown = sorted(set(overrides) - _OVERRIDE_KEYS)
    if unknown:
        raise TypeError(f"unknown fold setting(s) {unknown}; allowed: {sorted(_OVERRIDE_KEYS)}")
    cfg = cfg or load_config().validation
    horizon = _positive_int("horizon", horizon)

    scheme = overrides.get("scheme", cfg.scheme)
    if scheme not in SCHEMES:
        raise FoldConfigError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    default_train = cfg.min_train_size if scheme == "expanding" else cfg.train_window
    train_size = _positive_int("train_size", overrides.get("train_size", default_train))
    test_size = _positive_int("test_size", overrides.get("test_size", cfg.test_size))
    step = overrides.get("step", cfg.step)
    step = test_size if step is None else _positive_int("step", step)
    purge_gap = overrides.get("purge_gap", cfg.purge_gap)
    purge_gap = horizon if purge_gap is None else _positive_int("purge_gap", purge_gap)
    if purge_gap < horizon:
        raise FoldConfigError(f"purge_gap={purge_gap} is smaller than horizon={horizon}; "
                              f"the purge gap must be at least the forecast horizon")
    fraction = overrides.get("min_last_test_fraction", cfg.min_last_test_fraction)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise FoldConfigError(f"min_last_test_fraction must satisfy 0 < x <= 1, got {fraction!r}")
    max_folds = _positive_int("max_folds", overrides.get("max_folds", cfg.max_folds))

    return FoldSpec(
        scheme=scheme,
        train_size=train_size,
        test_size=test_size,
        step=step,
        purge_gap=purge_gap,
        horizon=horizon,
        min_last_test=math.ceil(fraction * test_size),
        max_folds=max_folds,
    )


def _dates(index: pd.DatetimeIndex, r: range) -> tuple[pd.Timestamp, pd.Timestamp]:
    return index[r.start], index[r.stop - 1]


def make_fold(number: int, index: pd.DatetimeIndex, train: range, purge: range, test: range) -> Fold:
    return Fold(number, train, purge, test, _dates(index, train), _dates(index, purge),
                _dates(index, test))


def make_folds(index: pd.DatetimeIndex, spec: FoldSpec) -> FoldPlan:
    """Build the fold plan for ``index`` (research.md R1).

    Full folds are generated while their test window fits. The next candidate, if any rows remain,
    is a short last fold: kept when it has at least ``min_last_test`` rows, otherwise dropped and
    recorded in ``dropped_last``.
    """
    index = pd.DatetimeIndex(index)
    if not (index.is_monotonic_increasing and index.is_unique):
        raise FoldConfigError("the series index must be strictly increasing (sorted, no duplicates)")
    n = len(index)
    t, m, s, g = spec.train_size, spec.test_size, spec.step, spec.purge_gap
    needed = t + g + spec.min_last_test
    if n < needed:
        raise FoldConfigError(f"series too short for one fold: needs {needed} rows, got {n} "
                              f"(train_size={t} + purge_gap={g} + min_last_test={spec.min_last_test})")

    first_test = t + g
    n_full = (n - first_test - m) // s + 1 if n - first_test >= m else 0
    tail_start = first_test + n_full * s
    has_tail = tail_start < n
    tail_kept = has_tail and n - tail_start >= spec.min_last_test
    n_folds = n_full + int(tail_kept)
    if n_folds > spec.max_folds:
        raise FoldConfigError(f"the plan would have {n_folds} folds, more than max_folds={spec.max_folds}")

    folds = []
    for k in range(n_folds):
        train_start = 0 if spec.scheme == "expanding" else k * s
        purge_start = (t + k * s) if spec.scheme == "expanding" else (k * s + t)
        test_start = purge_start + g
        folds.append(make_fold(k, index, range(train_start, purge_start),
                               range(purge_start, test_start),
                               range(test_start, min(test_start + m, n))))
    dropped = range(tail_start, n) if has_tail and not tail_kept else None
    return FoldPlan(spec=spec, folds=tuple(folds), n_rows=n, dropped_last=dropped)
