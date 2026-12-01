"""Walk-forward leakage check (spec FR-018, SC-002; research.md R5).

The check runs the full pipeline (``prepare`` + walk-forward) twice: once on the data and once
after every row after a chosen fold's test window has been perturbed. Forecasts for that fold and
every earlier fold must not change. ``prepare`` is the hook for whole-series feature building,
which is where real walk-forward leakage usually comes from.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.base import BaseForecaster
from src.validation.folds import make_fold_spec, make_folds
from src.validation.runner import walk_forward

__all__ = ["check_walk_forward_leakage"]

_TOL = 1e-12


def _identity(df: pd.DataFrame) -> pd.DataFrame:
    return df


def check_walk_forward_leakage(
    template: BaseForecaster,
    df: pd.DataFrame,
    *,
    fold: int | None = None,
    prepare: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    seed: int | None = None,
    **overrides: Any,
) -> int:
    """Raise ``AssertionError`` if a forecast in folds ``0..fold`` depends on later rows.

    Returns the fold number that was checked. By default it is the middle fold among those that
    have at least one later row.
    """
    prepare = prepare or _identity
    seed = load_config().experiment.seed if seed is None else seed
    plan = make_folds(df.index, make_fold_spec(template.horizon, **overrides))
    candidates = [f.number for f in plan.folds if f.test.stop < len(df)]
    if not candidates:
        raise ValueError("no fold has later rows to perturb; use a longer series or smaller folds")
    if fold is None:
        fold = candidates[len(candidates) // 2]
    elif fold not in candidates:
        raise ValueError(f"fold {fold} has no later rows to perturb; choose one of {candidates}")
    cut = plan.folds[fold].test.stop

    base_df = prepare(df.copy(deep=True))
    perturbed = df.copy(deep=True)
    numeric = [perturbed.columns.get_loc(c) for c in perturbed.columns
               if pd.api.types.is_numeric_dtype(perturbed[c]) and not pd.api.types.is_bool_dtype(perturbed[c])]
    block = perturbed.iloc[cut:, numeric].to_numpy(dtype="float64")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, block.shape) * (np.nan_to_num(np.abs(block)) + 1.0) * 5.0
    perturbed.iloc[cut:, numeric] = block + noise
    pert_df = prepare(perturbed)
    for name, frame in (("prepare(df)", base_df), ("prepare(perturbed)", pert_df)):
        if not frame.index.equals(df.index):
            raise ValueError(f"{name} must keep the input index so both runs share one fold plan")

    ref = walk_forward(template, base_df, asset="leakage-check", plan=plan).records
    got = walk_forward(template, pert_df, asset="leakage-check", plan=plan).records
    ref, got = ref[ref["fold"] <= fold], got[got["fold"] <= fold]
    diff = np.abs(ref["y_pred"].to_numpy() - got["y_pred"].to_numpy())
    bad = np.flatnonzero(diff > _TOL)
    if bad.size:
        i = bad[0]
        raise AssertionError(
            f"{template!r}: walk-forward leak in fold {int(ref['fold'].iloc[i])} - y_pred at "
            f"{ref.index[i].date()} changed from {ref['y_pred'].iloc[i]!r} to {got['y_pred'].iloc[i]!r} "
            f"when rows after {df.index[cut - 1].date()} (end of fold {fold}'s test window) were perturbed"
        )
    return fold
