"""Compare several models on identical folds against the naive baseline (spec US3; research.md R11)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from src.models.base import BaseForecaster
from src.models.naive import NaiveForecaster
from src.validation.folds import make_fold_spec, make_folds
from src.validation.results import ComparisonResult
from src.validation.runner import walk_forward

__all__ = ["BASELINE_LABEL", "compare_models"]

BASELINE_LABEL = "naive (baseline)"


def _label(models: Sequence[BaseForecaster] | Mapping[str, BaseForecaster]) -> dict[str, BaseForecaster]:
    if isinstance(models, Mapping):
        return dict(models)
    out: dict[str, BaseForecaster] = {}
    counts: dict[str, int] = {}
    for m in models:
        counts[m.name] = counts.get(m.name, 0) + 1
        out[m.name if counts[m.name] == 1 else f"{m.name}#{counts[m.name]}"] = m
    return out


def compare_models(models: Sequence[BaseForecaster] | Mapping[str, BaseForecaster], df: pd.DataFrame,
                   *, asset: str, **overrides: Any) -> ComparisonResult:
    """Run every model on one shared fold plan; always add the naive baseline (FR-014, FR-015)."""
    labelled = _label(models)
    if not labelled:
        raise ValueError("compare_models needs at least one model")
    if BASELINE_LABEL in labelled:
        raise ValueError(f"the label {BASELINE_LABEL!r} is reserved for the baseline")
    kinds = {(m.target, m.horizon) for m in labelled.values()}
    if len(kinds) > 1:
        listing = ", ".join(f"{k}: {m.target}/{m.horizon}" for k, m in labelled.items())
        raise ValueError(f"all models in a comparison must share one target and horizon; got {listing}")
    target, horizon = kinds.pop()
    labelled[BASELINE_LABEL] = NaiveForecaster(target, horizon)

    plan = make_folds(df.index, make_fold_spec(horizon, **overrides))
    results = {label: walk_forward(m, df, asset=asset, label=label, plan=plan)
               for label, m in labelled.items()}

    table = pd.DataFrame({label: r.aggregate for label, r in results.items()}).T
    table.index.name = "label"
    base = table.loc[BASELINE_LABEL]
    table["rmse_ratio"] = table["rmse"] / base["rmse"]
    table["mae_ratio"] = table["mae"] / base["mae"]
    table["evaluation"] = "walk_forward"
    return ComparisonResult(table=table, results=results, plan=plan, baseline_label=BASELINE_LABEL)
