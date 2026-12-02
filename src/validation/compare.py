"""Compare several models on identical folds against the naive baseline (spec US3; research.md R11)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from src.models.base import BaseForecaster
from src.models.naive import NaiveForecaster
from src.validation.folds import make_fold_spec, make_folds
from src.validation.results import ComparisonResult, FoldProgress, OnFold, WalkForwardResult
from src.validation.runner import walk_forward

__all__ = ["BASELINE_LABEL", "compare_models", "comparison_table"]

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
                   *, asset: str, on_fold: OnFold | None = None, **overrides: Any) -> ComparisonResult:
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
    results = {}
    total = len(plan.folds) * len(labelled)
    for offset, (label, m) in enumerate(labelled.items()):
        cb = None
        if on_fold is not None:
            base = offset * len(plan.folds)

            def cb(p: FoldProgress, base: int = base) -> None:  # counts across all models
                on_fold(FoldProgress(label=p.label, fold=p.fold, done=base + p.done, total=total))
        results[label] = walk_forward(m, df, asset=asset, label=label, plan=plan, on_fold=cb)

    return ComparisonResult(table=comparison_table(results), results=results, plan=plan,
                            baseline_label=BASELINE_LABEL)


def comparison_table(results: Mapping[str, Any],
                     baseline_label: str = BASELINE_LABEL) -> pd.DataFrame:
    """One row of aggregate metrics per label plus ratios to the baseline (spec 008 reuses it).

    Values may be ``WalkForwardResult`` or (spec 010) ``ClassificationResult``: the table is the
    union of the aggregate columns, so a classifier row has NaN error metrics (rmse, mae, mape and
    their ratios) and forecaster rows have NaN classification scores (bal_acc, log_loss, flat_share).
    A classifier's ``dir_acc`` follows FR-021a.
    """
    if baseline_label not in results:
        raise ValueError(f"results must contain the baseline {baseline_label!r}")
    table = pd.DataFrame({label: r.aggregate for label, r in results.items()}).T
    table.index.name = "label"
    base = table.loc[baseline_label]
    table["rmse_ratio"] = table["rmse"] / base["rmse"]
    table["mae_ratio"] = table["mae"] / base["mae"]
    table["evaluation"] = "walk_forward"
    return table
