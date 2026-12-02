"""Score volatility forecasts on shared walk-forward folds (spec 011, issue #17).

The 002 metrics score ``y_pred`` only. This module scores the ``sigma`` column instead: the
forecast of the second moment ``p = sigma^2 + y_pred^2`` of a log-return model (``E[r^2]``; for the
zero-mean baselines just ``sigma^2``) against the realized squared return ``y = r^2`` of the same
row, with ``variance_mae`` and ``qlike`` (``src/validation/metrics.py``).

``compare_volatility`` mirrors ``compare_models``: one fold plan for every model, and the two
variance baselines (rolling and EWMA, ``src/models/volatility.py``) are always added. Every model is
scored on the same rows: those where the actual return and every model's forecast are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.models.volatility import BASELINE_CLASSES, BASELINE_KEYS
from src.validation.folds import FoldPlan, make_fold_spec, make_folds
from src.validation.metrics import qlike, variance_mae
from src.validation.results import FoldProgress, OnFold, WalkForwardResult
from src.validation.runner import walk_forward

__all__ = ["VolatilityComparison", "compare_volatility", "volatility_table", "VOLATILITY_COLUMNS"]

VOLATILITY_COLUMNS = ("n_scored", "variance_mae", "qlike", "qlike_diff", "variance_mae_ratio",
                      "fold_win_share")


@dataclass(frozen=True, eq=False)
class VolatilityComparison:
    """``table``: one row per model; ``fold_table``: one row per (fold, model)."""

    table: pd.DataFrame
    fold_table: pd.DataFrame
    results: dict[str, WalkForwardResult]
    plan: FoldPlan
    reference: str
    horizon: int


def _scored_frame(results: Mapping[str, WalkForwardResult]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Common rows, the realized squared return and each model's variance forecast on them."""
    if not results:
        raise ValueError("volatility_table needs at least one result")
    first_label, first = next(iter(results.items()))
    horizons = set()
    for label, res in results.items():
        if res.description.target != "log_return":
            raise ValueError(f"{label}: volatility scoring needs the log_return target, "
                             f"got {res.description.target!r}")
        if "sigma" not in res.records.columns:
            raise ValueError(f"{label}: the forecasts have no 'sigma' column to score")
        if not res.records.index.equals(first.records.index) or \
                not res.records["fold"].equals(first.records["fold"]):
            raise ValueError(f"{label} and {first_label} were not run on the same folds")
        horizons.add(res.description.horizon)
    if len(horizons) > 1:
        raise ValueError(f"all results must share one horizon, got {sorted(horizons)}")

    y = first.records["y_true"].to_numpy(dtype="float64")
    # Forecast of the second moment E[r^2] = sigma^2 + mu^2, the quantity r^2 measures. The
    # zero-mean baselines have y_pred = 0; GARCH adds its (tiny) constant mean squared.
    var = {label: res.records["sigma"].to_numpy(dtype="float64") ** 2
           + res.records["y_pred"].to_numpy(dtype="float64") ** 2 for label, res in results.items()}
    keep = np.isfinite(y)
    for v in var.values():
        keep &= np.isfinite(v) & (v > 0)
    frame = pd.DataFrame({"fold": first.records["fold"].to_numpy()[keep], "y_sq": y[keep] ** 2},
                         index=first.records.index[keep])
    return frame, {label: v[keep] for label, v in var.items()}


def volatility_table(results: Mapping[str, WalkForwardResult], *, reference: str) -> VolatilityComparison:
    """Score every result's ``sigma^2`` against ``r^2`` on their common rows.

    ``qlike_diff`` is the model's QLIKE minus the reference's (negative = better than the
    reference); ``variance_mae_ratio`` is its variance MAE over the reference's (below 1 = better).
    ``fold_win_share`` is the share of folds where the model has the lowest QLIKE (ties count for
    every tied model).
    """
    if reference not in results:
        raise ValueError(f"reference {reference!r} is not among the results: {list(results)}")
    frame, var = _scored_frame(results)
    if frame.empty:
        raise ValueError("no row has an actual return and a forecast from every model")
    y = frame["y_sq"].to_numpy()
    folds = frame["fold"].to_numpy()

    fold_rows = []
    for fold in np.unique(folds):
        sel = folds == fold
        for label, v in var.items():
            fold_rows.append({"fold": int(fold), "model": label, "n_scored": int(sel.sum()),
                              "variance_mae": variance_mae(y[sel], v[sel]), "qlike": qlike(y[sel], v[sel])})
    fold_table = pd.DataFrame(fold_rows).set_index(["fold", "model"])
    best = fold_table["qlike"].groupby(level="fold").transform("min")
    wins = (fold_table["qlike"] <= best + 1e-12).groupby(level="model").mean()

    rows = {label: {"n_scored": int(y.size), "variance_mae": variance_mae(y, v), "qlike": qlike(y, v)}
            for label, v in var.items()}
    table = pd.DataFrame.from_dict(rows, orient="index")
    ref = table.loc[reference]
    table["qlike_diff"] = table["qlike"] - ref["qlike"]
    table["variance_mae_ratio"] = table["variance_mae"] / ref["variance_mae"]
    table["fold_win_share"] = wins.reindex(table.index)
    table.index.name = "model"

    first = next(iter(results.values()))
    return VolatilityComparison(table=table[list(VOLATILITY_COLUMNS)], fold_table=fold_table,
                                results=dict(results), plan=first.plan, reference=reference,
                                horizon=int(first.description.horizon))


def compare_volatility(models: Mapping[str, BaseForecaster], df: pd.DataFrame, *, asset: str,
                       reference: str = "ewma", plan: FoldPlan | None = None, on_fold: OnFold | None = None,
                       **overrides: Any) -> VolatilityComparison:
    """Walk-forward ``models`` and both variance baselines on one plan, then score their ``sigma``.

    ``models`` maps a label to an unfitted log-return forecaster that outputs ``sigma`` (e.g.
    GARCH). The labels ``rolling_var`` and ``ewma`` are reserved for the baselines. ``overrides``
    are fold-spec overrides, as in ``compare_models``; pass either them or ``plan``.
    """
    labelled = dict(models)
    clash = sorted(set(labelled) & set(BASELINE_KEYS))
    if clash:
        raise ValueError(f"the label(s) {clash} are reserved for the variance baselines")
    kinds = {(m.target, m.horizon) for m in labelled.values()}
    if len(kinds) > 1:
        raise ValueError("all models must share one target and horizon")
    if kinds:
        target, horizon = kinds.pop()
    elif "horizon" in overrides:
        target, horizon = "log_return", int(overrides.pop("horizon"))
    else:
        raise ValueError("pass at least one model, or horizon= to compare the baselines alone")
    if target != "log_return":
        raise ValueError(f"volatility scoring needs the log_return target, got {target!r}")
    for key, cls in BASELINE_CLASSES.items():
        labelled[key] = cls("log_return", horizon)

    if plan is None:
        plan = make_folds(df.index, make_fold_spec(horizon, **overrides))
    elif overrides:
        raise ValueError("pass either plan or fold overrides, not both")
    total = len(plan.folds) * len(labelled)
    results: dict[str, WalkForwardResult] = {}
    for offset, (label, m) in enumerate(labelled.items()):
        cb = None
        if on_fold is not None:
            base = offset * len(plan.folds)

            def cb(p: FoldProgress, base: int = base) -> None:
                on_fold(FoldProgress(label=p.label, fold=p.fold, done=base + p.done, total=total))
        results[label] = walk_forward(m, df, asset=asset, label=label, plan=plan, on_fold=cb)
    return volatility_table(results, reference=reference)
