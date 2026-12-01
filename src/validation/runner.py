"""Walk-forward runner (spec 002 US2; research.md R2–R4, R8, R12).

For each fold the runner seeds, deep-copies the unfitted template, fits it on the training rows
only, and forecasts the purge rows plus the test rows. Purge forecasts are discarded, so purge
rows serve only as observed history. No transform is fitted here: models fit their own
preprocessing inside ``fit``, which only ever sees training rows (R4).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.base import OPTIONAL_COLUMNS, BaseForecaster
from src.seed import set_seed
from src.validation.errors import WalkForwardError
from src.validation.folds import Fold, FoldPlan, make_fold_spec, make_folds
from src.validation.metrics import compute_metrics
from src.validation.results import FoldProgress, OnFold, RunDescription, WalkForwardResult

__all__ = ["walk_forward"]

_METRIC_COLUMNS = ("rmse", "mae", "mape", "dir_acc")


def _check_inputs(template: BaseForecaster, df: pd.DataFrame) -> None:
    if not isinstance(template, BaseForecaster):
        raise ValueError(f"template must be a BaseForecaster, got {type(template).__name__}")
    if template.is_fitted:
        raise ValueError(f"{template!r}: pass an unfitted model template; it is copied for every fold")
    if template.target_column not in df.columns:
        raise ValueError(f"the frame has no target column {template.target_column!r} for {template!r}")


def _where(label: str, fold: Fold) -> str:
    return f"{label}: fold {fold.number} (test {fold.test_dates[0].date()}..{fold.test_dates[1].date()})"


def _run_fold(template: BaseForecaster, df: pd.DataFrame, fold: Fold, *, label: str, seed: int) -> pd.DataFrame:
    """Fit on ``train``, forecast ``purge + test``, and return the fold's test records."""
    set_seed(seed)
    model = copy.deepcopy(template)
    try:
        model.fit(df.iloc[fold.train].copy(deep=True))
    except Exception as exc:  # noqa: BLE001 - wrapped with the fold context
        raise WalkForwardError(f"{label}: fit failed in fold {fold.number} "
                               f"(test {fold.test_dates[0].date()}..{fold.test_dates[1].date()}): "
                               f"{type(exc).__name__}: {exc}") from exc
    frame = df.iloc[fold.purge.start:fold.test.stop].copy(deep=True)
    try:
        out = model.predict(frame)
    except Exception as exc:  # noqa: BLE001
        raise WalkForwardError(f"{label}: predict failed in fold {fold.number} "
                               f"(test {fold.test_dates[0].date()}..{fold.test_dates[1].date()}): "
                               f"{type(exc).__name__}: {exc}") from exc
    test_index = df.index[fold.test]
    if not isinstance(out, pd.DataFrame) or "y_pred" not in out.columns or len(out) != len(frame):
        raise WalkForwardError(f"{_where(label, fold)}: predict must return a frame with y_pred "
                               f"for every row it was given")
    out = out.iloc[len(fold.purge):]
    if not out.index.equals(test_index):
        raise WalkForwardError(f"{_where(label, fold)}: forecast index does not match the test rows")
    n_missing = int(out["y_pred"].isna().sum())
    if n_missing:
        raise WalkForwardError(f"{_where(label, fold)}: {n_missing} missing (NaN) forecast(s) "
                               f"out of {len(out)} test rows")

    y_true = df[template.target_column].iloc[fold.test].to_numpy(dtype="float64")
    records = pd.DataFrame({"fold": fold.number, "y_true": y_true,
                            "y_pred": out["y_pred"].to_numpy(dtype="float64")},
                           index=pd.DatetimeIndex(test_index, name="date"))
    for col in OPTIONAL_COLUMNS:
        if col in out.columns:
            records[col] = out[col].to_numpy(dtype="float64")
    records["scored"] = ~np.isnan(y_true)
    return records


def _reference(df: pd.DataFrame, template: BaseForecaster) -> pd.Series | None:
    """Price at ``t - horizon`` (by position in the full frame) for directional accuracy (R6)."""
    if template.target != "price":
        return None
    return df["close"].shift(template.horizon)


def _metrics(records: pd.DataFrame, ref: pd.Series | None, target: str) -> dict[str, Any]:
    r = None if ref is None else ref.loc[records.index].to_numpy()
    m = compute_metrics(records["y_true"], records["y_pred"], target=target, ref=r)
    m["n_test"] = len(records)
    m["n_unscored"] = int((~records["scored"]).sum())
    return m


def _assemble(template: BaseForecaster, df: pd.DataFrame, plan: FoldPlan, records: pd.DataFrame, *,
              asset: str, label: str, seed: int, evaluation: str) -> WalkForwardResult:
    ref = _reference(df, template)
    rows = []
    for fold in plan.folds:
        m = _metrics(records[records["fold"] == fold.number], ref, template.target)
        rows.append({"fold": fold.number, "test_start": fold.test_dates[0], "test_end": fold.test_dates[1],
                     **m})
    order = ["test_start", "test_end", "n_test", "n_scored", "n_unscored", "rmse", "mae", "mape",
             "dir_acc", "n_dir_excluded", "n_mape_excluded"]
    fold_metrics = pd.DataFrame(rows).set_index("fold")
    fold_metrics = fold_metrics[[c for c in order if c in fold_metrics.columns]]

    pooled = _metrics(records, ref, template.target)
    agg_order = ["n_test", "n_scored", "n_unscored", "rmse", "mae", "mape", "dir_acc",
                 "n_dir_excluded", "n_mape_excluded"]
    aggregate = pd.Series({k: pooled[k] for k in agg_order if k in pooled}, name="aggregate", dtype="float64")
    mean_cols = [c for c in _METRIC_COLUMNS if c in fold_metrics.columns]
    mean_of_folds = fold_metrics[mean_cols].astype("float64").mean(skipna=True).rename("mean_of_folds")

    scored = records.index[records["scored"]]
    end = scored.max() if len(scored) else records.index.max()
    dropped = None
    if plan.dropped_last is not None:
        r = plan.dropped_last
        dropped = f"{df.index[r.start].date()}..{df.index[r.stop - 1].date()}"
    description = RunDescription(
        asset=asset, model=label, start=df.index[plan.folds[0].train.start], end=end,
        target=template.target, horizon=template.horizon, fold_spec=plan.spec.to_dict(),
        n_folds=len(plan.folds), seed=seed, evaluation=evaluation, dropped_last=dropped,
    )
    return WalkForwardResult(description, plan, records, fold_metrics, aggregate, mean_of_folds)


def walk_forward(template: BaseForecaster, df: pd.DataFrame, *, asset: str, label: str | None = None,
                 plan: FoldPlan | None = None, on_fold: OnFold | None = None,
                 **overrides: Any) -> WalkForwardResult:
    """Run ``template`` through walk-forward folds on ``df`` (contracts/validation_api.md).

    ``on_fold``, if given, is called after each fold with a ``FoldProgress`` (spec 006). An
    exception it raises propagates unchanged and no result is returned.
    """
    _check_inputs(template, df)
    if plan is None:
        plan = make_folds(df.index, make_fold_spec(template.horizon, **overrides))
    else:
        if overrides:
            raise ValueError("pass either plan or fold overrides, not both")
        if plan.n_rows != len(df):
            raise ValueError(f"plan was built for {plan.n_rows} rows, the frame has {len(df)}")
        if plan.spec.purge_gap < template.horizon:
            raise ValueError(f"plan purge_gap={plan.spec.purge_gap} is smaller than "
                             f"horizon={template.horizon}")
    label = label or template.name
    seed = load_config().experiment.seed
    parts = []
    total = len(plan.folds)
    for done, fold in enumerate(plan.folds, start=1):
        parts.append(_run_fold(template, df, fold, label=label, seed=seed))
        if on_fold is not None:
            on_fold(FoldProgress(label=label, fold=fold.number, done=done, total=total))
    records = pd.concat(parts)
    return _assemble(template, df, plan, records, asset=asset, label=label, seed=seed,
                     evaluation="walk_forward")
