"""Walk-forward evaluation of direction classifiers (spec 010 FR-011–FR-014; research R5).

The fold logic mirrors ``runner.walk_forward`` and uses the same ``FoldPlan`` objects, so a
classifier and the forecasters in one comparison are scored and backtested on identical rows:
per fold the experiment seed is set, the unfitted template is deep-copied, fitted on the training
rows only, and asked for the purge rows plus the test rows; purge outputs are discarded.

Test labels use the realised h-step move ``log(C_d / C_{d−h})`` and **that fold's** fitted band
(``model.band_``). Two baselines are scored on the same rows: the training window's majority class
and the class of the move over the h bars before the decision row (persistence).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.direction import CLASS_COLUMNS, DirectionClassifier, direction_labels
from src.models.recurrent import _log_returns
from src.seed import set_seed
from src.validation.classification_metrics import CLASS_ORDER, classification_metrics
from src.validation.errors import WalkForwardError
from src.validation.folds import Fold, FoldPlan, make_fold_spec, make_folds
from src.validation.results import FoldProgress, OnFold, RunDescription

__all__ = ["ClassificationResult", "walk_forward_classifier", "RECORD_COLUMNS"]

RECORD_COLUMNS = ("fold", "move", "band", "y_true", *CLASS_COLUMNS, "y_class", "base_majority",
                  "base_persistence", "scored")
_SCORE_COLUMNS = ("accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share")
_NAMES = ("down", "flat", "up")
DEFAULT_COLLAPSE_SHARE = 0.95


@dataclass(frozen=True, eq=False)
class ClassificationResult:
    """data-model.md ClassificationResult."""

    description: RunDescription
    plan: FoldPlan
    records: pd.DataFrame
    fold_metrics: pd.DataFrame
    aggregate: pd.Series
    mean_of_folds: pd.Series
    confusion: pd.DataFrame
    baselines: pd.DataFrame
    bands: pd.Series
    band_k: float


# ----------------------------------------------------------------------------- helpers


def _returns(df: pd.DataFrame) -> np.ndarray:
    if "log_return" in df.columns:
        return df["log_return"].to_numpy(dtype="float64")
    if "close" in df.columns:
        return _log_returns(df["close"])
    raise ValueError("the frame needs a 'log_return' or 'close' column")


def h_step_moves(df: pd.DataFrame, horizon: int) -> np.ndarray:
    """``Σ r[d−h+1..d]`` by row position (= ``log(C_d / C_{d−h})``); NaN if any term is missing."""
    r = pd.Series(_returns(df))
    return r.rolling(horizon, min_periods=horizon).sum().to_numpy()


def _check_inputs(template: Any, df: pd.DataFrame) -> None:
    if not isinstance(template, DirectionClassifier):
        raise ValueError(f"template must be a DirectionClassifier, got {type(template).__name__}")
    if template.is_fitted:
        raise ValueError(f"{template!r}: pass an unfitted classifier template; it is copied for every fold")
    if "log_return" not in df.columns and "close" not in df.columns:
        raise ValueError("the frame needs a 'log_return' or 'close' column")


def _majority(labels: np.ndarray) -> int:
    """Most frequent training class; ties (and no labels) go to flat (research R5)."""
    lab = labels[np.isfinite(labels)]
    counts = np.array([(lab == c).sum() for c in CLASS_ORDER])
    if counts.sum() == 0:
        return 0
    winners = np.flatnonzero(counts == counts.max())
    return int(CLASS_ORDER[winners[0]]) if winners.size == 1 else 0


def _one_hot(c: np.ndarray) -> np.ndarray:
    p = np.zeros((len(c), 3))
    p[np.arange(len(c)), np.asarray(c, dtype=int) + 1] = 1.0
    return p


def _counts(prefix: str, values: tuple[int, int, int] | None) -> dict[str, float]:
    if values is None:
        return {f"{prefix}_{n}": float("nan") for n in _NAMES}
    return {f"{prefix}_{n}": float(v) for n, v in zip(_NAMES, values)}


def _collapsed(y_class: np.ndarray, scored: np.ndarray, share: float) -> bool:
    c = y_class[scored]
    if c.size == 0:
        return False
    return bool(max((c == k).mean() for k in CLASS_ORDER) >= share)


# ----------------------------------------------------------------------------- one fold


def _run_classifier_fold(template: DirectionClassifier, df: pd.DataFrame, fold: Fold, moves: np.ndarray,
                         *, label: str, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit on ``train``, classify ``purge + test``, return the fold's test records and extras."""
    where = f"(test {fold.test_dates[0].date()}..{fold.test_dates[1].date()})"
    set_seed(seed)
    model = copy.deepcopy(template)
    try:
        model.fit(df.iloc[fold.train].copy(deep=True))
    except Exception as exc:  # noqa: BLE001 - wrapped with the fold context
        raise WalkForwardError(f"{label}: fit failed in fold {fold.number} {where}: "
                               f"{type(exc).__name__}: {exc}") from exc
    frame = df.iloc[fold.purge.start:fold.test.stop].copy(deep=True)
    try:
        out = model.predict(frame)
    except Exception as exc:  # noqa: BLE001
        raise WalkForwardError(f"{label}: predict failed in fold {fold.number} {where}: "
                               f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(out, pd.DataFrame) or len(out) != len(frame) \
            or any(c not in out.columns for c in (*CLASS_COLUMNS, "y_class")):
        raise WalkForwardError(f"{label}: fold {fold.number} {where}: predict must return "
                               f"{CLASS_COLUMNS} and y_class for every row it was given")
    out = out.iloc[len(fold.purge):]
    test_index = df.index[fold.test]
    if not out.index.equals(test_index):
        raise WalkForwardError(f"{label}: fold {fold.number} {where}: output index does not match the test rows")
    proba = out[list(CLASS_COLUMNS)].to_numpy(dtype="float64")
    if not np.all(np.isfinite(proba)):
        raise WalkForwardError(f"{label}: fold {fold.number} {where}: missing (NaN) probabilities")

    band = float(model.band_)
    h = template.horizon
    pos = np.arange(fold.test.start, fold.test.stop)
    move = moves[pos]
    prev = np.where(pos - h >= 0, moves[np.maximum(pos - h, 0)], np.nan)
    y_true = direction_labels(move, band)
    train_pos = np.arange(fold.train.start + h, fold.train.stop)   # targets inside the training rows
    majority = _majority(direction_labels(moves[train_pos], band))
    persistence = direction_labels(prev, band)

    records = pd.DataFrame({
        "fold": fold.number, "move": move, "band": band, "y_true": y_true,
        "p_down": proba[:, 0], "p_flat": proba[:, 1], "p_up": proba[:, 2],
        "y_class": out["y_class"].to_numpy(dtype="int64"),
        "base_majority": float(majority), "base_persistence": persistence,
    }, index=pd.DatetimeIndex(test_index, name="date"))
    records["scored"] = np.isfinite(y_true)

    try:
        train_counts = tuple(int(v) for v in model.summary.class_counts_fit)
    except Exception:  # noqa: BLE001 - doubles without a summary
        train_counts = None
    share = float(getattr(getattr(model, "config", None), "collapse_share", DEFAULT_COLLAPSE_SHARE))
    extras = {"band": band, "train_counts": train_counts, "collapse_share": share}
    return records, extras


# ----------------------------------------------------------------------------- assembly


def _scores(records: pd.DataFrame, share: float) -> dict[str, Any]:
    proba = records[list(CLASS_COLUMNS)].to_numpy(dtype="float64")
    m = classification_metrics(records["y_true"], records["y_class"], proba, move=records["move"])
    scored = records["scored"].to_numpy()
    out = {k: m[k] for k in ("n_scored", *_SCORE_COLUMNS, "n_dir_excluded")}
    out["n_test"] = len(records)
    out["n_unscored"] = int((~scored).sum())
    out["collapsed"] = _collapsed(records["y_class"].to_numpy(), scored, share)
    out.update(_counts("n_test", m["class_counts_true"]))
    return out


def _baseline_scores(records: pd.DataFrame, column: str) -> dict[str, Any]:
    c = records[column].to_numpy(dtype="float64")
    ok = np.isfinite(c)
    rec = records.copy()
    rec.loc[~ok, "y_true"] = np.nan        # a missing persistence class cannot be scored
    filled = np.where(ok, c, 0.0)
    m = classification_metrics(rec["y_true"], filled, _one_hot(filled), move=rec["move"])
    return {k: m[k] for k in ("n_scored", *_SCORE_COLUMNS, "n_dir_excluded")}


def _assemble_classification(template: DirectionClassifier, df: pd.DataFrame, plan: FoldPlan,
                             records: pd.DataFrame, extras: dict[int, dict[str, Any]], *, asset: str,
                             label: str, seed: int, evaluation: str) -> ClassificationResult:
    rows = []
    for fold in plan.folds:
        rec = records[records["fold"] == fold.number]
        ex = extras[fold.number]
        rows.append({"fold": fold.number, "test_start": fold.test_dates[0], "test_end": fold.test_dates[1],
                     **_scores(rec, ex["collapse_share"]), "band": ex["band"],
                     **_counts("n_train", ex["train_counts"])})
    fold_metrics = pd.DataFrame(rows).set_index("fold")

    share = extras[plan.folds[0].number]["collapse_share"]
    pooled = _scores(records, share)
    agg_order = ["n_test", "n_scored", "n_unscored", *_SCORE_COLUMNS, "n_dir_excluded", "collapsed",
                 "n_test_down", "n_test_flat", "n_test_up"]
    aggregate = pd.Series({k: float(pooled[k]) for k in agg_order}, name="aggregate", dtype="float64")
    mean_of_folds = fold_metrics[list(_SCORE_COLUMNS)].astype("float64").mean(skipna=True)
    mean_of_folds = mean_of_folds.rename("mean_of_folds")

    scored = records[records["scored"]]
    cm = classification_metrics(scored["y_true"], scored["y_class"],
                                scored[list(CLASS_COLUMNS)].to_numpy())["confusion"]
    confusion = pd.DataFrame(cm, index=pd.Index(CLASS_ORDER, name="true"),
                             columns=pd.Index(CLASS_ORDER, name="predicted"))
    baselines = pd.DataFrame({"majority": _baseline_scores(records, "base_majority"),
                              "persistence": _baseline_scores(records, "base_persistence")}).T
    bands = pd.Series({f.number: extras[f.number]["band"] for f in plan.folds}, name="band",
                      dtype="float64")
    bands.index.name = "fold"

    idx = records.index[records["scored"]]
    end = idx.max() if len(idx) else records.index.max()
    dropped = None
    if plan.dropped_last is not None:
        r = plan.dropped_last
        dropped = f"{df.index[r.start].date()}..{df.index[r.stop - 1].date()}"
    description = RunDescription(
        asset=asset, model=label, start=df.index[plan.folds[0].train.start], end=end,
        target="direction", horizon=template.horizon, fold_spec=plan.spec.to_dict(),
        n_folds=len(plan.folds), seed=seed, evaluation=evaluation, dropped_last=dropped,
    )
    return ClassificationResult(description=description, plan=plan, records=records,
                                fold_metrics=fold_metrics, aggregate=aggregate,
                                mean_of_folds=mean_of_folds, confusion=confusion, baselines=baselines,
                                bands=bands, band_k=float(template.band_k))


def _resolve_plan(template: DirectionClassifier, df: pd.DataFrame, plan: FoldPlan | None,
                  overrides: dict[str, Any]) -> FoldPlan:
    if plan is None:
        return make_folds(df.index, make_fold_spec(template.horizon, **overrides))
    if overrides:
        raise ValueError("pass either plan or fold overrides, not both")
    if plan.n_rows != len(df):
        raise ValueError(f"plan was built for {plan.n_rows} rows, the frame has {len(df)}")
    if plan.spec.purge_gap < template.horizon:
        raise ValueError(f"plan purge_gap={plan.spec.purge_gap} is smaller than horizon={template.horizon}")
    return plan


def walk_forward_classifier(template: DirectionClassifier, df: pd.DataFrame, *, asset: str,
                            label: str | None = None, plan: FoldPlan | None = None,
                            on_fold: OnFold | None = None, **overrides: Any) -> ClassificationResult:
    """Run ``template`` through walk-forward folds on ``df`` (contracts/classification_validation.md)."""
    _check_inputs(template, df)
    plan = _resolve_plan(template, df, plan, overrides)
    label = label or template.name
    seed = load_config().experiment.seed
    moves = h_step_moves(df, template.horizon)
    parts, extras = [], {}
    total = len(plan.folds)
    for done, fold in enumerate(plan.folds, start=1):
        rec, ex = _run_classifier_fold(template, df, fold, moves, label=label, seed=seed)
        parts.append(rec)
        extras[fold.number] = ex
        if on_fold is not None:
            on_fold(FoldProgress(label=label, fold=fold.number, done=done, total=total))
    records = pd.concat(parts)
    records = records[list(RECORD_COLUMNS)]
    return _assemble_classification(template, df, plan, records, extras, asset=asset, label=label,
                                    seed=seed, evaluation="walk_forward")
