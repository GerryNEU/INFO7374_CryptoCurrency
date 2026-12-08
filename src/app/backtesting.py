"""Backtest tab and model leaderboard service layer (spec 008, contracts/app_backtesting.md).

Never imports Streamlit. Models are reached only through ``src.models.registry`` and
``walk_forward``; backtests only through ``src.strategy``. Nothing here loads data: callers pass
the ``prices`` frame the run used (the page's cached ``load_data`` output), so the locked holdout
cannot be reached from this module.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from src.app import service
from src.app.errors import UserFacingError, to_user_error
from src.app.service import ModelOverrides, RunRequest, RunResult, ValidationIssue
from src.app.settings import AppSettings, load_app_settings
from src.data.assets import resolve_asset
from src.data.errors import UnknownAssetError
from src.models import registry
from src.models.naive import NaiveForecaster
from src.strategy import (BacktestComparison, BacktestError, BacktestResult, BacktestSettings,
                          backtest_comparison, load_backtest_settings, run_backtest, run_class_backtest)
from src.strategy.signals import CLASS_COLUMNS as PROBA_COLUMNS
from src.strategy.compare import BUY_AND_HOLD, TABLE_MEASURES
from src.strategy.settings import FILLS, SIGNAL_MODES
from src.validation import (ClassificationResult, ComparisonResult, OnFold, WalkForwardResult, make_fold_spec,
                            make_folds, walk_forward_classifier)
from src.validation.compare import BASELINE_LABEL, comparison_table
from src.validation.errors import FoldConfigError
from src.validation.results import FoldProgress
from src.validation.runner import walk_forward

__all__ = [
    "BacktestKnobs", "default_knobs", "validate_knobs", "to_settings",
    "backtest_run",
    "ComparisonRequest", "ComparisonEstimate", "ComparisonRun", "validate_comparison",
    "matching_run", "estimate_comparison", "run_comparison",
    "Leaderboard", "NAIVE_NOTES", "BUY_HOLD_NOTE", "FORECAST_COLUMNS", "CLASS_COLUMNS", "leaderboard",
    "measure_view", "display_label", "leaderboard_csv", "comparison_json",
]

SHORT_HINT = "Choose a longer date range or the walk-forward scheme."
NAIVE_NOTES: Mapping[str, str] = {
    "price": "never trades: the forecast equals today's price, so the implied move is 0",
    "log_return": "momentum: trades the sign of the last h-day return",
}
BUY_HOLD_NOTE = "benchmark"
FORECAST_COLUMNS: tuple[str, ...] = ("rmse", "mae", "mape", "dir_acc", "rmse_ratio")
CLASS_COLUMNS: tuple[str, ...] = ("bal_acc", "log_loss", "flat_share")     # spec 010, NaN for forecasters
MEASURE_LABELS = {"total_return": "Total return", "annual_return": "CAGR",
                  "annual_vol": "Annual volatility", "sharpe": "Sharpe", "max_drawdown": "Max drawdown",
                  "calmar": "Calmar", "turnover": "Turnover", "exposure_share": "Time in market",
                  "hit_rate": "Profitable days", "total_cost": "Cost drag (sum)"}
FORECAST_LABELS = {"rmse": "RMSE", "mae": "MAE", "mape": "MAPE (%)", "dir_acc": "Directional accuracy",
                   "rmse_ratio": "RMSE / naive"}
CLASS_LABELS = {"bal_acc": "Balanced accuracy", "log_loss": "Log loss", "flat_share": "Flat calls"}
_SHARED_FIELDS = ("asset", "target", "horizon", "start", "end", "n_days", "evaluation", "signal_mode",
                  "dead_band", "fill", "missing_forecast", "cost_per_side", "risk_free_rate",
                  "annualization_factor", "calendar", "min_confidence")


def _backtest_error(exc: BacktestError) -> UserFacingError:
    return UserFacingError("backtest", f"The backtest could not run: {exc}", hint=SHORT_HINT)


# ----------------------------------------------------------------------------- knobs

@dataclass(frozen=True)
class BacktestKnobs:
    """Trading-rule settings the user may change; one set is shared by both tabs (FR-021)."""

    signal_mode: str
    dead_band: float
    fill: str
    cost_per_side: float
    min_confidence: float = 0.0      # spec 010: class signals only; forecaster backtests ignore it


def default_knobs() -> BacktestKnobs:
    """The editable values from ``configs/backtest.yaml`` (Reset restores these)."""
    s = load_backtest_settings()
    return BacktestKnobs(signal_mode=s.signal_mode, dead_band=float(s.dead_band), fill=s.fill,
                         cost_per_side=float(s.cost_per_side), min_confidence=float(s.min_confidence))


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_knobs(knobs: BacktestKnobs, *, settings: AppSettings | None = None) -> list[ValidationIssue]:
    """Offline checks of the editable settings (FR-007, FR-020); bounds from ``app.yaml``."""
    ui = (settings or load_app_settings()).backtest_ui
    issues: list[ValidationIssue] = []
    if knobs.signal_mode not in SIGNAL_MODES:
        issues.append(ValidationIssue("signal_mode", f"Choose one of {', '.join(SIGNAL_MODES)}."))
    if knobs.fill not in FILLS:
        issues.append(ValidationIssue("fill", f"Choose one of {', '.join(FILLS)}."))
    c = knobs.cost_per_side
    if not _number(c) or c <= 0 or c > ui.max_cost_per_side:
        issues.append(ValidationIssue(
            "cost_per_side", f"The cost per side must be above 0% and at most "
                             f"{ui.max_cost_per_side * 100:g}%: every backtest charges costs."))
    b = knobs.dead_band
    if not _number(b) or b < 0 or b > ui.max_dead_band:
        issues.append(ValidationIssue(
            "dead_band", f"The dead band must be between 0% and {ui.max_dead_band * 100:g}%."))
    m = knobs.min_confidence
    if not _number(m) or m < 0 or m > ui.max_min_confidence:
        issues.append(ValidationIssue(
            "min_confidence", f"The minimum confidence must be between 0 and {ui.max_min_confidence:g}."))
    return issues


def to_settings(knobs: BacktestKnobs) -> BacktestSettings:
    """``backtest.yaml`` with the knobs replaced; other fields stay as configured."""
    issues = validate_knobs(knobs)
    if issues:
        raise UserFacingError("input", " ".join(i.message for i in issues))
    return load_backtest_settings().with_overrides(
        signal_mode=knobs.signal_mode, dead_band=float(knobs.dead_band), fill=knobs.fill,
        cost_per_side=float(knobs.cost_per_side), min_confidence=float(knobs.min_confidence))


# ----------------------------------------------------------------------------- single-model backtest

def backtest_run(result: RunResult, prices: pd.DataFrame, knobs: BacktestKnobs) -> BacktestResult:
    """Backtest the run's own out-of-sample forecasts; no model is fitted (FR-002)."""
    req, d = result.request, result.scored.description
    meta = {"model": req.model, "validation_scheme": req.scheme, "evaluation": d.evaluation,
            "fold_spec": d.fold_spec}
    settings = to_settings(knobs)
    try:
        if result.kind == "classifier":   # spec 010: class signals, dead band unused
            res = result.scored.result
            return run_class_backtest(res.records[list(PROBA_COLUMNS)], prices, asset=req.ticker,
                                      horizon=req.horizon, settings=settings,
                                      meta={**meta, "band_k": res.band_k})
        return run_backtest(result.scored.records["y_pred"], prices, asset=req.ticker,
                            target=req.target, horizon=req.horizon, settings=settings, meta=meta)
    except BacktestError as exc:
        raise _backtest_error(exc) from exc


# ----------------------------------------------------------------------------- comparison

def _ordered_models(models: Any) -> tuple[str, ...]:
    seen = list(dict.fromkeys(str(m) for m in (models or ())))
    known = [k for k in registry.REGISTRY if k in seen]
    return tuple(known + [m for m in seen if m not in registry.REGISTRY])


@dataclass(frozen=True)
class ComparisonRequest:
    """Inputs of a model comparison (data-model.md ComparisonRequest); hashable session key."""

    ticker: str
    start: date
    end: date
    target: str
    horizon: int
    scheme: str
    models: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if isinstance(value, pd.Timestamp):
                object.__setattr__(self, name, value.date())
            elif isinstance(value, str):
                object.__setattr__(self, name, date.fromisoformat(value))
        try:
            object.__setattr__(self, "ticker", resolve_asset(self.ticker).ticker)
        except UnknownAssetError:
            pass
        object.__setattr__(self, "models", _ordered_models(self.models))
        object.__setattr__(self, "horizon", int(self.horizon))


def matching_run(creq: ComparisonRequest, model: str) -> RunRequest:
    """The single-model ``RunRequest`` with the same inputs (reuse lookup, FR-010a)."""
    return RunRequest(ticker=creq.ticker, start=creq.start, end=creq.end, model=model,
                      target=creq.target, horizon=creq.horizon, scheme=creq.scheme)


def validate_comparison(creq: ComparisonRequest, *, settings: AppSettings | None = None
                        ) -> list[ValidationIssue]:
    """The 006 input checks plus the model list (FR-010)."""
    settings = settings or load_app_settings()
    selectable = [s.key for s in registry.selectable()]
    issues: list[ValidationIssue] = []
    if not creq.models:
        issues.append(ValidationIssue("models", "Choose at least one model to compare."))
    bad = [m for m in creq.models if m not in selectable]
    if bad:
        issues.append(ValidationIssue("models", f"Unknown or non-selectable model(s): {', '.join(bad)}. "
                                      f"Choose from {', '.join(selectable)}."))
    probe = next((m for m in creq.models if m in selectable), selectable[0])
    issues += [i for i in service.validate_request(matching_run(creq, probe), settings=settings)
               if i.field != "model"]
    return issues


@dataclass(frozen=True)
class ComparisonEstimate:
    n_folds: int | None
    n_fits: int | None
    reused: tuple[str, ...]
    slow: tuple[str, ...]


def _reusable(creq: ComparisonRequest, model: str, runs: Mapping[RunRequest, RunResult]
              ) -> RunResult | None:
    r = runs.get(matching_run(creq, model))
    if r is None:
        return None
    if r.kind == "classifier":
        return r
    if r.scored.comparison is None or model not in r.scored.comparison.results:
        return None
    return r


def estimate_comparison(creq: ComparisonRequest, *, settings: AppSettings | None = None,
                        runs: Mapping[RunRequest, RunResult] | None = None) -> ComparisonEstimate:
    """Folds and fits before running (FR-016); ``None`` counts when the inputs are invalid."""
    settings = settings or load_app_settings()
    runs = runs or {}
    if validate_comparison(creq, settings=settings):
        return ComparisonEstimate(None, None, (), ())
    reused = tuple(m for m in creq.models if _reusable(creq, m, runs) is not None)
    slow = tuple(m for m in creq.models if m in settings.slow_models and m not in reused)
    n_folds = service.estimate_folds(matching_run(creq, creq.models[0]), settings=settings)
    if n_folds is None:
        return ComparisonEstimate(None, None, reused, slow)
    jobs = len(creq.models) - len(reused) + (0 if reused else 1)
    return ComparisonEstimate(n_folds, n_folds * jobs, reused, slow)


@dataclass(frozen=True, eq=False)
class ComparisonRun:
    """Forecasts of every chosen model plus naive on one plan (data-model.md ComparisonRun)."""

    request: ComparisonRequest
    result: ComparisonResult
    failed: dict[str, str] = field(default_factory=dict)
    reused: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def run_comparison(creq: ComparisonRequest, df: pd.DataFrame, *, on_fold: OnFold | None = None,
                   settings: AppSettings | None = None,
                   model_overrides: ModelOverrides | None = None,
                   runs: Mapping[RunRequest, RunResult] | None = None) -> ComparisonRun:
    """Walk-forward every chosen model on one shared plan; one failing model does not stop the rest.

    A ``BaseException`` (UI stop or rerun) propagates and nothing is returned (FR-017).
    """
    try:
        settings = settings or load_app_settings()
        service.ensure_dev_mode()
    except Exception as exc:  # noqa: BLE001
        raise to_user_error(exc, step="config") from exc
    issues = validate_comparison(creq, settings=settings)
    if issues:
        raise UserFacingError("input", " ".join(i.message for i in issues))
    runs = runs or {}
    overrides = model_overrides or {}
    base_req = matching_run(creq, creq.models[0])
    try:
        plan = make_folds(df.index, make_fold_spec(
            creq.horizon, **service.fold_overrides(base_req, len(df), settings)))
    except FoldConfigError as exc:
        raise to_user_error(exc, step="input") from exc

    found: dict[str, WalkForwardResult | ClassificationResult] = {}
    naive: WalkForwardResult | None = None
    for m in creq.models:
        r = _reusable(creq, m, runs)
        if r is not None and r.kind == "classifier":
            if r.scored.plan == plan:
                found[m] = r.scored.result
        elif r is not None and r.scored.plan == plan and r.scored.comparison.plan == plan:
            found[m] = r.scored.comparison.results[m]
            naive = naive or r.scored.comparison.results[BASELINE_LABEL]
    reused = tuple(found)
    to_fit = [m for m in creq.models if m not in found]
    n_per = len(plan.folds)
    total = n_per * (len(to_fit) + (0 if naive is not None else 1))
    job = 0

    def callback() -> OnFold | None:
        if on_fold is None:
            return None
        base = job * n_per

        def cb(p: FoldProgress) -> None:
            on_fold(FoldProgress(label=p.label, fold=p.fold, done=base + p.done, total=total))
        return cb

    failed: dict[str, str] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if naive is None:
            try:
                naive = walk_forward(NaiveForecaster(creq.target, creq.horizon), df, asset=creq.ticker,
                                     label=BASELINE_LABEL, plan=plan, on_fold=callback())
            except Exception as exc:  # noqa: BLE001
                raise to_user_error(exc, step="fit") from exc
            job += 1
        for m in to_fit:
            try:
                model = registry.build(m, creq.target, creq.horizon, **dict(overrides.get(m, {})))
                runner = walk_forward_classifier if registry.is_classifier(m) else walk_forward
                found[m] = runner(model, df, asset=creq.ticker, label=m, plan=plan, on_fold=callback())
            except Exception as exc:  # noqa: BLE001 - BaseException (UI stop) is not caught
                failed[m] = to_user_error(exc, step="fit").message
            job += 1

    if not found:
        listing = "; ".join(f"{registry.get(m).label}: {msg}" for m, msg in failed.items())
        raise UserFacingError("fit", f"Every model failed: {listing}",
                              hint="Try another target, horizon or a longer date range.")
    results = {m: found[m] for m in creq.models if m in found}
    results[BASELINE_LABEL] = naive
    notes: list[str] = []
    for w in caught:
        if issubclass(w.category, UserWarning) and str(w.message) not in notes:
            notes.append(str(w.message))
    result = ComparisonResult(table=comparison_table(results), results=results, plan=plan,
                              baseline_label=BASELINE_LABEL)
    return ComparisonRun(request=creq, result=result, failed=failed, reused=reused, notes=tuple(notes))


# ----------------------------------------------------------------------------- leaderboard

def display_label(key: str) -> str:
    if key == BASELINE_LABEL:
        return "Naive (baseline)"
    if key == BUY_AND_HOLD:
        return "Buy-and-hold"
    try:
        return registry.get(key).label
    except KeyError:
        return key


@dataclass(frozen=True, eq=False)
class Leaderboard:
    """Backtest leaderboard of one comparison under one set of knobs (data-model.md Leaderboard)."""

    request: ComparisonRequest
    table: pd.DataFrame
    backtests: BacktestComparison
    period: tuple[pd.Timestamp, pd.Timestamp, int]
    knobs: BacktestKnobs
    description: dict[str, Any]
    failed: dict[str, str]


def leaderboard(run: ComparisonRun, prices: pd.DataFrame, knobs: BacktestKnobs) -> Leaderboard:
    """Net/gross backtest measures plus forecast metrics, one row per label (FR-011–FR-014)."""
    settings = to_settings(knobs)
    try:
        bc = backtest_comparison(run.result, prices, settings=settings)
    except BacktestError as exc:
        raise _backtest_error(exc) from exc
    table = bc.table.copy()
    forecast = run.result.table.reindex(table.index)
    for col in (*FORECAST_COLUMNS, *CLASS_COLUMNS):
        table[col] = (forecast[col].astype("float64") if col in forecast.columns
                      else pd.Series(np.nan, index=table.index))
    note = pd.Series("", index=table.index, dtype="object")
    note[BASELINE_LABEL] = NAIVE_NOTES[run.request.target]
    note[BUY_AND_HOLD] = BUY_HOLD_NOTE
    for label, res in run.result.results.items():
        if isinstance(res, ClassificationResult):
            note[label] = (f"direction classifier (band k={res.band_k:g}, "
                           f"min confidence {settings.min_confidence:g})")
    table["note"] = note
    table = table.sort_values("sharpe_net", ascending=False, na_position="last", kind="stable")
    table.index.name = "label"

    first = next(iter(bc.results.values())).description
    shared = {k: v for k, v in first.to_dict().items() if k in _SHARED_FIELDS}
    shared["validation_scheme"] = run.request.scheme
    return Leaderboard(request=run.request, table=table, backtests=bc,
                       period=(first.start, first.end, first.n_days), knobs=knobs,
                       description=shared, failed=dict(run.failed))


def measure_view(lb: Leaderboard, basis: Literal["net", "gross"]) -> pd.DataFrame:
    """Display table: one basis of the backtest measures, forecast metrics and notes."""
    if basis not in ("net", "gross"):
        raise ValueError(f"basis must be 'net' or 'gross', got {basis!r}")
    cols = {f"{m}_{basis}": f"{MEASURE_LABELS[m]} ({basis})" for m in TABLE_MEASURES}
    view = lb.table[list(cols)].rename(columns=cols)
    for col in FORECAST_COLUMNS:
        view[FORECAST_LABELS[col]] = lb.table[col]
    for col in CLASS_COLUMNS:
        view[CLASS_LABELS[col]] = lb.table[col]
    view["Note"] = lb.table["note"]
    view.index = [display_label(k) for k in lb.table.index]
    view.index.name = "Model"
    return view


def leaderboard_csv(lb: Leaderboard) -> str:
    """Every column, one row per label, with display names and the common period (FR-019)."""
    frame = lb.table.reset_index()
    frame.insert(1, "display", [display_label(k) for k in frame["label"]])
    frame["period_start"] = lb.period[0].date().isoformat()
    frame["period_end"] = lb.period[1].date().isoformat()
    return frame.to_csv(index=False, float_format="%.17g")


def _clean(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def comparison_json(lb: Leaderboard) -> str:
    """Request, shared settings, period, every row and failed models; NaN written as null."""
    r = lb.request
    rows = {str(label): {str(col): _clean(v) for col, v in row.items()}
            for label, row in lb.table.iterrows()}
    payload = {
        "request": {"ticker": r.ticker, "start": r.start.isoformat(), "end": r.end.isoformat(),
                    "target": r.target, "horizon": r.horizon, "scheme": r.scheme,
                    "models": list(r.models)},
        "settings": {k: _clean(v) for k, v in lb.description.items()},
        "period": {"start": lb.period[0].date().isoformat(), "end": lb.period[1].date().isoformat(),
                   "n_days": int(lb.period[2])},
        "rows": rows,
        "failed": dict(lb.failed),
    }
    return json.dumps(payload, indent=2, allow_nan=False)
