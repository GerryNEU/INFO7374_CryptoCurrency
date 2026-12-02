"""Forecast UI service layer: validate, load, score, forecast ahead (spec 006, contracts/app_service.md).

Never imports Streamlit. Models are reached only through ``src.models.registry`` and the
``BaseForecaster`` contract; scoring reuses ``compare_models`` from feature 002 for both schemes.
Direction classifiers (spec 010) use ``walk_forward_classifier`` on the same plan, have target
``"direction"`` whatever the sidebar says, and get no forward forecast.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Mapping, MutableMapping

import numpy as np
import pandas as pd

from src.app.errors import UserFacingError, to_user_error
from src.app.settings import SCHEMES, AppSettings, load_app_settings
from src.config import load_config
from src.data.assets import resolve_asset
from src.data.cleaning import QualityReport
from src.data.errors import UnknownAssetError
from src.data.fetch import Fetcher
from src.data.loader import load_series
from src.models import registry
from src.models.base import OPTIONAL_COLUMNS
from src.seed import set_seed
from src.validation import (ClassificationResult, ComparisonResult, FoldPlan, OnFold, RunDescription,
                            compare_models, make_fold_spec, make_folds, walk_forward_classifier)
from src.validation.compare import BASELINE_LABEL
from src.validation.errors import FoldConfigError, WalkForwardError

TARGETS: tuple[str, ...] = ("price", "log_return")
SCHEME_LABELS = {"walk_forward": "walk-forward", "quick_split": "quick (single split)"}
WEEKDAY_NOTE = "Weekday calendar: exchange holidays are not modelled, so the date is approximate."
ModelOverrides = Mapping[str, Mapping[str, Any]]

# Hooks the page reads on every script run; tests replace them (the page script itself is re-executed
# by Streamlit, so its own globals cannot be patched).
MODEL_OVERRIDES: dict[str, dict[str, Any]] = {}


def get_fetcher() -> Fetcher | None:
    """Fetcher used by the page; ``None`` means the data layer's default (yfinance)."""
    return None


# ----------------------------------------------------------------------------- entities

@dataclass(frozen=True)
class RunRequest:
    """The user's selections (data-model.md RunRequest); hashable, the session result key."""

    ticker: str
    start: date
    end: date
    model: str
    target: str
    horizon: int
    scheme: str

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if isinstance(value, pd.Timestamp):
                object.__setattr__(self, name, value.date())
            elif isinstance(value, str):
                object.__setattr__(self, name, date.fromisoformat(value))
        try:  # aliases (JPY=X) become the canonical ticker; unknown ones are reported by validation
            object.__setattr__(self, "ticker", resolve_asset(self.ticker).ticker)
        except UnknownAssetError:
            pass
        if registry.is_classifier(self.model):   # spec 010 FR-019b: the target is ignored
            object.__setattr__(self, "target", registry.DIRECTION_TARGET)


@dataclass(frozen=True)
class ValidationIssue:
    field: str      # dates, start, end, asset, model, target, horizon, scheme
    message: str


@dataclass(frozen=True, eq=False)
class ScoredForecast:
    records: pd.DataFrame          # date-indexed: fold, y_true, y_pred, sigma, lower, upper, baseline_pred, scored
    metrics: pd.DataFrame          # rows model, naive
    plan: FoldPlan
    description: RunDescription    # the selected model's run description (report metadata)
    comparison: ComparisonResult | None = None   # model + naive on `plan`; reused by spec 008


@dataclass(frozen=True, eq=False)
class ScoredClassification:
    """A direction classifier's out-of-sample scores (spec 010, data-model.md ScoredClassification)."""

    result: ClassificationResult
    plan: FoldPlan
    description: RunDescription
    metrics: pd.DataFrame          # rows model, majority, persistence


@dataclass(frozen=True)
class ForwardForecast:
    origin_date: pd.Timestamp
    target_date: pd.Timestamp
    y_pred: float
    sigma: float | None
    lower: float | None
    upper: float | None
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    calendar_note: str | None


@dataclass(frozen=True, eq=False)
class RunResult:
    request: RunRequest
    scored: ScoredForecast | ScoredClassification
    forward: ForwardForecast | None          # None for direction classifiers (spec 010 FR-019a)
    report: dict[str, Any]
    quality: QualityReport
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def kind(self) -> str:
        """``"classifier"`` for a direction-classifier run, ``"forecaster"`` otherwise."""
        return "classifier" if isinstance(self.scored, ScoredClassification) else "forecaster"


# ----------------------------------------------------------------------------- validation

def _cutoff_and_mode() -> tuple[date, str]:
    h = load_config().data.holdout
    return h.cutoff, h.mode


def ensure_dev_mode() -> None:
    """The UI only produces development results; a final-eval config blocks it (research R8)."""
    _, mode = _cutoff_and_mode()
    if mode != "dev":
        raise UserFacingError(
            "config",
            f"The final holdout is unlocked (holdout.mode: {mode} in configs/data.yaml). "
            "The forecast UI only runs in development mode.",
            hint="Set holdout.mode back to dev; run final evaluation outside the app.")


def _estimated_rows(start: date, end: date, calendar: str) -> int:
    if end < start:
        return 0
    if calendar == "7d":
        return (end - start).days + 1
    return int(np.busday_count(start, end + timedelta(days=1)))


def _purge(horizon: int) -> int:
    return max(make_fold_spec(horizon).purge_gap, horizon)


def minimum_rows(req: RunRequest, settings: AppSettings) -> int:
    """Rows the scheme needs for one scored fold (research R9)."""
    if req.scheme == "walk_forward":
        spec = make_fold_spec(req.horizon)
        return spec.train_size + spec.purge_gap + spec.min_last_test
    q = settings.quick_split
    return q.min_train_rows + _purge(req.horizon) + q.min_test_rows


def validate_request(req: RunRequest, *, settings: AppSettings | None = None) -> list[ValidationIssue]:
    """Offline input checks before any download (FR-008)."""
    settings = settings or load_app_settings()
    cutoff, mode = _cutoff_and_mode()
    issues: list[ValidationIssue] = []

    try:
        asset = resolve_asset(req.ticker)
    except UnknownAssetError:
        asset = None
        issues.append(ValidationIssue("asset", f"Unknown asset {req.ticker!r}."))
    dates_ok = True
    if req.start >= req.end:
        dates_ok = False
        issues.append(ValidationIssue("dates", "The start date must be before the end date."))
    if mode == "dev" and req.start >= cutoff:
        dates_ok = False
        issues.append(ValidationIssue(
            "start", f"The start date must be before {cutoff}: data from then on are the locked "
                     "final holdout and are not available in development mode."))
    try:
        spec = registry.get(req.model)
        if not spec.user_selectable:
            raise KeyError(req.model)
    except KeyError:
        issues.append(ValidationIssue("model", f"Choose one of: "
                                      f"{', '.join(s.label for s in registry.selectable())}."))
    if registry.is_classifier(req.model):
        pass                       # classifiers always use the direction target (FR-019b)
    elif req.target not in TARGETS:
        issues.append(ValidationIssue("target", "The target must be price or log return."))
    horizon_ok = req.horizon in settings.allowed_horizons
    if not horizon_ok:
        issues.append(ValidationIssue("horizon", f"The horizon must be one of "
                                      f"{', '.join(map(str, settings.allowed_horizons))} days."))
    scheme_ok = req.scheme in SCHEMES
    if not scheme_ok:
        issues.append(ValidationIssue("scheme", "The scheme must be walk-forward or quick."))

    if dates_ok and asset is not None and horizon_ok and scheme_ok:
        end = min(req.end, cutoff - timedelta(days=1)) if mode == "dev" else req.end
        have = _estimated_rows(req.start, end, asset.calendar)
        need = minimum_rows(req, settings)
        if have < need:
            issues.append(ValidationIssue(
                "dates", f"The {SCHEME_LABELS[req.scheme]} scheme needs at least {need} trading days; "
                         f"this range has about {have}. Choose an earlier start date."))
    return issues


def estimate_folds(req: RunRequest, *, settings: AppSettings | None = None) -> int | None:
    """Approximate fold count from the calendar, before any download (FR-015a); None if invalid."""
    settings = settings or load_app_settings()
    if validate_request(req, settings=settings):
        return None
    cutoff, mode = _cutoff_and_mode()
    end = min(req.end, cutoff - timedelta(days=1)) if mode == "dev" else req.end
    n = _estimated_rows(req.start, end, resolve_asset(req.ticker).calendar)
    index = pd.date_range("2000-01-01", periods=n, freq="D")
    try:
        return len(make_folds(index, make_fold_spec(req.horizon, **_fold_overrides(req, n, settings))).folds)
    except FoldConfigError:
        return None


# ----------------------------------------------------------------------------- data and plan

def load_data(req: RunRequest, *, fetcher: Fetcher | None = None) -> tuple[pd.DataFrame, QualityReport]:
    try:
        return load_series(req.ticker, req.start, req.end, fetcher=fetcher)
    except Exception as exc:  # noqa: BLE001 - mapped to a user message
        raise to_user_error(exc, step="data") from exc


def quick_overrides(n_rows: int, horizon: int, settings: AppSettings) -> dict[str, Any]:
    """Fold overrides that make ``make_folds`` return exactly one chronological split (research R4)."""
    q = settings.quick_split
    test = max(math.ceil(q.test_fraction * n_rows), q.min_test_rows)
    gap = _purge(horizon)
    train = n_rows - gap - test
    if train < q.min_train_rows:
        raise FoldConfigError(f"series too short for the quick split: needs "
                              f"{q.min_train_rows + gap + test} rows, got {n_rows}")
    return {"scheme": "expanding", "train_size": train, "test_size": test, "step": test,
            "purge_gap": gap, "min_last_test_fraction": 1.0}


def _fold_overrides(req: RunRequest, n_rows: int, settings: AppSettings) -> dict[str, Any]:
    return quick_overrides(n_rows, req.horizon, settings) if req.scheme == "quick_split" else {}


def fold_overrides(req: RunRequest, n_rows: int, settings: AppSettings) -> dict[str, Any]:
    """Fold overrides for ``req.scheme`` (shared with the 008 comparison so both build one plan)."""
    return _fold_overrides(req, n_rows, settings)


def plan_summary(req: RunRequest, df: pd.DataFrame, *, settings: AppSettings | None = None) -> FoldPlan:
    """The exact fold plan a run will use (shown before running, FR-015a)."""
    settings = settings or load_app_settings()
    try:
        return make_folds(df.index, make_fold_spec(req.horizon, **_fold_overrides(req, len(df), settings)))
    except FoldConfigError as exc:
        raise to_user_error(exc, step="input") from exc


# ----------------------------------------------------------------------------- scoring

_RECORD_COLUMNS = ["fold", "y_true", "y_pred", *OPTIONAL_COLUMNS, "baseline_pred", "scored"]
_METRIC_COLUMNS = ["rmse", "mae", "mape", "dir_acc", "rmse_ratio", "mae_ratio", "n_test", "n_scored"]


def _build(req: RunRequest, overrides: ModelOverrides | None):
    return registry.build(req.model, req.target, req.horizon, **dict((overrides or {}).get(req.model, {})))


def run_scored(req: RunRequest, df: pd.DataFrame, *, on_fold: OnFold | None = None,
               settings: AppSettings | None = None,
               model_overrides: ModelOverrides | None = None) -> ScoredForecast:
    """Out-of-sample forecasts of the selected model and the naive baseline on one shared plan."""
    settings = settings or load_app_settings()
    try:
        overrides = _fold_overrides(req, len(df), settings)
        cmp = compare_models({req.model: _build(req, model_overrides)}, df, asset=req.ticker,
                             on_fold=on_fold, **overrides)
    except FoldConfigError as exc:
        raise to_user_error(exc, step="input") from exc
    except WalkForwardError as exc:
        raise to_user_error(exc, step="fit") from exc
    except Exception as exc:  # noqa: BLE001
        raise to_user_error(exc, step="fit") from exc

    res, base = cmp.results[req.model], cmp.results[BASELINE_LABEL]
    records = res.records.copy()
    records["baseline_pred"] = base.records["y_pred"].reindex(records.index)
    records = records[[c for c in _RECORD_COLUMNS if c in records.columns]]

    table = cmp.table.rename(index={req.model: "model", BASELINE_LABEL: "naive"}).loc[["model", "naive"]]
    metrics = table[[c for c in _METRIC_COLUMNS if c in table.columns]].astype("float64")
    metrics.index.name = None
    return ScoredForecast(records=records, metrics=metrics, plan=cmp.plan, description=res.description,
                          comparison=cmp)


CLASSIFICATION_COLUMNS = ["accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share",
                          "n_scored"]


def run_classified(req: RunRequest, df: pd.DataFrame, *, on_fold: OnFold | None = None,
                   settings: AppSettings | None = None,
                   model_overrides: ModelOverrides | None = None) -> ScoredClassification:
    """Walk-forward scores of a direction classifier on the plan ``run_scored`` would use (spec 010)."""
    settings = settings or load_app_settings()
    try:
        overrides = _fold_overrides(req, len(df), settings)
        res = walk_forward_classifier(_build(req, model_overrides), df, asset=req.ticker,
                                      label=req.model, on_fold=on_fold, **overrides)
    except FoldConfigError as exc:
        raise to_user_error(exc, step="input") from exc
    except Exception as exc:  # noqa: BLE001 - WalkForwardError and model errors
        raise to_user_error(exc, step="fit") from exc
    rows = {"model": res.aggregate, "majority": res.baselines.loc["majority"],
            "persistence": res.baselines.loc["persistence"]}
    metrics = pd.DataFrame({k: v.reindex(CLASSIFICATION_COLUMNS) for k, v in rows.items()}).T
    return ScoredClassification(result=res, plan=res.plan, description=res.description,
                                metrics=metrics.astype("float64"))


# ----------------------------------------------------------------------------- forward forecast

def _future_index(last: pd.Timestamp, h: int, calendar: str) -> pd.DatetimeIndex:
    if calendar == "7d":
        idx = pd.date_range(last + pd.Timedelta(days=1), periods=h, freq="D")
    else:
        idx = pd.bdate_range(last + pd.offsets.BDay(1), periods=h)
    return pd.DatetimeIndex(idx, name="date")


def _finite_or_none(row: pd.Series, col: str) -> float | None:
    if col not in row.index:
        return None
    v = float(row[col])
    return v if np.isfinite(v) else None


def run_forward(req: RunRequest, df: pd.DataFrame, *, calendar: str,
                model_overrides: ModelOverrides | None = None) -> ForwardForecast:
    """One unscored forecast ``h`` trading days after the last row, fit on all of ``df`` (research R6)."""
    set_seed(load_config().experiment.seed)
    model = _build(req, model_overrides)
    try:
        model.fit(df.copy(deep=True))
        future = pd.DataFrame(np.nan, index=_future_index(df.index[-1], req.horizon, calendar),
                              columns=df.columns)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # placeholder rows are NaN by design
            out = model.predict(future)
    except Exception as exc:  # noqa: BLE001
        raise UserFacingError("forecast", f"{registry.get(req.model).label}: the forecast past the end "
                              f"date failed ({type(exc).__name__}: {exc}).") from exc
    row = out.iloc[-1]
    y = _finite_or_none(row, "y_pred")
    if y is None:
        raise UserFacingError("forecast", f"{registry.get(req.model).label}: the forecast past the end "
                              "date is not a finite number.")
    return ForwardForecast(origin_date=df.index[-1], target_date=out.index[-1], y_pred=y,
                           sigma=_finite_or_none(row, "sigma"), lower=_finite_or_none(row, "lower"),
                           upper=_finite_or_none(row, "upper"), fit_start=df.index[0],
                           fit_end=df.index[-1],
                           calendar_note=None if calendar == "7d" else WEEKDAY_NOTE)


# ----------------------------------------------------------------------------- whole run

def _report(req: RunRequest, quality: QualityReport, scored: ScoredForecast | ScoredClassification,
            forward: ForwardForecast | None, settings: AppSettings) -> dict[str, Any]:
    from src.app.report import build_report  # local: report imports this module's entities
    return build_report(req, quality, scored, forward, settings=settings)


def run(req: RunRequest, *, fetcher: Fetcher | None = None, on_fold: OnFold | None = None,
        settings: AppSettings | None = None,
        model_overrides: ModelOverrides | None = None,
        data: tuple[pd.DataFrame, QualityReport] | None = None) -> RunResult:
    """Validate, load, score and forecast ahead; every failure is a ``UserFacingError`` (FR-023).

    ``data`` lets the page pass the output of its cached ``load_data`` (constitution: st.cache_data).
    """
    step = "config"
    try:
        settings = settings or load_app_settings()
        ensure_dev_mode()
        step = "input"
        issues = validate_request(req, settings=settings)
        if issues:
            raise UserFacingError("input", " ".join(i.message for i in issues))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            step = "data"
            df, quality = data if data is not None else load_data(req, fetcher=fetcher)
            step = "fit"
            forward: ForwardForecast | None = None
            if registry.is_classifier(req.model):
                scored = run_classified(req, df, on_fold=on_fold, settings=settings,
                                        model_overrides=model_overrides)
            else:
                scored = run_scored(req, df, on_fold=on_fold, settings=settings,
                                    model_overrides=model_overrides)
                step = "forecast"
                forward = run_forward(req, df, calendar=resolve_asset(req.ticker).calendar,
                                      model_overrides=model_overrides)
        report = _report(req, quality, scored, forward, settings)
    except Exception as exc:  # noqa: BLE001 - BaseException (UI stop) is deliberately not caught
        raise to_user_error(exc, step=step) from exc

    notes: list[str] = []
    for w in caught:
        if issubclass(w.category, UserWarning):
            text = str(w.message)
            if text not in notes:
                notes.append(text)
    if forward is not None and forward.calendar_note:
        notes.append(forward.calendar_note)
    return RunResult(request=req, scored=scored, forward=forward, report=report, quality=quality,
                     notes=tuple(notes))


def store_run(results: MutableMapping[RunRequest, RunResult], req: RunRequest,
              run_fn: Callable[[], RunResult]) -> RunResult:
    """Run and store; on any exception (including a UI stop) ``results`` is unchanged (FR-015b)."""
    result = run_fn()
    results[req] = result
    return result
