"""Development-period model comparison grid (spec 009 US2, FR-010–FR-012; research R3, R7).

One shared fold plan per (target, horizon); models run one at a time so a failure is recorded
without stopping the others (FR-011); the naive baseline is always added. Results can be saved to
and reloaded from tracked text files so the report never needs a refit.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Literal, Mapping

import pandas as pd

from src.analysis.eda import load_dev_frame
from src.analysis.labels import RunLabel, costs_text
from src.analysis.manifest import _code_version, current_settings, fingerprint
from src.analysis.settings import BASELINE_KEY, AnalysisSettings
from src.data.fetch import Fetcher
from src.strategy.compare import BUY_AND_HOLD, TABLE_MEASURES, backtest_comparison
from src.strategy.errors import BacktestError
from src.strategy.results import BacktestComparison, BacktestDescription, BacktestResult
from src.strategy.settings import load_backtest_settings
from src.validation.compare import BASELINE_LABEL, comparison_table
from src.validation.folds import Fold, FoldPlan, FoldSpec, make_fold_spec, make_folds
from src.validation.results import ComparisonResult, FoldProgress, OnFold, RunDescription, WalkForwardResult
from src.validation.runner import walk_forward

__all__ = ["GridGroup", "GridRun", "run_grid", "save_grid", "load_grid", "forecast_leaderboard",
           "backtest_leaderboard", "failures_table", "progress_printer", "label_key", "grid_label",
           "GRID_FILE"]

GRID_FILE = "grid.json"
_METRICS = ("n_scored", "rmse", "mae", "mape", "dir_acc", "rmse_ratio", "mae_ratio")


def label_key(label: str) -> str:
    """Model key for a result label (the baseline label maps to ``naive``)."""
    return BASELINE_KEY if label == BASELINE_LABEL else label


@dataclass(eq=False)
class GridGroup:
    """One (target, horizon) of the grid (data-model.md GridGroup)."""

    target: str
    horizon: int
    comparison: ComparisonResult
    backtest: BacktestComparison | None
    backtest_error: str | None = None
    plan_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(eq=False)
class GridRun:
    """All groups of one grid run (data-model.md GridRun)."""

    settings_fingerprint: str
    asset: str
    start: pd.Timestamp
    end: pd.Timestamp
    price_source: str
    cells: dict[tuple[str, int], GridGroup]
    failed: dict[tuple[str, str, int], str]
    created_at: str
    code_version: str
    directory: Path


def progress_printer(every: int = 10) -> OnFold:
    """An ``on_fold`` callback that prints a short progress line every ``every`` folds."""

    def report(p: FoldProgress) -> None:
        if p.done == p.total or p.done % every == 0:
            print(f"  {p.label}: fold {p.done}/{p.total}", file=sys.stdout, flush=True)

    return report


def run_grid(settings: AnalysisSettings, *, fetcher: Fetcher | None = None,
             on_fold: OnFold | None = None,
             overrides: Mapping[str, Mapping[str, Any]] | None = None) -> GridRun:
    """Walk-forward every grid cell on development data, then backtest each group.

    ``overrides`` (tests only) passes constructor arguments per model key, e.g. tiny RNN settings.
    """
    from src.models.registry import build   # lazy: pulls in torch

    df, _ = load_dev_frame(settings, settings.comparison_start, fetcher=fetcher)   # guard inside
    overrides = overrides or {}
    cells: dict[tuple[str, int], GridGroup] = {}
    failed: dict[tuple[str, str, int], str] = {}
    for target, horizon in settings.groups():
        models = settings.models_for(target, horizon)
        try:
            plan = make_folds(df.index, make_fold_spec(horizon))
        except Exception as exc:  # noqa: BLE001 - a bad plan fails the whole group, not the run
            for key in models:
                failed[(key, target, horizon)] = f"fold plan: {type(exc).__name__}: {exc}"
            continue
        results: dict[str, WalkForwardResult] = {}
        for key in models:
            try:
                model = build(key, target, horizon, **dict(overrides.get(key, {})))
                results[key] = walk_forward(model, df, asset=settings.asset, label=key, plan=plan,
                                            on_fold=on_fold)
            except Exception as exc:  # noqa: BLE001 - FR-011: record and continue
                failed[(key, target, horizon)] = f"{type(exc).__name__}: {exc}"
        results[BASELINE_LABEL] = walk_forward(build(BASELINE_KEY, target, horizon), df,
                                               asset=settings.asset, label=BASELINE_LABEL, plan=plan)
        comparison = ComparisonResult(table=comparison_table(results), results=results, plan=plan,
                                      baseline_label=BASELINE_LABEL)
        bt, bt_error = None, None
        try:
            bt = backtest_comparison(comparison, df)
        except BacktestError as exc:
            bt_error = str(exc)
        cells[(target, horizon)] = GridGroup(target, horizon, comparison, bt, bt_error,
                                             {"n_folds": len(plan.folds), **plan.spec.to_dict()})
    return GridRun(
        settings_fingerprint=fingerprint(current_settings(settings)),
        asset=settings.asset, start=df.index[0], end=df.index[-1], price_source=settings.price_source,
        cells=cells, failed=failed,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        code_version=_code_version(), directory=settings.outputs.dev,
    )


# --------------------------------------------------------------------------------- tables
def grid_label(run: GridRun, *, trading: bool) -> RunLabel:
    """FR-008 label for a grid-wide table; target and horizon are columns of the table itself."""
    schemes = {g.plan_summary.get("scheme") for g in run.cells.values()} or {"expanding"}
    return RunLabel(run.asset, run.start, run.end, "walk-forward", scheme="/".join(sorted(map(str, schemes))),
                    costs=costs_text(load_backtest_settings()) if trading else None)


def forecast_leaderboard(run: GridRun) -> pd.DataFrame:
    """One row per (model, target, horizon), naive included; failed cells are omitted."""
    rows = []
    for (target, horizon), g in run.cells.items():
        for label, row in g.comparison.table.iterrows():
            rows.append({"model": label, "target": target, "horizon": horizon,
                         **{m: row.get(m, math.nan) for m in _METRICS}})
    out = pd.DataFrame(rows, columns=["model", "target", "horizon", *_METRICS])
    for col in _METRICS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def backtest_leaderboard(run: GridRun, basis: Literal["net", "gross"] = "net") -> pd.DataFrame:
    """Trading measures per (model, target, horizon) plus buy-and-hold, on one cost basis."""
    if basis not in ("net", "gross"):
        raise ValueError(f"basis must be 'net' or 'gross', got {basis!r}")
    rows = []
    for (target, horizon), g in run.cells.items():
        if g.backtest is None:
            continue
        for label, row in g.backtest.table.iterrows():
            rows.append({"model": label, "target": target, "horizon": horizon,
                         **{m: row[f"{m}_{basis}"] for m in TABLE_MEASURES}, "n_days": row["n_days"]})
    return pd.DataFrame(rows, columns=["model", "target", "horizon", *TABLE_MEASURES, "n_days"])


def failures_table(run: GridRun) -> pd.DataFrame:
    rows = [{"model": m, "target": t, "horizon": h, "error": e} for (m, t, h), e in run.failed.items()]
    rows += [{"model": "(backtest)", "target": g.target, "horizon": g.horizon, "error": g.backtest_error}
             for g in run.cells.values() if g.backtest_error]
    return pd.DataFrame(rows, columns=["model", "target", "horizon", "error"])


# ---------------------------------------------------------------------------- persistence
def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label_key(label).lower()).strip("_")


def _j(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return _j(value.item())
    return value


def _series_json(s: pd.Series) -> dict[str, Any]:
    return {str(k): _j(v) for k, v in s.items()}


def _frame_json(df: pd.DataFrame) -> str:
    return df.to_json(orient="split", date_format="iso", double_precision=15)


def _frame_from_json(text: str) -> pd.DataFrame:
    df = pd.read_json(StringIO(text), orient="split", dtype=False)
    for col in df.columns:                       # JSON null -> None; restore float NaN
        if df[col].map(lambda v: v is None or isinstance(v, (int, float))).all() and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _range(r: range) -> list[int]:
    return [r.start, r.stop]


def _plan_json(plan: FoldPlan) -> dict[str, Any]:
    return {
        "spec": plan.spec.to_dict(), "n_rows": plan.n_rows,
        "dropped_last": None if plan.dropped_last is None else _range(plan.dropped_last),
        "folds": [{"number": f.number, "train": _range(f.train), "purge": _range(f.purge),
                   "test": _range(f.test),
                   "train_dates": [d.isoformat() for d in f.train_dates],
                   "purge_dates": [None if pd.isna(d) else d.isoformat() for d in f.purge_dates],
                   "test_dates": [d.isoformat() for d in f.test_dates]} for f in plan.folds],
    }


def _ts(v: Any) -> pd.Timestamp:
    return pd.NaT if v is None else pd.Timestamp(v)


def _plan_from_json(d: dict[str, Any]) -> FoldPlan:
    folds = tuple(Fold(number=f["number"], train=range(*f["train"]), purge=range(*f["purge"]),
                       test=range(*f["test"]),
                       train_dates=tuple(_ts(x) for x in f["train_dates"]),
                       purge_dates=tuple(_ts(x) for x in f["purge_dates"]),
                       test_dates=tuple(_ts(x) for x in f["test_dates"])) for f in d["folds"])
    dropped = None if d["dropped_last"] is None else range(*d["dropped_last"])
    return FoldPlan(spec=FoldSpec(**d["spec"]), folds=folds, n_rows=d["n_rows"], dropped_last=dropped)


def _read_records(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df


def _float_series(d: dict[str, Any], name: str) -> pd.Series:
    return pd.Series({k: (math.nan if v is None else v) for k, v in d.items()}, name=name, dtype="float64")


def save_grid(run: GridRun, directory: Path | None = None) -> Path:
    """Write ``grid.json`` plus ``records/`` and ``backtest/`` CSVs; return the directory."""
    folder = Path(directory) if directory is not None else run.directory
    (folder / "records").mkdir(parents=True, exist_ok=True)
    (folder / "backtest").mkdir(parents=True, exist_ok=True)
    groups = []
    for (target, horizon), g in run.cells.items():
        suffix = f"{target}_h{horizon}"
        results = {}
        for label, r in g.comparison.results.items():
            stem = f"{_slug(label)}_{suffix}"
            r.records.to_csv(folder / "records" / f"{stem}.csv")
            r.fold_metrics.to_csv(folder / "records" / f"{stem}_folds.csv")
            d = r.description.to_dict()
            results[label] = {"file": stem, "description": d,
                              "aggregate": _series_json(r.aggregate),
                              "mean_of_folds": _series_json(r.mean_of_folds)}
        bt = None
        if g.backtest is not None:
            bt = {"table": _frame_json(g.backtest.table), "results": {}}
            for label, b in g.backtest.results.items():
                stem = f"{_slug(label)}_{suffix}"
                b.ledger.to_csv(folder / "backtest" / f"{stem}.csv")
                bt["results"][label] = {"file": stem, "description": b.description.to_dict(),
                                        "summary": _frame_json(b.summary)}
        groups.append({"target": target, "horizon": horizon, "plan": _plan_json(g.comparison.plan),
                       "plan_summary": g.plan_summary, "table": _frame_json(g.comparison.table),
                       "results": results, "backtest": bt, "backtest_error": g.backtest_error})
    meta = {
        "settings_fingerprint": run.settings_fingerprint, "asset": run.asset,
        "start": run.start.isoformat(), "end": run.end.isoformat(), "price_source": run.price_source,
        "created_at": run.created_at, "code_version": run.code_version,
        "failed": [{"model": m, "target": t, "horizon": h, "error": e}
                   for (m, t, h), e in run.failed.items()],
        "groups": groups,
    }
    (folder / GRID_FILE).write_text(json.dumps(meta, indent=1, default=_j) + "\n", encoding="utf-8")
    return folder


def _description(d: dict[str, Any]) -> RunDescription:
    return RunDescription(**{**d, "start": pd.Timestamp(d["start"]), "end": pd.Timestamp(d["end"])})


def _bt_description(d: dict[str, Any]) -> BacktestDescription:
    return BacktestDescription(**{**d, "start": pd.Timestamp(d["start"]), "end": pd.Timestamp(d["end"]),
                                  "notes": tuple(d.get("notes") or ())})


def load_grid(directory: Path | None = None) -> GridRun:
    """Restore a saved grid; ``WalkForwardResult``s are rebuilt so ``backtest()`` works again.

    ``directory=None`` reads the ``report`` profile's ``outputs.dev``.
    """
    if directory is None:
        from src.analysis.settings import load_analysis_settings
        directory = load_analysis_settings().outputs.dev
    folder = Path(directory)
    path = folder / GRID_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no saved development grid at {path}; run the comparison first")
    meta = json.loads(path.read_text(encoding="utf-8"))
    cells: dict[tuple[str, int], GridGroup] = {}
    for g in meta["groups"]:
        plan = _plan_from_json(g["plan"])
        results = {}
        for label, r in g["results"].items():
            records = _read_records(folder / "records" / f"{r['file']}.csv")
            folds = pd.read_csv(folder / "records" / f"{r['file']}_folds.csv", index_col="fold",
                                parse_dates=["test_start", "test_end"])
            results[label] = WalkForwardResult(
                description=_description(r["description"]), plan=plan, records=records,
                fold_metrics=folds, aggregate=_float_series(r["aggregate"], "aggregate"),
                mean_of_folds=_float_series(r["mean_of_folds"], "mean_of_folds"))
        table = _frame_from_json(g["table"])
        table.index.name = "label"
        comparison = ComparisonResult(table=table, results=results, plan=plan,
                                      baseline_label=BASELINE_LABEL)
        bt = None
        if g["backtest"] is not None:
            bres = {}
            for label, b in g["backtest"]["results"].items():
                ledger = pd.read_csv(folder / "backtest" / f"{b['file']}.csv", index_col="date",
                                     parse_dates=["date"])
                summary = _frame_from_json(b["summary"])
                summary.index.name = "measure"
                bres[label] = BacktestResult(description=_bt_description(b["description"]),
                                             ledger=ledger, summary=summary)
            bt_table = _frame_from_json(g["backtest"]["table"])
            bt_table.index.name = "label"
            bt = BacktestComparison(table=bt_table, results=bres, baseline_label=BASELINE_LABEL)
        cells[(g["target"], int(g["horizon"]))] = GridGroup(
            g["target"], int(g["horizon"]), comparison, bt, g["backtest_error"], g["plan_summary"])
    return GridRun(
        settings_fingerprint=meta["settings_fingerprint"], asset=meta["asset"],
        start=pd.Timestamp(meta["start"]), end=pd.Timestamp(meta["end"]),
        price_source=meta["price_source"], cells=cells,
        failed={(f["model"], f["target"], int(f["horizon"])): f["error"] for f in meta["failed"]},
        created_at=meta["created_at"], code_version=meta["code_version"], directory=folder,
    )


__all__ += ["BUY_AND_HOLD"]
