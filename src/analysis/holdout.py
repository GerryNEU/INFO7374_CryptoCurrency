"""Frozen-model run on the locked holdout (spec 009 US3, FR-015–FR-019; research R6).

Checks, in order, before any market data is read:
1. ``holdout.mode == "final_eval"`` (else ``HoldoutModeError``);
2. an active frozen manifest exists (else ``ManifestError``);
3. the current settings match it (else ``ManifestMismatchError`` listing the differences);
4. a completed run for this manifest already exists and ``force`` is false → reload it.

Runs are recorded in the tracked ``runs.jsonl`` (a ``started`` line, then a ``completed`` line).
``forced`` comes only from that file, never from ``HoldoutReuseWarning``. This module never edits
``configs/data.yaml``.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.comparison import (_bt_description, _description, _frame_from_json, _frame_json,
                                     _j, _plan_from_json, _plan_json, _read_records, _series_json,
                                     _float_series, load_grid)
from src.analysis.errors import ManifestError, ManifestMismatchError
from src.analysis.labels import RunLabel, costs_text
from src.analysis.manifest import (RUNS_FILE, FrozenManifest, active_manifest, count_completed_runs,
                                   diff_manifest)
from src.analysis.settings import BASELINE_KEY, AnalysisSettings, load_analysis_settings
from src.config import load_config
from src.data.fetch import Fetcher
from src.data.loader import load_series
from src.strategy.engine import backtest
from src.strategy.errors import BacktestError
from src.strategy.results import BacktestResult
from src.strategy.settings import load_backtest_settings
from src.validation.compare import BASELINE_LABEL
from src.validation.errors import HoldoutModeError, HoldoutReuseWarning
from src.validation.final_eval import final_evaluation
from src.validation.results import WalkForwardResult

__all__ = ["HoldoutRunRecord", "HoldoutOutcome", "run_holdout", "holdout_runs", "load_holdout",
           "holdout_metrics_table", "holdout_backtest_table", "holdout_label"]

SUMMARY_FILE = "summary.json"
_METRICS = ("n_scored", "rmse", "mae", "mape", "dir_acc")


@dataclass(frozen=True)
class HoldoutRunRecord:
    """One line of ``runs.jsonl`` (data-model.md HoldoutRunRecord)."""

    run_id: str
    fingerprint: str
    status: str                     # started | completed
    forced: bool
    ts: str
    models: list[str]
    holdout_start: str | None = None
    holdout_end: str | None = None
    end_exclusive: str | None = None
    n_scored: dict[str, int] | None = None
    failed: dict[str, str] | None = None
    results_dir: str | None = None


@dataclass(eq=False)
class HoldoutOutcome:
    """Result of ``run_holdout`` / ``load_holdout`` (data-model.md HoldoutOutcome)."""

    manifest: FrozenManifest
    run_id: str
    reloaded: bool
    forced: bool
    n_completed_runs: int
    total_completed_runs: int
    results: dict[str, WalkForwardResult]
    backtests: dict[str, BacktestResult]
    failed: dict[str, str]
    comparison: pd.DataFrame
    comparison_note: str | None
    end_exclusive: str | None = None
    frozen_after_holdout: bool = field(default=False)


# ---------------------------------------------------------------------------- run records
def _runs_path(directory: Path) -> Path:
    return Path(directory) / RUNS_FILE


def _read_lines(directory: Path) -> list[dict[str, Any]]:
    path = _runs_path(directory)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(directory: Path, record: HoldoutRunRecord) -> None:
    path = _runs_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def holdout_runs(directory: Path | None = None) -> list[HoldoutRunRecord]:
    """One record per run, oldest first: its ``completed`` line, or its ``started`` line if the run
    never completed (an incomplete, e.g. crashed, run)."""
    directory = Path(directory) if directory is not None else load_analysis_settings().outputs.holdout
    by_id: dict[str, dict[str, Any]] = {}
    for line in _read_lines(directory):
        if line["run_id"] not in by_id or line["status"] == "completed":
            by_id[line["run_id"]] = line
    return [HoldoutRunRecord(**rec) for rec in by_id.values()]


def _next_run_id(directory: Path, fp: str) -> str:
    n = sum(1 for r in holdout_runs(directory) if r.fingerprint == fp)
    return f"{fp[:12]}/run-{n + 1:03d}"


def _key(m: dict[str, Any]) -> str:
    return f"{m['key']}/{m['target']}/{m['horizon']}"


def _slug(key: str) -> str:
    return key.replace("/", "_")


# ---------------------------------------------------------------------------- comparison
def _comparison(manifest: FrozenManifest, results: dict[str, WalkForwardResult],
                settings: AnalysisSettings) -> tuple[pd.DataFrame, str | None]:
    """Holdout metrics beside the same cell's walk-forward metrics (FR-019)."""
    rows = {k: {f"{m}_holdout": r.aggregate.get(m, math.nan) for m in _METRICS}
            for k, r in results.items()}
    table = pd.DataFrame.from_dict(rows, orient="index",
                                   columns=[f"{m}_holdout" for m in _METRICS]).astype("float64")
    for m in _METRICS:
        table[f"{m}_wf"] = math.nan
    note = None
    try:
        grid = load_grid(settings.outputs.dev)
    except FileNotFoundError:
        grid, note = None, "no saved development grid; walk-forward columns are empty"
    if grid is not None and grid.settings_fingerprint != manifest.fingerprint:
        note = (f"the saved development grid was produced with different settings (grid "
                f"{grid.settings_fingerprint[:12]}, manifest {manifest.short}); walk-forward "
                f"columns are empty")
        grid = None
    if grid is not None:
        for k in table.index:
            key, target, horizon = k.split("/")
            group = grid.cells.get((target, int(horizon)))
            label = BASELINE_LABEL if key == BASELINE_KEY else key
            if group is None or label not in group.comparison.table.index:
                continue
            row = group.comparison.table.loc[label]
            for m in _METRICS:
                table.loc[k, f"{m}_wf"] = float(row.get(m, math.nan))
    order = [c for m in _METRICS for c in (f"{m}_wf", f"{m}_holdout")]
    table = table[order]
    table.index.name = "model"
    return table, note


# --------------------------------------------------------------------------- persistence
def _save_results(folder: Path, results: dict[str, WalkForwardResult],
                  backtests: dict[str, BacktestResult], failed: dict[str, str],
                  meta: dict[str, Any]) -> None:
    (folder / "records").mkdir(parents=True, exist_ok=True)
    (folder / "backtest").mkdir(parents=True, exist_ok=True)
    models = {}
    for k, r in results.items():
        stem = _slug(k)
        r.records.to_csv(folder / "records" / f"{stem}.csv")
        r.fold_metrics.to_csv(folder / "records" / f"{stem}_folds.csv")
        entry: dict[str, Any] = {"file": stem, "description": r.description.to_dict(),
                                 "aggregate": _series_json(r.aggregate),
                                 "mean_of_folds": _series_json(r.mean_of_folds),
                                 "plan": _plan_json(r.plan), "backtest": None}
        if k in backtests:
            b = backtests[k]
            b.ledger.to_csv(folder / "backtest" / f"{stem}.csv")
            entry["backtest"] = {"description": b.description.to_dict(), "summary": _frame_json(b.summary)}
        models[k] = entry
    (folder / SUMMARY_FILE).write_text(
        json.dumps({**meta, "models": models, "failed": failed}, indent=1, default=_j) + "\n",
        encoding="utf-8")


def _load_results(folder: Path) -> tuple[dict, dict, dict, dict]:
    summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
    results, backtests = {}, {}
    for k, e in summary["models"].items():
        folds = pd.read_csv(folder / "records" / f"{e['file']}_folds.csv", index_col="fold",
                            parse_dates=["test_start", "test_end"])
        results[k] = WalkForwardResult(
            description=_description(e["description"]), plan=_plan_from_json(e["plan"]),
            records=_read_records(folder / "records" / f"{e['file']}.csv"), fold_metrics=folds,
            aggregate=_float_series(e["aggregate"], "aggregate"),
            mean_of_folds=_float_series(e["mean_of_folds"], "mean_of_folds"))
        if e["backtest"] is not None:
            ledger = pd.read_csv(folder / "backtest" / f"{e['file']}.csv", index_col="date",
                                 parse_dates=["date"])
            s = _frame_from_json(e["backtest"]["summary"])
            s.index.name = "measure"
            backtests[k] = BacktestResult(description=_bt_description(e["backtest"]["description"]),
                                          ledger=ledger, summary=s)
    return results, backtests, summary["failed"], summary


def _manifest_by_fingerprint(settings: AnalysisSettings, fp: str) -> FrozenManifest:
    path = settings.outputs.manifests / f"manifest-{fp[:12]}.json"
    if not path.is_file():
        raise ManifestError(f"the manifest {fp[:12]} of this holdout run is missing ({path})")
    return FrozenManifest.from_file(path)


def load_holdout(run_id: str, directory: Path | None = None, *,
                 settings: AnalysisSettings | None = None) -> HoldoutOutcome:
    """Reload a completed run's saved results. Reads no market data and fits no model."""
    settings = settings or load_analysis_settings()
    directory = Path(directory) if directory is not None else settings.outputs.holdout
    rec = next((r for r in holdout_runs(directory) if r.run_id == run_id), None)
    if rec is None or rec.status != "completed":
        raise ManifestError(f"holdout run {run_id} has no completed record in {_runs_path(directory)}")
    manifest = _manifest_by_fingerprint(settings, rec.fingerprint)
    results, backtests, failed, summary = _load_results(directory / rec.results_dir)
    table, note = _comparison(manifest, results, settings)
    return HoldoutOutcome(
        manifest=manifest, run_id=run_id, reloaded=True, forced=rec.forced,
        n_completed_runs=count_completed_runs(directory, rec.fingerprint),
        total_completed_runs=count_completed_runs(directory),
        results=results, backtests=backtests, failed=failed, comparison=table, comparison_note=note,
        end_exclusive=rec.end_exclusive, frozen_after_holdout=manifest.prior_holdout_runs > 0)


# ------------------------------------------------------------------------------------ run
def run_holdout(settings: AnalysisSettings, *, force: bool = False, fetcher: Fetcher | None = None,
                today: date | None = None) -> HoldoutOutcome:
    """Evaluate every frozen model once on the holdout (or reload the completed run)."""
    mode = load_config().data.holdout.mode
    if mode != "final_eval":
        raise HoldoutModeError(
            f"the holdout run needs holdout.mode: final_eval in configs/data.yaml (it is {mode!r}); "
            f"switch only after freezing the models in development mode")
    manifest = active_manifest(settings.outputs.manifests)
    diffs = diff_manifest(manifest, settings)
    if diffs:
        raise ManifestMismatchError(diffs)

    hdir = settings.outputs.holdout
    done = [r for r in holdout_runs(hdir) if r.fingerprint == manifest.fingerprint and r.status == "completed"]
    if done and not force:
        return load_holdout(done[-1].run_id, hdir, settings=settings)

    from src.models.registry import build   # lazy: pulls in torch

    forced = bool(done)
    today = today or datetime.now(timezone.utc).date()
    end = today - timedelta(days=1)                       # yfinance end is exclusive
    s = manifest.settings
    keys = [_key(m) for m in s["models"]]
    run_id = _next_run_id(hdir, manifest.fingerprint)
    now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    _append(hdir, HoldoutRunRecord(run_id=run_id, fingerprint=manifest.fingerprint, status="started",
                                   forced=forced, ts=now(), models=keys))

    prices, _ = load_series(s["asset"], s["start"], end, price_source=s["price_source"], fetcher=fetcher)
    results: dict[str, WalkForwardResult] = {}
    backtests: dict[str, BacktestResult] = {}
    failed: dict[str, str] = {}
    for m in s["models"]:
        k = _key(m)
        try:
            model = build(m["key"], m["target"], int(m["horizon"]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", HoldoutReuseWarning)   # forced comes from runs.jsonl
                results[k] = final_evaluation(model, s["asset"], s["start"], end,
                                              price_source=s["price_source"], fetcher=fetcher)
        except Exception as exc:  # noqa: BLE001 - one model failing does not stop the others
            failed[k] = f"{type(exc).__name__}: {exc}"
            continue
        try:
            backtests[k] = backtest(results[k], prices)
        except BacktestError as exc:
            failed[f"{k} (backtest)"] = str(exc)

    folder_rel = run_id
    _save_results(hdir / folder_rel, results, backtests, failed,
                  {"run_id": run_id, "fingerprint": manifest.fingerprint, "end_exclusive": today.isoformat()})
    starts = [r.records.index.min() for r in results.values()]
    ends = [r.records.index.max() for r in results.values()]
    _append(hdir, HoldoutRunRecord(
        run_id=run_id, fingerprint=manifest.fingerprint, status="completed", forced=forced, ts=now(),
        models=keys,
        holdout_start=min(starts).date().isoformat() if starts else None,
        holdout_end=max(ends).date().isoformat() if ends else None,
        end_exclusive=today.isoformat(),
        n_scored={k: int(r.aggregate.get("n_scored", 0)) for k, r in results.items()},
        failed=failed, results_dir=folder_rel))

    table, note = _comparison(manifest, results, settings)
    return HoldoutOutcome(
        manifest=manifest, run_id=run_id, reloaded=False, forced=forced,
        n_completed_runs=count_completed_runs(hdir, manifest.fingerprint),
        total_completed_runs=count_completed_runs(hdir),
        results=results, backtests=backtests, failed=failed, comparison=table, comparison_note=note,
        end_exclusive=today.isoformat(), frozen_after_holdout=manifest.prior_holdout_runs > 0)


# --------------------------------------------------------------------------------- tables
def holdout_label(outcome: HoldoutOutcome, *, trading: bool) -> RunLabel:
    s = outcome.manifest.settings
    starts = [r.records.index.min() for r in outcome.results.values()]
    ends = [r.records.index.max() for r in outcome.results.values()]
    start = min(starts) if starts else s["start"]
    end = max(ends) if ends else s["end"]
    return RunLabel(s["asset"], start, end, "final holdout", scheme="one fit on development data",
                    costs=costs_text(load_backtest_settings()) if trading else None)


def holdout_metrics_table(outcome: HoldoutOutcome) -> pd.DataFrame:
    rows = []
    for k, r in outcome.results.items():
        key, target, horizon = k.split("/")
        rows.append({"model": key, "target": target, "horizon": int(horizon),
                     **{m: float(r.aggregate.get(m, math.nan)) for m in _METRICS}})
    return pd.DataFrame(rows, columns=["model", "target", "horizon", *_METRICS])


def holdout_backtest_table(outcome: HoldoutOutcome) -> pd.DataFrame:
    """Strategy net and gross per model, and buy-and-hold net over the same days."""
    rows = []
    for k, b in outcome.backtests.items():
        key, target, horizon = k.split("/")
        sm = b.summary
        rows.append({"model": key, "target": target, "horizon": int(horizon),
                     "total_return_net": sm.loc["total_return", "strategy_net"],
                     "total_return_gross": sm.loc["total_return", "strategy_gross"],
                     "sharpe_net": sm.loc["sharpe", "strategy_net"],
                     "sharpe_gross": sm.loc["sharpe", "strategy_gross"],
                     "max_drawdown_net": sm.loc["max_drawdown", "strategy_net"],
                     "total_cost": sm.loc["total_cost", "strategy_net"],
                     "buy_hold_total_return_net": sm.loc["total_return", "buy_hold_net"],
                     "buy_hold_sharpe_net": sm.loc["sharpe", "buy_hold_net"],
                     "n_days": sm.loc["n_days", "strategy_net"]})
    return pd.DataFrame(rows)
