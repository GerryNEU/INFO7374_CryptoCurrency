"""One-time final evaluation on the locked holdout (spec US4, FR-019–FR-022; research.md R10).

It runs only when ``holdout.mode`` is ``final_eval`` in ``configs/data.yaml``, and the mode is
checked before any data is loaded or any model is built. The frozen model is fitted once on the
development rows that end a purge gap before the cutoff, the purge rows are passed as observed
history, and every holdout row is scored. Every run is appended to a JSON-lines run log.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config
from src.data.assets import resolve_asset
from src.data.fetch import Fetcher
from src.data.loader import PriceSource, build_panel, load_series
from src.models.base import BaseForecaster
from src.validation.errors import HoldoutModeError, HoldoutReuseWarning, WalkForwardError
from src.validation.folds import FoldPlan, make_fold, make_fold_spec
from src.validation.results import WalkForwardResult
from src.validation.runner import _assemble, _check_inputs, _run_fold

__all__ = ["final_evaluation", "final_classification"]


def _as_date(value: date | str, name: str) -> date:
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a date or ISO date string, got {value!r}") from exc


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "item"):          # numpy scalars
        return _jsonable(value.item())
    return value


def _read_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_log(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _holdout_frame(template: Any, ticker: str, start: date | str, end: date | str, *,
                   factors: list[str] | None, price_source: PriceSource, fetcher: Fetcher | None,
                   purge_gap: int | None, check_inputs) -> tuple[Any, pd.DataFrame, FoldPlan, str, date, date]:
    """Gate on ``holdout.mode``, load development + holdout rows and build the single fold."""
    cfg = load_config()
    holdout = cfg.data.holdout
    if holdout.mode != "final_eval":
        raise HoldoutModeError(
            f"final evaluation needs holdout.mode: final_eval in configs/data.yaml (it is "
            f"{holdout.mode!r}); switch only after the models and their settings are frozen"
        )
    s, e = _as_date(start, "start"), _as_date(end, "end")
    if e < holdout.cutoff:
        raise WalkForwardError(f"the holdout range is empty: end {e} is before the holdout cutoff "
                               f"{holdout.cutoff}")
    overrides = {} if purge_gap is None else {"purge_gap": purge_gap}
    spec = make_fold_spec(template.horizon, cfg=cfg.validation, **overrides)
    g = spec.purge_gap
    asset = resolve_asset(ticker, cfg).ticker

    if factors is not None:
        df, _ = build_panel(asset, s, e, factors=factors, price_source=price_source, fetcher=fetcher)
    else:
        df, _ = load_series(asset, s, e, price_source=price_source, fetcher=fetcher)
    check_inputs(template, df)
    df = df.loc[df.index <= pd.Timestamp(e)]
    cutoff = pd.Timestamp(holdout.cutoff)
    n_dev = int((df.index < cutoff).sum())
    n_hold = len(df) - n_dev
    if n_hold == 0:
        raise WalkForwardError(f"{asset}: the holdout range is empty: no rows between the cutoff "
                               f"{holdout.cutoff} and {e}")
    if n_dev < g + 1:
        raise WalkForwardError(f"{asset}: {n_dev} development rows before the cutoff; need at least "
                               f"purge_gap + 1 = {g + 1}")

    fold = make_fold(0, df.index, range(0, n_dev - g), range(n_dev - g, n_dev), range(n_dev, len(df)))
    plan = FoldPlan(spec=spec, folds=(fold,), n_rows=len(df))
    return cfg, df, plan, asset, s, e


def _log_run(cfg: Any, template: Any, *, asset: str, label: str, target: str, s: date, e: date,
             purge_gap: int, seed: int, aggregate: pd.Series) -> None:
    """Warn on holdout reuse for the same key, then append the run to the JSON-lines log."""
    holdout = cfg.data.holdout
    log_path = cfg.validation.final_eval_log
    key = (asset, label, target, template.horizon)
    if any((x.get("asset"), x.get("model"), x.get("target"), x.get("horizon")) == key
           for x in _read_log(log_path)):
        warnings.warn(f"the holdout has already been used for {key}; this run is recorded too",
                      HoldoutReuseWarning, stacklevel=3)
    _append_log(log_path, {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "asset": asset,
        "model": label,
        "target": target,
        "horizon": template.horizon,
        "settings": {"start": s.isoformat(), "end": e.isoformat(), "cutoff": holdout.cutoff.isoformat(),
                     "purge_gap": purge_gap, "seed": seed, "hyperparams": template.hyperparams},
        "metrics": {k: _jsonable(v) for k, v in aggregate.items()},
    })


def final_evaluation(
    template: BaseForecaster,
    ticker: str,
    start: date | str,
    end: date | str,
    *,
    factors: list[str] | None = None,
    price_source: PriceSource = "corrected",
    fetcher: Fetcher | None = None,
    purge_gap: int | None = None,
) -> WalkForwardResult:
    """Fit ``template`` once on development data and score it on the locked holdout."""
    cfg, df, plan, asset, s, e = _holdout_frame(template, ticker, start, end, factors=factors,
                                                price_source=price_source, fetcher=fetcher,
                                                purge_gap=purge_gap, check_inputs=_check_inputs)
    fold = plan.folds[0]
    label = template.name
    seed = cfg.experiment.seed
    records = _run_fold(template, df, fold, label=label, seed=seed)
    result = _assemble(template, df, plan, records, asset=asset, label=label, seed=seed,
                       evaluation="final_holdout")
    _log_run(cfg, template, asset=asset, label=label, target=template.target, s=s, e=e,
             purge_gap=plan.spec.purge_gap, seed=seed, aggregate=result.aggregate)
    return result


def final_classification(
    template: Any,
    ticker: str,
    start: date | str,
    end: date | str,
    *,
    factors: list[str] | None = None,
    price_source: PriceSource = "corrected",
    fetcher: Fetcher | None = None,
    purge_gap: int | None = None,
) -> Any:
    """Direction-classifier counterpart of ``final_evaluation`` (spec 010 FR-011).

    Same gating (checked before anything is loaded), same single fold and same run log, with
    ``target: "direction"``. Returns a ``ClassificationResult`` with ``evaluation="final_holdout"``.
    """
    from src.validation import classification as C   # avoids an import cycle

    cfg, df, plan, asset, s, e = _holdout_frame(template, ticker, start, end, factors=factors,
                                                price_source=price_source, fetcher=fetcher,
                                                purge_gap=purge_gap, check_inputs=C._check_inputs)
    fold = plan.folds[0]
    label = template.name
    seed = cfg.experiment.seed
    moves = C.h_step_moves(df, template.horizon)
    records, extras = C._run_classifier_fold(template, df, fold, moves, label=label, seed=seed)
    records = records[list(C.RECORD_COLUMNS)]
    result = C._assemble_classification(template, df, plan, records, {fold.number: extras}, asset=asset,
                                        label=label, seed=seed, evaluation="final_holdout")
    _log_run(cfg, template, asset=asset, label=label, target="direction", s=s, e=e,
             purge_gap=plan.spec.purge_gap, seed=seed, aggregate=result.aggregate)
    return result
