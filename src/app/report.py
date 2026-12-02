"""Report block and exports for the forecast UI (spec 006, FR-020/021/022, research R11-R12).

The report holds everything needed to reproduce a run (SC-005): the request, the data actually used,
the fold settings, the seed and the model's resolved configuration.
"""

from __future__ import annotations

import io
import json
import math
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.data.assets import resolve_asset
from src.data.cleaning import QualityReport
from src.models import registry

if TYPE_CHECKING:  # pragma: no cover
    from src.app.service import ForwardForecast, RunRequest, RunResult, ScoredForecast

ROOT = Path(__file__).resolve().parents[2]
CSV_COLUMNS = ["date", "kind", "fold", "y_true", "y_pred", "sigma", "lower", "upper", "baseline_pred"]
CLASSIFIER_CSV_COLUMNS = ["date", "fold", "move", "band", "y_true", "p_down", "p_flat", "p_up", "y_class",
                          "base_majority", "base_persistence"]
_COUNT_COLUMNS = ["n_train_down", "n_train_flat", "n_train_up", "n_test_down", "n_test_flat", "n_test_up"]


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _plain(value: Any) -> Any:
    """JSON-safe copy: dates as ISO strings, numpy scalars as Python numbers, NaN as null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (pd.Timestamp, date, datetime)):
        return _iso(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def code_version() -> str:
    """Short git commit of the working tree, or ``"unknown"`` (research R11)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=5, check=True)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - git missing, not a repo, timeout
        return "unknown"


def build_report(req: "RunRequest", quality: QualityReport, scored: Any,
                 forward: "ForwardForecast | None", *, settings: Any = None) -> dict[str, Any]:
    """Every RunReport key in data-model.md, in that order (FR-020).

    A direction-classifier run (spec 010) has no ``forward`` block; it adds ``band_k``, the per-fold
    ``bands`` and a ``classification`` block (scores of the model and both baselines, the pooled
    confusion matrix, the per-fold class counts and the collapse flag) before ``code_version``.
    """
    asset = resolve_asset(req.ticker)
    spec = registry.get(req.model)
    desc = scored.description
    if forward is None:
        return _classifier_report(req, quality, scored, asset, spec)
    return {
        **_common(req, quality, desc, asset, spec),
        "forward": {
            "fit_start": _iso(forward.fit_start),
            "fit_end": _iso(forward.fit_end),
            "origin_date": _iso(forward.origin_date),
            "target_date": _iso(forward.target_date),
            "calendar_note": forward.calendar_note,
        },
        "code_version": code_version(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _common(req: "RunRequest", quality: QualityReport, desc: Any, asset: Any, spec: Any) -> dict[str, Any]:
    return {
        "asset": asset.ticker,
        "asset_name": asset.name,
        "asset_class": asset.asset_class,
        "calendar": asset.calendar,
        "model": spec.key,
        "model_label": spec.label,
        "model_config": _plain(registry.model_config(spec.key)),
        "target": req.target,
        "horizon": req.horizon,
        "requested_start": _iso(req.start),
        "requested_end": _iso(req.end),
        "actual_start": _iso(quality.actual_start),
        "actual_end": _iso(quality.actual_end),
        "n_rows": int(quality.n_rows),
        "truncated_by_holdout": bool(quality.truncated_by_holdout),
        "scheme": req.scheme,
        "fold_spec": _plain(desc.fold_spec),
        "n_folds": int(desc.n_folds),
        "dropped_last": desc.dropped_last,
        "seed": int(desc.seed),
        "evaluation_mode": "development",
        "price_source": "corrected",
    }


def _classifier_report(req: "RunRequest", quality: QualityReport, scored: Any, asset: Any,
                       spec: Any) -> dict[str, Any]:
    res = scored.result
    counts = res.fold_metrics[_COUNT_COLUMNS].reset_index()
    return {
        **_common(req, quality, scored.description, asset, spec),
        "band_k": float(res.band_k),
        "bands": [{"fold": int(f), "band": float(b)} for f, b in res.bands.items()],
        "classification": {
            "scores": {row: _plain(values.to_dict()) for row, values in scored.metrics.iterrows()},
            "confusion": [[int(v) for v in row] for row in res.confusion.to_numpy()],
            "class_counts": _plain(counts.to_dict(orient="records")),
            "collapsed": bool(res.aggregate["collapsed"]),
        },
        "code_version": code_version(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def data_quality(quality: QualityReport) -> dict[str, Any]:
    """Data-quality notes for the loaded series (FR-022)."""
    return _plain({
        "ticker": quality.ticker,
        "actual_start": quality.actual_start,
        "actual_end": quality.actual_end,
        "n_rows": quality.n_rows,
        "truncated_by_holdout": quality.truncated_by_holdout,
        "corrected": quality.corrected,
        "dropped": quality.dropped,
        "jumps": quality.jumps,
        "unavailable": quality.unavailable,
    })


def classification_frame(result: "RunResult") -> pd.DataFrame:
    """A classifier run's records in CSV column order (spec 010, contracts/app_ui.md)."""
    rec = result.scored.result.records
    out = rec.reset_index()
    out["fold"] = out["fold"].astype("Int64")
    return out[CLASSIFIER_CSV_COLUMNS]


def forecast_frame(result: "RunResult") -> pd.DataFrame:
    """Scored rows plus the single forward row, in CSV column order (FR-021)."""
    rec = result.scored.records
    scored = pd.DataFrame({
        "date": rec.index,
        "kind": "scored",
        "fold": rec["fold"].astype("Int64").to_numpy(),
        "y_true": rec["y_true"].to_numpy(),
        "y_pred": rec["y_pred"].to_numpy(),
        **{c: (rec[c].to_numpy() if c in rec.columns else np.nan) for c in ("sigma", "lower", "upper")},
        "baseline_pred": rec["baseline_pred"].to_numpy(),
    })
    fw = result.forward
    forward = pd.DataFrame([{
        "date": fw.target_date, "kind": "forward", "fold": pd.NA, "y_true": np.nan, "y_pred": fw.y_pred,
        "sigma": np.nan if fw.sigma is None else fw.sigma,
        "lower": np.nan if fw.lower is None else fw.lower,
        "upper": np.nan if fw.upper is None else fw.upper,
        "baseline_pred": np.nan,
    }])
    out = pd.concat([scored, forward], ignore_index=True)
    out["fold"] = out["fold"].astype("Int64")
    return out[CSV_COLUMNS]


def forecasts_csv(result: "RunResult") -> bytes:
    buf = io.StringIO()
    frame = classification_frame(result) if result.forward is None else forecast_frame(result)
    frame.to_csv(buf, index=False, date_format="%Y-%m-%d")
    return buf.getvalue().encode("utf-8")


def report_json(result: "RunResult") -> bytes:
    metrics = [{"row": row, **_plain(values.to_dict())} for row, values in result.scored.metrics.iterrows()]
    doc = {"report": _plain(result.report), "metrics": metrics,
           "data_quality": data_quality(result.quality), "notes": list(result.notes)}
    return json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
