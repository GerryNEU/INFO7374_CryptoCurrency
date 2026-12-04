"""Spec 013 routes: /api/meta, /api/validate, /api/backtest/validate (contracts/http_api.md)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.main import API_VERSION, core
from src.api.schemas import RunRequestIn, knobs_dict, knobs_query
from src.app import copy, views
from src.app.backtesting import BacktestKnobs, default_knobs, validate_knobs
from src.app.settings import default_dates
from src.config import load_config
from src.data.assets import list_assets
from src.models import registry
from src.strategy.settings import FILLS, SIGNAL_MODES

router = APIRouter(tags=["meta"])


@router.get("/meta")
def meta(state=Depends(core)) -> dict[str, Any]:
    """Everything the input forms need, from config and the registry only (no data access)."""
    settings = state.settings
    cfg = load_config()
    start, end = default_dates(settings)
    ui = settings.backtest_ui
    holdout = cfg.data.holdout
    models = registry.selectable()
    return {
        "version": API_VERSION,
        "assets": [{"ticker": a.ticker, "name": a.name, "asset_class": a.asset_class, "calendar": a.calendar}
                   for a in list_assets()],
        "models": [{"key": s.key, "label": s.label, "kind": s.kind, "note": copy.MODEL_NOTES.get(s.key),
                    "slow": s.key in settings.slow_models} for s in models],
        "targets": [{"key": k, "label": v} for k, v in copy.TARGET_LABELS.items()],
        "horizons": list(settings.allowed_horizons),
        "schemes": [{"key": k, "label": v} for k, v in copy.SCHEME_LABELS.items()],
        "defaults": {"ticker": settings.default_asset, "start": start.isoformat(), "end": end.isoformat(),
                     "model": models[0].key, "target": "log_return", "horizon": cfg.experiment.horizon,
                     "scheme": settings.default_scheme,
                     "compare_models": [s.key for s in registry.selectable(kind="forecaster")]},
        "backtest": {
            "defaults": knobs_dict(default_knobs()),
            "bounds": {"max_cost_per_side": ui.max_cost_per_side, "cost_step": ui.cost_step,
                       "max_dead_band": ui.max_dead_band, "dead_band_step": ui.dead_band_step,
                       "max_min_confidence": ui.max_min_confidence,
                       "min_confidence_step": ui.min_confidence_step},
            "signal_modes": [{"key": k, "label": copy.SIGNAL_LABELS.get(k, k)} for k in SIGNAL_MODES],
            "fills": [{"key": k, "label": copy.FILL_LABELS.get(k, k)} for k in FILLS],
            "fixed_caption": views.fixed_backtest_caption(),
        },
        "texts": {"how_to_read": copy.HOW_TO_READ, "stale": copy.STALE,
                  "landing_steps": [{"title": t, "body": b} for t, b in copy.LANDING_STEPS],
                  "holdout_locked": views.HOLDOUT_LOCKED},
        "holdout": {"mode": holdout.mode, "cutoff": holdout.cutoff.isoformat(), "locked": holdout.mode != "dev"},
    }


@router.post("/validate")
def validate(body: RunRequestIn, state=Depends(core)) -> dict[str, Any]:
    """FR-002/FR-003: per-field issues, fold estimate and slow-model warning, without downloading."""
    return views.validation_view(body.to_request(), state.settings)


@router.get("/backtest/validate")
def validate_backtest(knobs: BacktestKnobs = Depends(knobs_query), state=Depends(core)) -> dict[str, Any]:
    issues = validate_knobs(knobs, settings=state.settings)
    return {"issues": [{"field": i.field, "message": i.message} for i in issues]}


@router.get("/models")
def models() -> list[dict[str, Any]]:
    """Selectable models and the settings they run with, from the registry (spec 014 FR-001)."""
    return views.models_view()


@router.get("/findings")
def findings() -> dict[str, Any]:
    """Frozen holdout conclusions and development results, read from reports/ only (spec 014 FR-002).

    No market data is loaded, so this route is not behind the development-mode lock: it shows results
    the recorded holdout run already wrote.
    """
    from src.app.findings import findings_view
    return findings_view()
