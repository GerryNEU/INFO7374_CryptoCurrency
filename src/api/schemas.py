"""Wire types of the HTTP API (spec 013, contracts/http_api.md "Shared wire types").

Pydantic only checks the shape of a request (types, required fields). Input rules (dates, models,
horizons, knob bounds) stay in the service layer's ``validate_request`` / ``validate_comparison`` /
``validate_knobs`` so both front ends report the same issues.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from fastapi import Query
from pydantic import BaseModel, ConfigDict, Field

from src.app.backtesting import BacktestKnobs, ComparisonRequest, default_knobs
from src.app.service import RunRequest

JobKind = Literal["run", "comparison"]                                    # data-model.md Job.kind
JobStatus = Literal["queued", "running", "stopping", "finished", "stopped", "failed"]   # Job.status
JobStage = Literal["queued", "data", "fit", "forecast", "backtest"]       # data-model.md Job.stage
TERMINAL: tuple[str, ...] = ("finished", "stopped", "failed")
ACTIVE: tuple[str, ...] = ("queued", "running")


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunRequestIn(_In):
    ticker: str
    start: date
    end: date
    model: str
    target: str
    horizon: int
    scheme: str

    def to_request(self) -> RunRequest:
        return RunRequest(ticker=self.ticker, start=self.start, end=self.end, model=self.model,
                          target=self.target, horizon=self.horizon, scheme=self.scheme)


class ComparisonIn(_In):
    ticker: str
    start: date
    end: date
    target: str
    horizon: int
    scheme: str
    models: list[str] = Field(default_factory=list)

    def to_request(self) -> ComparisonRequest:
        return ComparisonRequest(ticker=self.ticker, start=self.start, end=self.end, target=self.target,
                                 horizon=self.horizon, scheme=self.scheme, models=tuple(self.models))


def knobs_query(signal_mode: str | None = Query(None), dead_band: float | None = Query(None),
                fill: str | None = Query(None), cost_per_side: float | None = Query(None),
                min_confidence: float | None = Query(None)) -> BacktestKnobs:
    """Backtest knobs from the query string (fractions, not %); missing → ``default_knobs()``."""
    d = default_knobs()
    return BacktestKnobs(
        signal_mode=d.signal_mode if signal_mode is None else signal_mode,
        dead_band=d.dead_band if dead_band is None else float(dead_band),
        fill=d.fill if fill is None else fill,
        cost_per_side=d.cost_per_side if cost_per_side is None else float(cost_per_side),
        min_confidence=d.min_confidence if min_confidence is None else float(min_confidence))


def request_dict(req: RunRequest | ComparisonRequest) -> dict[str, Any]:
    """A request as JSON (ISO dates); the same shape the client sends."""
    out: dict[str, Any] = {"ticker": req.ticker, "start": req.start.isoformat(), "end": req.end.isoformat(),
                           "target": req.target, "horizon": req.horizon, "scheme": req.scheme}
    if isinstance(req, RunRequest):
        out["model"] = req.model
    else:
        out["models"] = list(req.models)
    return out


def knobs_dict(k: BacktestKnobs) -> dict[str, Any]:
    return {"signal_mode": k.signal_mode, "dead_band": k.dead_band, "fill": k.fill,
            "cost_per_side": k.cost_per_side, "min_confidence": k.min_confidence}


class IssueOut(BaseModel):
    field: str
    message: str


class ErrorOut(BaseModel):
    step: str
    message: str
    hint: str | None = None
    issues: list[IssueOut] = Field(default_factory=list)


class ErrorEnvelope(BaseModel):
    error: ErrorOut
    active_job: "JobOut | None" = None


class ProgressOut(BaseModel):
    """data-model.md Job.progress: folds done out of total (total unknown until the plan exists)."""
    done: int = 0
    total: int | None = None
    label: str | None = None
    fold: int | None = None


class JobOut(BaseModel):
    """data-model.md Job (Job.job_id, Job.kind, Job.status, Job.stage, Job.progress, Job.request,
    Job.result_id, Job.error, Job.created_at, Job.started_at, Job.finished_at)."""
    job_id: str
    kind: JobKind
    status: JobStatus
    stage: JobStage
    progress: ProgressOut
    request: dict[str, Any]
    result_id: str
    error: ErrorOut | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class Accepted(BaseModel):
    """``POST /api/runs`` and ``POST /api/comparisons``: the id, and the job unless the result exists."""
    result_id: str
    job: JobOut | None = None


class CurrentJob(BaseModel):
    job: JobOut | None = None


ErrorEnvelope.model_rebuild()
