"""Spec 013 routes: /api/jobs (contracts/http_api.md Jobs; FR-005, FR-006, FR-008a)."""

from __future__ import annotations

import json
from typing import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.main import ApiError, core, jobs
from src.api.schemas import TERMINAL, CurrentJob, JobOut

router = APIRouter(tags=["jobs"])


def _job_or_404(manager, job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise ApiError(404, "input", f"No job with id {job_id}.")
    return job


@router.get("/jobs/current", response_model=CurrentJob)
def current(manager=Depends(jobs)):
    """The active job, else the most recent one: how a reloaded page reattaches (FR-008a)."""
    job = manager.current()
    return {"job": None if job is None else job.snapshot()}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, manager=Depends(jobs)):
    return _job_or_404(manager, job_id).snapshot()


@router.delete("/jobs/{job_id}", response_model=JobOut, status_code=202)
def stop_job(job_id: str, manager=Depends(jobs)):
    """Stop (FR-006): ``stopping`` at once, ``stopped`` at the next fold boundary; nothing is stored."""
    job = _job_or_404(manager, job_id)
    if job.terminal:
        return JSONResponse(job.snapshot(), status_code=200)
    return manager.cancel(job_id).snapshot()


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.get("/jobs/{job_id}/events", response_class=StreamingResponse,
            responses={200: {"content": {"text/event-stream": {}}}})
def events(job_id: str, manager=Depends(jobs), state=Depends(core)):
    """Server-sent events: a full Job snapshot on every change; closes after a terminal status (R3)."""
    job = _job_or_404(manager, job_id)
    heartbeat = state.settings.api.sse_heartbeat_s

    def stream() -> Iterator[str]:
        snap, version = job.snapshot(), job.version
        yield "retry: 1500\n\n"
        yield _event("status", snap)
        while snap["status"] not in TERMINAL:
            new, new_version = manager.wait(job_id, version, timeout=heartbeat)
            if new is None:
                return
            if new_version == version and new["status"] not in TERMINAL:
                yield ": heartbeat\n\n"
                continue
            name = "progress" if new["progress"] != snap["progress"] and new["status"] == snap["status"] else "status"
            snap, version = new, new_version
            yield _event(name, snap)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
