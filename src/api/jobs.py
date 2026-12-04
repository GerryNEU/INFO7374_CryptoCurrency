"""Background jobs for forecast runs and comparisons (spec 013, research.md R2, data-model.md Job).

One worker thread runs one job at a time (FR-009; seeding and PyTorch state stay race-free). A job
reports progress through the existing ``on_fold`` callback, which also raises ``JobCancelled`` once
Stop was pressed, so cancellation happens at fold boundaries, as with Streamlit's Stop. ``service.run``
and ``backtesting.run_comparison`` catch ``Exception`` only, so a ``BaseException`` passes through them
and nothing is stored (FR-006). A result is stored *before* the job's status becomes ``finished``
(FR-007), so a client that sees ``finished`` can always fetch it.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from src.api.schemas import ACTIVE, TERMINAL, request_dict
from src.api.state import AppState, comparison_id, run_id
from src.app import backtesting, service
from src.app.backtesting import ComparisonRequest
from src.app.errors import UserFacingError, to_user_error
from src.app.service import RunRequest


class JobCancelled(BaseException):
    """Raised from ``on_fold`` after Stop; not an ``Exception``, so the service layer lets it through."""


class JobConflict(Exception):
    """A job is already active (FR-009)."""

    def __init__(self, active: "Job"):
        super().__init__("A run or comparison is already in progress.")
        self.active = active


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Job:
    """data-model.md Job: job_id, kind, request, result_id, status, stage, progress, error, times."""

    kind: str
    request: RunRequest | ComparisonRequest
    result_id: str
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"
    stage: str = "queued"
    progress: dict[str, Any] = field(default_factory=lambda: {"done": 0, "total": None, "label": None,
                                                              "fold": None})
    error: dict[str, Any] | None = None
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    version: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL

    def snapshot(self) -> dict[str, Any]:
        return {"job_id": self.job_id, "kind": self.kind, "status": self.status, "stage": self.stage,
                "progress": dict(self.progress), "request": request_dict(self.request),
                "result_id": self.result_id, "error": self.error,
                "created_at": self.created_at.isoformat(),
                "started_at": self.started_at.isoformat() if self.started_at else None,
                "finished_at": self.finished_at.isoformat() if self.finished_at else None}


RunFn = Callable[..., Any]


class JobManager:
    """Queue, run, cancel and observe jobs; ``current()`` lets a reloaded page reattach (FR-008a)."""

    def __init__(self, core: AppState, *, run_fn: RunFn | None = None, compare_fn: RunFn | None = None):
        self.core = core
        self._run_fn = run_fn
        self._compare_fn = compare_fn
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._cond = threading.Condition()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cfl-job")
        self._closed = False

    # -- queries
    def get(self, job_id: str) -> Job | None:
        with self._cond:
            return self._jobs.get(job_id)

    def active(self) -> Job | None:
        with self._cond:
            return next((j for j in reversed(self._jobs.values()) if j.active), None)

    def current(self) -> Job | None:
        """The active job, else the most recent one of any status."""
        with self._cond:
            active = next((j for j in reversed(self._jobs.values()) if j.active), None)
            if active is not None:
                return active
            return next(reversed(self._jobs.values()), None)

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._cond:
            job = self._jobs.get(job_id)
            return None if job is None else job.snapshot()

    def wait(self, job_id: str, version: int, timeout: float) -> tuple[dict[str, Any] | None, int]:
        """Block until the job changes past ``version`` (or ``timeout``); returns (snapshot, version)."""
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return None, version
            self._cond.wait_for(lambda: job.version != version or job.terminal, timeout=timeout)
            return job.snapshot(), job.version

    # -- commands
    def submit_run(self, req: RunRequest) -> Job:
        return self._submit(Job(kind="run", request=req, result_id=run_id(req)))

    def submit_comparison(self, creq: ComparisonRequest) -> Job:
        return self._submit(Job(kind="comparison", request=creq, result_id=comparison_id(creq)))

    def cancel(self, job_id: str) -> Job | None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None or job.terminal:
                return job
            job.cancel_event.set()
            if job.status == "queued":
                self._set(job, status="stopped", finished_at=_now())
            elif job.status == "running":
                self._set(job, status="stopping")
            return job

    def shutdown(self) -> None:
        with self._cond:
            self._closed = True
            for job in self._jobs.values():
                if not job.terminal:
                    job.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # -- internals
    def _submit(self, job: Job) -> Job:
        with self._cond:
            if self._closed:
                raise RuntimeError("the job manager is shut down")
            active = next((j for j in self._jobs.values() if j.active), None)
            if active is not None:
                raise JobConflict(active)
            self._jobs[job.job_id] = job
            self._trim()
            self._cond.notify_all()
        self._executor.submit(self._execute, job)
        return job

    def _trim(self) -> None:
        limit = self.core.settings.api.job_history
        terminal = [k for k, j in self._jobs.items() if j.terminal]
        while len(self._jobs) > limit and terminal:
            self._jobs.pop(terminal.pop(0))

    def _set(self, job: Job, **changes: Any) -> None:
        """Apply changes under the lock and wake every SSE subscriber (caller may hold the lock)."""
        with self._cond:
            for k, v in changes.items():
                setattr(job, k, v)
            job.version += 1
            self._cond.notify_all()

    def _on_fold(self, job: Job) -> Callable[[Any], None]:
        def on_fold(p) -> None:
            if job.cancel_event.is_set():
                raise JobCancelled()
            done_all = p.total is not None and p.done >= p.total
            self._set(job, progress={"done": int(p.done), "total": int(p.total) if p.total is not None else None,
                                     "label": str(p.label) if p.label is not None else None,
                                     "fold": int(p.fold) if p.fold is not None else None},
                      stage="forecast" if done_all and job.kind == "run" else job.stage)
            if job.cancel_event.is_set():
                raise JobCancelled()
        return on_fold

    def _execute(self, job: Job) -> None:
        with self._cond:
            if job.terminal:                   # cancelled while queued
                return
            if job.cancel_event.is_set():
                self._set(job, status="stopped", finished_at=_now())
                return
            self._set(job, status="running", stage="data", started_at=_now())
        try:
            req = job.request
            df, quality = self.core.load_data(req.ticker, req.start, req.end)
            if job.cancel_event.is_set():
                raise JobCancelled()
            self._set(job, stage="fit")
            if job.kind == "run":
                fn = self._run_fn or service.run
                result = fn(req, data=(df, quality), on_fold=self._on_fold(job), settings=self.core.settings,
                            model_overrides=service.MODEL_OVERRIDES)
                if job.cancel_event.is_set():
                    raise JobCancelled()
                self.core.store_run(result)                      # store first, then finish (FR-007)
            else:
                fn = self._compare_fn or backtesting.run_comparison
                run = fn(req, df, on_fold=self._on_fold(job), settings=self.core.settings,
                         model_overrides=service.MODEL_OVERRIDES, runs=self.core.runs_by_request())
                if job.cancel_event.is_set():
                    raise JobCancelled()
                self.core.comparisons[job.result_id] = run
            self._set(job, status="finished", finished_at=_now())
        except JobCancelled:
            self._set(job, status="stopped", finished_at=_now())
        except Exception as exc:  # noqa: BLE001 - reported to the client as the job's error
            err = to_user_error(exc, step=_step(job))
            self._set(job, status="failed", finished_at=_now(),
                      error={"step": err.step, "message": err.message, "hint": err.hint, "issues": []})


def _step(job: Job) -> str:
    stage = job.stage
    return stage if stage in ("data", "fit", "forecast", "backtest") else "fit"


__all__ = ["Job", "JobCancelled", "JobConflict", "JobManager", "UserFacingError"]
