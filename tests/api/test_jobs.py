"""JobManager state machine (spec 013 research R2, data-model.md Job.status, Job.progress, Job.stage)."""

from __future__ import annotations

import threading
import time

import pandas as pd
import pytest

from src.api.jobs import JobConflict, JobManager
from src.api.state import AppState, run_id
from src.app.errors import UserFacingError
from src.app.settings import load_app_settings
from src.validation import FoldProgress
from tests.app.conftest import make_request


class FakeResult:
    def __init__(self, request):
        self.request = request
        self.kind = "forecaster"


class Gate:
    """A fake ``service.run``: reports ``folds`` folds, each waiting for ``step()`` from the test."""

    def __init__(self, folds: int = 3, fail_at: int | None = None):
        self.folds, self.fail_at = folds, fail_at
        self.go = threading.Semaphore(0)
        self.at_fold = threading.Event()
        self.calls = 0

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.go.release()

    def __call__(self, req, *, data, on_fold, settings, model_overrides):
        self.calls += 1
        for i in range(1, self.folds + 1):
            self.at_fold.set()
            assert self.go.acquire(timeout=10)
            if self.fail_at == i:
                raise UserFacingError("fit", "model blew up", hint="try another")
            on_fold(FoldProgress(label="kalman", fold=i, done=i, total=self.folds))
        return FakeResult(req)


@pytest.fixture
def core(monkeypatch):
    state = AppState(load_app_settings())
    monkeypatch.setattr(state, "load_data", lambda *a, **k: (pd.DataFrame({"close": [1.0]}), None))
    return state


def wait_until(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def test_run_finishes_and_result_is_stored_before_finished(core):
    gate = Gate(folds=3)
    seen = []
    orig = core.store_run

    def store(result):
        seen.append(mgr.get(job.job_id).status)        # status at the moment of storing
        return orig(result)

    core.store_run = store
    mgr = JobManager(core, run_fn=gate)
    job = mgr.submit_run(make_request())
    assert job.status in ("queued", "running")
    gate.step(3)
    wait_until(lambda: mgr.get(job.job_id).status == "finished")
    assert seen == ["running"]
    assert run_id(make_request()) in core.runs
    snap = mgr.snapshot(job.job_id)
    assert snap["progress"] == {"done": 3, "total": 3, "label": "kalman", "fold": 3}
    assert snap["stage"] == "forecast" and snap["started_at"] and snap["finished_at"]
    mgr.shutdown()


def test_failure_stores_nothing(core):
    gate = Gate(folds=3, fail_at=2)
    mgr = JobManager(core, run_fn=gate)
    job = mgr.submit_run(make_request())
    gate.step(3)
    wait_until(lambda: mgr.get(job.job_id).terminal)
    snap = mgr.snapshot(job.job_id)
    assert snap["status"] == "failed"
    assert snap["error"] == {"step": "fit", "message": "model blew up", "hint": "try another", "issues": []}
    assert core.runs == {}
    mgr.shutdown()


def test_cancel_while_running_stops_at_the_next_fold(core):
    gate = Gate(folds=5)
    mgr = JobManager(core, run_fn=gate)
    job = mgr.submit_run(make_request())
    gate.step(1)
    wait_until(lambda: mgr.get(job.job_id).progress["done"] == 1)
    assert mgr.cancel(job.job_id).status == "stopping"          # at once (SC-004)
    assert mgr.active() is None                                 # stopping is not active (FR-009)
    gate.step(1)
    wait_until(lambda: mgr.get(job.job_id).status == "stopped")
    assert core.runs == {}
    mgr.shutdown()


def test_new_job_queues_behind_a_stopping_one(core):
    gate = Gate(folds=3)
    mgr = JobManager(core, run_fn=gate)
    first = mgr.submit_run(make_request())
    gate.step(1)
    wait_until(lambda: mgr.get(first.job_id).progress["done"] == 1)
    mgr.cancel(first.job_id)
    second = mgr.submit_run(make_request(model="garch"))
    assert mgr.get(second.job_id).status == "queued"
    assert mgr.current().job_id == second.job_id
    gate.step(10)
    wait_until(lambda: mgr.get(second.job_id).status == "finished")
    assert mgr.get(first.job_id).status == "stopped"
    mgr.shutdown()


def test_cancel_while_queued(core):
    gate = Gate(folds=2)
    mgr = JobManager(core, run_fn=gate)
    first = mgr.submit_run(make_request())
    gate.step(1)
    wait_until(lambda: mgr.get(first.job_id).progress["done"] == 1)
    mgr.cancel(first.job_id)
    queued = mgr.submit_run(make_request(model="garch"))
    assert mgr.cancel(queued.job_id).status == "stopped"
    gate.step(5)
    wait_until(lambda: mgr.get(first.job_id).terminal)
    time.sleep(0.05)
    assert gate.calls == 1                                       # the queued job never ran
    mgr.shutdown()


def test_only_one_active_job(core):
    gate = Gate(folds=2)
    mgr = JobManager(core, run_fn=gate)
    first = mgr.submit_run(make_request())
    with pytest.raises(JobConflict) as exc:
        mgr.submit_run(make_request(model="garch"))
    assert exc.value.active.job_id == first.job_id
    gate.step(2)
    mgr.shutdown()


def test_history_is_bounded(core, tmp_config_dir):
    tmp_config_dir.set("app.yaml", "api.job_history", 2)
    core.settings = load_app_settings()
    gate = Gate(folds=1)
    mgr = JobManager(core, run_fn=gate)
    ids = []
    for model in ("kalman", "garch", "rnn"):
        job = mgr.submit_run(make_request(model=model))
        ids.append(job.job_id)
        gate.step(1)
        wait_until(lambda: mgr.get(job.job_id).terminal)
    assert mgr.get(ids[0]) is None and mgr.get(ids[2]) is not None
    assert mgr.current().job_id == ids[2]                        # most recent after it finished
    mgr.shutdown()


def test_wait_returns_on_change(core):
    gate = Gate(folds=2)
    mgr = JobManager(core, run_fn=gate)
    job = mgr.submit_run(make_request())
    wait_until(lambda: mgr.get(job.job_id).status == "running")
    v0 = mgr.get(job.job_id).version
    gate.step(1)
    snap, v1 = mgr.wait(job.job_id, v0, timeout=5)
    assert v1 != v0 and snap["status"] == "running"
    gate.step(1)
    mgr.shutdown()
