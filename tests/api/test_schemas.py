"""Wire types (spec 013, contracts/http_api.md Shared wire types; data-model.md Job)."""

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from src.api.schemas import ComparisonIn, JobOut, RunRequestIn, knobs_query, request_dict
from src.app.backtesting import BacktestKnobs, ComparisonRequest, default_knobs
from src.app.service import RunRequest
from tests.api.conftest import run_body


def test_run_request_in_converts():
    req = RunRequestIn(**run_body()).to_request()
    assert req == RunRequest(ticker="BTC-USD", start=date(2024, 6, 1), end=date(2026, 5, 31), model="kalman",
                             target="log_return", horizon=1, scheme="quick_split")
    assert request_dict(req) == run_body()


def test_run_request_in_rejects_unknown_fields_and_bad_types():
    with pytest.raises(ValidationError):
        RunRequestIn(**run_body(), extra=1)
    with pytest.raises(ValidationError):
        RunRequestIn(**run_body(start="not a date"))


def test_comparison_in_converts():
    body = {k: v for k, v in run_body().items() if k != "model"} | {"models": ["kalman", "garch"]}
    creq = ComparisonIn(**body).to_request()
    assert isinstance(creq, ComparisonRequest) and creq.models == ("garch", "kalman")
    assert request_dict(creq)["models"] == ["garch", "kalman"]


def test_knobs_query_defaults_and_overrides():
    assert knobs_query(None, None, None, None, None) == default_knobs()
    k = knobs_query("long_only", 0.002, "open_next", 0.0005, 0.4)
    assert k == BacktestKnobs("long_only", 0.002, "open_next", 0.0005, 0.4)


def _job(**kw):
    base = dict(job_id="a" * 32, kind="run", status="queued", stage="queued", progress={"done": 0},
                request=run_body(), result_id="b" * 16, created_at=datetime.now(timezone.utc))
    return JobOut(**{**base, **kw})


@pytest.mark.parametrize("status", ["queued", "running", "stopping", "finished", "stopped", "failed"])
def test_job_statuses(status):
    assert _job(status=status).status == status


@pytest.mark.parametrize("field,value", [("status", "paused"), ("stage", "train"), ("kind", "sweep")])
def test_job_rejects_undeclared_values(field, value):
    with pytest.raises(ValidationError):
        _job(**{field: value})


def test_job_serialises_every_field():
    j = _job().model_dump(mode="json")
    assert set(j) == {"job_id", "kind", "status", "stage", "progress", "request", "result_id", "error",
                      "created_at", "started_at", "finished_at"}
    assert j["progress"] == {"done": 0, "total": None, "label": None, "fold": None}
