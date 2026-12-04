"""POST/GET /api/runs and exports (spec 013 FR-005–FR-007, FR-009, FR-011, FR-012, FR-018)."""

from __future__ import annotations

import time

from src.app import report, service, views
from tests.api.conftest import run_body


def wait_finished(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("finished", "stopped", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def run_once(client, **kw):
    r = client.post("/api/runs", json=run_body(**kw))
    assert r.status_code == 202, r.text
    job = wait_finished(client, r.json()["job"]["job_id"])
    assert job["status"] == "finished", job
    return r.json()["result_id"]


def count_fits(monkeypatch):
    calls = []
    orig = service.run

    def counting(*a, **k):
        calls.append(a[0])
        return orig(*a, **k)

    monkeypatch.setattr(service, "run", counting)
    return calls


def test_run_then_reuse_without_refit(client, monkeypatch):
    fits = count_fits(monkeypatch)
    rid = run_once(client)
    again = client.post("/api/runs", json=run_body())
    assert again.status_code == 200 and again.json() == {"result_id": rid, "job": None}
    assert len(fits) == 1


def test_run_view_equals_views_output(client, app):
    rid = run_once(client)
    body = client.get(f"/api/runs/{rid}").json()
    result = app.state.core.runs[rid]
    expected = views.forecast_view(result)
    expected["exports"] |= {"csv": f"/runs/{rid}/forecasts.csv", "json": f"/runs/{rid}/report.json"}
    assert body["view"] == expected
    assert body["kind"] == "forecaster" and body["request"] == run_body()


def test_classifier_run_view(client):
    rid = run_once(client, model="rnn_dir")
    body = client.get(f"/api/runs/{rid}").json()
    assert body["kind"] == "classifier" and body["request"]["target"] == "direction"
    assert "chart" not in body["view"] and body["view"]["confusion"]["counts"]


def test_second_request_while_active_is_409(client):
    first = client.post("/api/runs", json=run_body(model="lstm", scheme="walk_forward", start="2023-06-01"))
    assert first.status_code == 202
    other = client.post("/api/runs", json=run_body(model="garch"))
    assert other.status_code == 409
    assert other.json()["active_job"]["job_id"] == first.json()["job"]["job_id"]
    same = client.post("/api/runs", json=run_body(model="lstm", scheme="walk_forward", start="2023-06-01"))
    assert same.status_code == 202 and same.json()["job"]["job_id"] == first.json()["job"]["job_id"]
    client.delete(f"/api/jobs/{first.json()['job']['job_id']}")
    wait_finished(client, first.json()["job"]["job_id"])


def test_invalid_input_is_422_without_download(client, fetcher):
    r = client.post("/api/runs", json=run_body(start="2026-05-01", end="2026-01-01"))
    assert r.status_code == 422
    assert r.json()["error"]["issues"][0]["field"] == "dates"
    assert fetcher.calls == []


def test_unknown_run_is_404(client):
    r = client.get("/api/runs/0123456789abcdef")
    assert r.status_code == 404 and "server may have restarted" in r.json()["error"]["message"]


def test_exports_equal_service_functions(client, app):
    rid = run_once(client)
    result = app.state.core.runs[rid]
    csv = client.get(f"/api/runs/{rid}/forecasts.csv")
    assert csv.content == report.forecasts_csv(result)
    assert csv.headers["content-type"].startswith("text/csv")
    assert 'filename="BTC-USD_kalman_log_return_h1_quick_split.csv"' in csv.headers["content-disposition"]
    assert client.get(f"/api/runs/{rid}/report.json").content == report.report_json(result)


def test_failed_run_reports_its_error(client, monkeypatch):
    from src.app.errors import UserFacingError

    def boom(*a, **k):
        raise UserFacingError("data", "Data unavailable: provider down", hint="Check the network")

    monkeypatch.setattr(service, "run", boom)
    r = client.post("/api/runs", json=run_body(model="garch"))
    job = wait_finished(client, r.json()["job"]["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == {"step": "data", "message": "Data unavailable: provider down",
                            "hint": "Check the network", "issues": []}
