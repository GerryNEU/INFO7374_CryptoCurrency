"""Progress stream, reattach and Stop (spec 013 FR-005, FR-006, FR-008a; research R3)."""

from __future__ import annotations

import json
import time

from tests.api.conftest import run_body
from tests.api.test_runs import wait_finished

SLOW = dict(model="kalman", scheme="walk_forward", start="2023-06-01")


def read_events(client, job_id):
    events = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as s:
        assert s.headers["content-type"].startswith("text/event-stream")
        name = None
        for line in s.iter_lines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                events.append((name, json.loads(line[5:])))
    return events


def test_stream_reports_progress_and_closes(client):
    r = client.post("/api/runs", json=run_body(**SLOW))
    events = read_events(client, r.json()["job"]["job_id"])
    names = [n for n, _ in events]
    assert names[0] == "status" and "progress" in names
    last = events[-1][1]
    assert last["status"] == "finished"
    assert last["progress"]["done"] == last["progress"]["total"] > 1
    done = [e["progress"]["done"] for n, e in events if n == "progress"]
    assert done == sorted(done)
    assert set(events[0][1]) >= {"job_id", "status", "progress", "request", "result_id"}


def test_current_job_supports_reload(client):
    assert client.get("/api/jobs/current").json() == {"job": None}
    r = client.post("/api/runs", json=run_body(**SLOW))
    job_id = r.json()["job"]["job_id"]
    during = client.get("/api/jobs/current").json()["job"]
    assert during["job_id"] == job_id and during["request"] == run_body(**SLOW)
    wait_finished(client, job_id)
    after = client.get("/api/jobs/current").json()["job"]
    assert after["job_id"] == job_id and after["status"] == "finished"
    assert client.get(f"/api/runs/{after['result_id']}").status_code == 200


def test_stop_returns_stopping_then_stopped(client, app):
    r = client.post("/api/runs", json=run_body(**SLOW))
    job_id = r.json()["job"]["job_id"]
    end = time.time() + 30
    while client.get(f"/api/jobs/{job_id}").json()["progress"]["done"] < 1 and time.time() < end:
        time.sleep(0.02)
    stop = client.delete(f"/api/jobs/{job_id}")
    assert stop.status_code == 202 and stop.json()["status"] in ("stopping", "stopped")
    job = wait_finished(client, job_id)
    assert job["status"] == "stopped"
    assert app.state.core.runs == {}
    again = client.delete(f"/api/jobs/{job_id}")
    assert again.status_code == 200 and again.json()["status"] == "stopped"
    assert client.delete("/api/jobs/nope").status_code == 404
