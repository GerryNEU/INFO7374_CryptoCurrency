"""/api/comparisons (spec 013 FR-016–FR-018)."""

from __future__ import annotations

import time

from src.app import backtesting
from tests.api.conftest import run_body
from tests.api.test_runs import run_once, wait_finished

BODY = {k: v for k, v in run_body().items() if k != "model"} | {"models": ["garch", "kalman"]}


def compare_once(client, body=BODY):
    r = client.post("/api/comparisons", json=body)
    assert r.status_code == 202, r.text
    job = wait_finished(client, r.json()["job"]["job_id"])
    assert job["status"] == "finished", job
    return r.json()["result_id"]


def test_estimate_lists_reused_runs(client):
    first = client.post("/api/comparisons/estimate", json=BODY).json()
    assert first["reused"] == [] and first["n_fits"] is not None and first["issues"] == []
    run_once(client, model="garch")
    after = client.post("/api/comparisons/estimate", json=BODY).json()
    assert after["reused"] == ["garch"] and "1 reused" in after["text"]


def test_estimate_reports_issues(client):
    r = client.post("/api/comparisons/estimate", json={**BODY, "models": []}).json()
    assert r["issues"][0]["field"] == "models" and r["text"] is None


def test_comparison_leaderboard_and_basis_switch(client, app, monkeypatch):
    cid = compare_once(client)
    calls = []
    orig = backtesting.leaderboard

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(backtesting, "leaderboard", counting)
    net = client.get(f"/api/comparisons/{cid}/leaderboard").json()
    gross = client.get(f"/api/comparisons/{cid}/leaderboard", params={"basis": "gross"}).json()
    assert len(calls) == 1                                     # basis never recomputes
    assert net["view"]["basis"] == "net" and gross["view"]["basis"] == "gross"
    assert net["view"]["table"] != gross["view"]["table"]
    labels = [r["label"] for r in net["view"]["table"]["rows"]]
    assert {"GARCH(1,1)", "Kalman Filter", "Naive (baseline)", "Buy-and-hold"} == set(labels)
    assert net["request"] == BODY


def test_repeat_comparison_is_reused(client):
    cid = compare_once(client)
    again = client.post("/api/comparisons", json=BODY)
    assert again.status_code == 200 and again.json() == {"result_id": cid, "job": None}


def test_failed_model_is_listed_and_others_ranked(client, monkeypatch):
    from src.models import registry
    orig = registry.build

    def build(key, *a, **k):
        if key == "kalman":
            raise RuntimeError("kalman exploded")
        return orig(key, *a, **k)

    monkeypatch.setattr(registry, "build", build)
    cid = compare_once(client)
    view = client.get(f"/api/comparisons/{cid}/leaderboard").json()["view"]
    assert [f["key"] for f in view["failed"]] == ["kalman"]
    assert "Kalman Filter" not in [r["label"] for r in view["table"]["rows"]]
    assert "GARCH(1,1)" in [r["label"] for r in view["table"]["rows"]]


def test_stop_stores_nothing(client, app):
    body = {**BODY, "scheme": "walk_forward", "start": "2023-06-01", "models": ["lstm", "rnn"]}
    r = client.post("/api/comparisons", json=body)
    job_id = r.json()["job"]["job_id"]
    end = time.time() + 30
    while client.get(f"/api/jobs/{job_id}").json()["progress"]["done"] < 1 and time.time() < end:
        time.sleep(0.02)
    client.delete(f"/api/jobs/{job_id}")
    assert wait_finished(client, job_id)["status"] == "stopped"
    assert app.state.core.comparisons == {}


def test_exports_equal_service_functions(client, app):
    cid = compare_once(client)
    run = app.state.core.comparisons[cid]
    prices, _ = app.state.core.load_data(run.request.ticker, run.request.start, run.request.end)
    lb = backtesting.leaderboard(run, prices, backtesting.default_knobs())
    assert client.get(f"/api/comparisons/{cid}/leaderboard.csv").text == backtesting.leaderboard_csv(lb)
    assert client.get(f"/api/comparisons/{cid}/comparison.json").text == backtesting.comparison_json(lb)


def test_unknown_comparison_is_404_and_bad_basis_400(client):
    assert client.get("/api/comparisons/0123456789abcdef/leaderboard").status_code == 404
    cid = compare_once(client)
    assert client.get(f"/api/comparisons/{cid}/leaderboard", params={"basis": "both"}).status_code == 400
