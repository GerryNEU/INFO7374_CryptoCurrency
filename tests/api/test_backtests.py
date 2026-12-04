"""GET /api/runs/{id}/backtest and its exports (spec 013 FR-013–FR-015, FR-018)."""

from __future__ import annotations

from src.app import backtesting, service, views
from src.strategy import ledger_csv, summary_json
from tests.api.test_runs import run_once


def test_backtest_default_knobs_equals_views(client, app):
    rid = run_once(client, model="garch")
    body = client.get(f"/api/runs/{rid}/backtest").json()
    result = app.state.core.runs[rid]
    knobs = backtesting.default_knobs()
    prices, _ = app.state.core.load_data(result.request.ticker, result.request.start, result.request.end)
    b = backtesting.backtest_run(result, prices, knobs)
    expected = views.backtest_view(result, b, prices, knobs)
    view = body["view"]
    exports = view.pop("exports")
    expected.pop("exports")
    assert view == expected
    assert exports["csv"] == f"/runs/{rid}/backtest/ledger.csv"
    assert body["knobs"]["cost_per_side"] == knobs.cost_per_side


def test_knob_change_never_refits_and_is_cached(client, app, monkeypatch):
    rid = run_once(client)
    fits, backtests = [], []
    monkeypatch.setattr(service, "run", lambda *a, **k: fits.append(a))
    orig = backtesting.backtest_run

    def counting(*a, **k):
        backtests.append(a)
        return orig(*a, **k)

    monkeypatch.setattr(backtesting, "backtest_run", counting)
    jobs_before = client.get("/api/jobs/current").json()["job"]["job_id"]
    a = client.get(f"/api/runs/{rid}/backtest", params={"cost_per_side": 0.002}).json()
    b = client.get(f"/api/runs/{rid}/backtest", params={"cost_per_side": 0.002}).json()
    c = client.get(f"/api/runs/{rid}/backtest", params={"cost_per_side": 0.002, "signal_mode": "long_only"}).json()
    assert a == b and a["view"]["kpis"] != c["view"]["kpis"]
    assert fits == [] and len(backtests) == 2                   # FR-015: two distinct knob sets
    assert client.get("/api/jobs/current").json()["job"]["job_id"] == jobs_before


def test_invalid_knobs_are_422_with_fields(client):
    rid = run_once(client)
    r = client.get(f"/api/runs/{rid}/backtest", params={"cost_per_side": 0, "dead_band": 0.5})
    assert r.status_code == 422
    assert {i["field"] for i in r.json()["error"]["issues"]} == {"cost_per_side", "dead_band"}


def test_too_short_period_is_a_backtest_error(client, tmp_config_dir):
    rid = run_once(client)
    tmp_config_dir.set("backtest.yaml", "min_days", 100000)
    r = client.get(f"/api/runs/{rid}/backtest", params={"cost_per_side": 0.0011})
    assert r.status_code == 422 and r.json()["error"]["step"] == "backtest"
    assert client.get(f"/api/runs/{rid}").status_code == 200           # the forecast stays available


def test_exports_equal_engine_functions(client, app):
    rid = run_once(client)
    result = app.state.core.runs[rid]
    prices, _ = app.state.core.load_data(result.request.ticker, result.request.start, result.request.end)
    b = backtesting.backtest_run(result, prices, backtesting.default_knobs())
    csv = client.get(f"/api/runs/{rid}/backtest/ledger.csv")
    assert csv.text == ledger_csv(b) and "_backtest.csv" in csv.headers["content-disposition"]
    assert client.get(f"/api/runs/{rid}/backtest/summary.json").text == summary_json(b)


def test_unknown_run_backtest_is_404(client):
    assert client.get("/api/runs/0123456789abcdef/backtest").status_code == 404
