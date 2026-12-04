"""GET /api/meta, POST /api/validate, GET /api/backtest/validate (spec 013 FR-001–FR-004)."""

from src.app import copy, service
from src.app.backtesting import default_knobs
from src.app.settings import default_dates, load_app_settings
from src.models import registry
from tests.api.conftest import run_body


def test_meta_lists_inputs(client):
    m = client.get("/api/meta").json()
    assert [a["ticker"] for a in m["assets"]] == ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
    models = {x["key"]: x for x in m["models"]}
    assert list(models) == [s.key for s in registry.selectable()]
    assert models["lstm"]["slow"] and not models["garch"]["slow"]
    assert models["rnn_dir"]["kind"] == "classifier"
    assert models["garch"]["note"] == copy.MODEL_NOTES["garch"]
    assert m["horizons"] == [1, 5, 10]
    assert [s["key"] for s in m["schemes"]] == ["walk_forward", "quick_split"]
    start, end = default_dates(load_app_settings())
    assert m["defaults"]["start"] == start.isoformat() and m["defaults"]["end"] == end.isoformat()
    assert m["defaults"]["ticker"] == "BTC-USD"
    assert "rnn_dir" not in m["defaults"]["compare_models"]
    k = default_knobs()
    assert m["backtest"]["defaults"]["cost_per_side"] == k.cost_per_side
    assert m["backtest"]["bounds"]["max_cost_per_side"] == load_app_settings().backtest_ui.max_cost_per_side
    assert set(m["texts"]["how_to_read"]) == {"forecast", "backtest", "compare"}
    assert m["holdout"] == {"mode": "dev", "cutoff": "2026-06-01", "locked": False}


def test_validate_reports_field_issues_without_download(client, fetcher):
    r = client.post("/api/validate", json=run_body(start="2026-01-01", end="2025-01-01", horizon=7))
    assert r.status_code == 200
    body = r.json()
    req = service.RunRequest(**{**run_body(start="2026-01-01", end="2025-01-01", horizon=7)})
    assert body["issues"] == [{"field": i.field, "message": i.message}
                              for i in service.validate_request(req)]
    assert {i["field"] for i in body["issues"]} >= {"dates", "horizon"}
    assert body["folds"] is None and fetcher.calls == []


def test_validate_estimates_folds_and_warns_slow(client, fetcher):
    body = client.post("/api/validate", json=run_body(model="lstm", scheme="walk_forward")).json()
    req = service.RunRequest(**run_body(model="lstm", scheme="walk_forward"))
    assert body["issues"] == []
    assert body["folds"] == service.estimate_folds(req)
    assert body["folds_text"].startswith(f"About {body['folds']} folds × 2 models")
    assert body["slow_warning"].startswith("LSTM refits once per fold")
    assert fetcher.calls == []


def test_validate_classifier_text(client):
    body = client.post("/api/validate", json=run_body(model="rnn_dir", scheme="walk_forward")).json()
    assert body["folds_text"].endswith("× 1 model (direction classifier).")


def test_validate_malformed_body_is_400(client):
    r = client.post("/api/validate", json={"ticker": "BTC-USD"})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["step"] == "input" and {i["field"] for i in err["issues"]} >= {"start", "end", "model"}


def test_backtest_validate(client):
    assert client.get("/api/backtest/validate").json() == {"issues": []}
    issues = client.get("/api/backtest/validate", params={"cost_per_side": 0, "dead_band": 0.5}).json()["issues"]
    assert {i["field"] for i in issues} == {"cost_per_side", "dead_band"}
