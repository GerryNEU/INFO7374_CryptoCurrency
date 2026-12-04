"""GET /api/models and GET /api/findings (spec 014)."""

from src.app import views
from src.app.findings import findings_view
from src.models import registry


def test_models_lists_settings_from_config(client, tmp_config_dir):
    body = client.get("/api/models").json()
    assert body == views.models_view()
    assert [m["key"] for m in body] == [s.key for s in registry.selectable()]
    garch = {s["key"]: s["value"] for s in body[0]["settings"]}
    assert garch == registry.model_config("garch")
    tmp_config_dir.set("models/garch.yaml", "init_variance", "guideline")
    garch = {s["key"]: s["value"] for s in client.get("/api/models").json()[0]["settings"]}
    assert garch["init_variance"] == "guideline"


def test_findings_matches_the_view_and_needs_no_data(client, fetcher, locked):
    body = client.get("/api/findings")
    assert body.status_code == 200                     # frozen results, readable in any mode
    assert body.json() == findings_view()
    assert fetcher.calls == []
