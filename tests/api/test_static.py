"""Single-address serving of the built web app (spec 013 FR-027, research R9)."""

from fastapi.testclient import TestClient

from src.api.main import create_app


def test_serves_index_assets_and_spa_fallback(tmp_path, fetcher, tiny):
    (tmp_path / "index.html").write_text("<!doctype html><title>app</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    app = create_app(static_dir=tmp_path)
    with TestClient(app) as c:
        assert c.get("/").text.startswith("<!doctype html>")
        assert c.get("/forecast?ticker=ETH-USD").text.startswith("<!doctype html>")       # client route
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/meta").status_code == 200
        missing = c.get("/api/nope")
        assert missing.status_code == 404 and missing.json()["error"]["message"]
        assert c.get("/../../etc/passwd").text.startswith("<!doctype html>")               # no path escape
    app.state.jobs.shutdown()


def test_without_a_build_only_the_api_is_served(tmp_path, fetcher, tiny):
    app = create_app(static_dir=tmp_path)            # no index.html
    with TestClient(app) as c:
        assert c.get("/").status_code == 404
        assert c.get("/api/meta").status_code == 200
    app.state.jobs.shutdown()
