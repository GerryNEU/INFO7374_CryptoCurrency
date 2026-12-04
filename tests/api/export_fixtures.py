"""``python -m tests.api.export_fixtures``: real API responses as front-end test fixtures (spec 013 T043).

Runs the API on synthetic data (FakeFetcher, tiny networks) and writes JSON under
``web/src/test/fixtures/``. Volatile fields (timestamps, job ids, git version) are pinned so the files
only change when the view shapes or the models change. ``tests/api/test_fixtures.py`` checks that the
committed files have the same structure as a fresh export.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "src" / "test" / "fixtures"
PINNED_TIME = "2026-12-01T12:00:00+00:00"

BODY = dict(ticker="BTC-USD", start="2024-06-01", end="2026-05-31", model="garch", target="log_return",
            horizon=1, scheme="quick_split")


def _pin(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("created_at", "started_at", "finished_at") and v:
                out[k] = PINNED_TIME
            elif k == "job_id":
                out[k] = "0" * 32
            elif k == "code_version":
                out[k] = "fixture"
            else:
                out[k] = _pin(v)
        return out
    if isinstance(obj, list):
        return [_pin(v) for v in obj]
    return obj


def _wait(client, job_id: str) -> dict:
    for _ in range(6000):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("finished", "stopped", "failed"):
            return job
        time.sleep(0.02)
    raise RuntimeError("job did not finish")


def _run(client, **kw) -> tuple[str, dict]:
    r = client.post("/api/runs", json={**BODY, **kw})
    job = r.json()["job"]
    final = _wait(client, job["job_id"]) if job else None
    return r.json()["result_id"], final


def build(client) -> dict[str, Any]:
    """Every fixture, keyed by file stem."""
    fx: dict[str, Any] = {}
    fx["meta"] = client.get("/api/meta").json()
    fx["validate_ok"] = client.post("/api/validate", json={**BODY, "model": "lstm", "scheme": "walk_forward"}).json()
    fx["validate_issues"] = client.post("/api/validate", json={**BODY, "start": "2026-05-01", "end": "2026-01-01"}).json()
    fx["overview"] = client.get("/api/overview").json()
    fx["models"] = client.get("/api/models").json()
    fx["findings"] = _real_findings()
    rid, job = _run(client)
    fx["job_finished"] = job
    fx["run_forecaster"] = client.get(f"/api/runs/{rid}").json()
    crid, _ = _run(client, model="rnn_dir")
    fx["run_classifier"] = client.get(f"/api/runs/{crid}").json()
    fx["backtest"] = client.get(f"/api/runs/{rid}/backtest").json() if _has(client, f"/api/runs/{rid}/backtest") else None
    fx["backtest_classifier"] = (client.get(f"/api/runs/{crid}/backtest").json()
                                 if _has(client, f"/api/runs/{crid}/backtest") else None)
    compare = {k: v for k, v in BODY.items() if k != "model"} | {"models": ["garch", "kalman"]}
    if _has(client, "/api/comparisons/estimate", post=compare):
        fx["compare_estimate"] = client.post("/api/comparisons/estimate", json=compare).json()
        r = client.post("/api/comparisons", json=compare)
        if r.json().get("job"):
            _wait(client, r.json()["job"]["job_id"])
        cid = r.json()["result_id"]
        fx["leaderboard"] = client.get(f"/api/comparisons/{cid}/leaderboard").json()
        fx["leaderboard_gross"] = client.get(f"/api/comparisons/{cid}/leaderboard", params={"basis": "gross"}).json()
    return {k: _pin(v) for k, v in fx.items() if v is not None}


def _real_findings() -> dict:
    """The committed reports/ outputs (the temporary test config would point elsewhere)."""
    from types import SimpleNamespace

    from src.app.findings import findings_view
    reports = ROOT / "reports"
    return findings_view(SimpleNamespace(tables=reports / "tables", manifests=reports / "manifests",
                                         holdout=reports / "holdout"))


def _has(client, path: str, post: dict | None = None) -> bool:
    """False while a later story's route does not exist yet (FastAPI's own 404)."""
    r = client.post(path, json=post) if post is not None else client.get(path)
    return not (r.status_code in (404, 405) and r.json()["error"]["message"] in ("Not Found", "Method Not Allowed"))


def export(out: Path = OUT) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from src.api.main import create_app
    from src.app import service
    from tests.app.conftest import TINY
    from tests.conftest import FakeFetcher

    fetcher = FakeFetcher(use_fixtures=False)
    service.get_fetcher = lambda: fetcher
    service.MODEL_OVERRIDES = TINY
    app = create_app(static_dir=None)
    with TestClient(app) as client:
        fx = build(client)
    app.state.jobs.shutdown()
    out.mkdir(parents=True, exist_ok=True)
    for name, data in fx.items():
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return fx


def main() -> int:
    """Run on a temporary copy of configs/ (like pytest), never touching the real data/ directory."""
    import os
    import tempfile

    from tests.conftest import CONFIG_ENV, TmpConfig

    cfg = TmpConfig(Path(tempfile.mkdtemp(prefix="cfl-fixtures-")))
    os.environ[CONFIG_ENV] = str(cfg.dir)
    fx = export()
    print(f"wrote {len(fx)} fixtures to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
