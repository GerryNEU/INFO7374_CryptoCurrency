"""FR-004: with the final holdout unlocked, every data, fit, backtest and comparison endpoint refuses.

Later stories add their routes to ``ROUTES``.
"""

import pytest

from tests.api.conftest import run_body

COMPARE = {k: v for k, v in run_body().items() if k != "model"} | {"models": ["kalman"]}
ROUTES: list[tuple[str, str, dict | None]] = [
    ("GET", "/api/overview", None),
    ("POST", "/api/runs", run_body()),
    ("GET", "/api/runs/0123456789abcdef", None),
    ("GET", "/api/runs/0123456789abcdef/forecasts.csv", None),
    ("GET", "/api/runs/0123456789abcdef/report.json", None),
    ("GET", "/api/runs/0123456789abcdef/backtest", None),
    ("GET", "/api/runs/0123456789abcdef/backtest/ledger.csv", None),
    ("GET", "/api/runs/0123456789abcdef/backtest/summary.json", None),
    ("POST", "/api/comparisons", COMPARE),
    ("GET", "/api/comparisons/0123456789abcdef/leaderboard", None),
    ("GET", "/api/comparisons/0123456789abcdef/leaderboard.csv", None),
    ("GET", "/api/comparisons/0123456789abcdef/comparison.json", None),
]


def test_meta_reports_lock(client, locked):
    m = client.get("/api/meta").json()
    assert m["holdout"]["locked"] is True and m["holdout"]["mode"] == "final_eval"


@pytest.mark.parametrize("method,path,body", ROUTES)
def test_locked_routes_refuse(client, locked, fetcher, method, path, body):
    r = client.request(method, path, json=body)
    assert r.status_code == 423, r.text
    assert r.json()["error"]["step"] == "config"
    assert fetcher.calls == []
