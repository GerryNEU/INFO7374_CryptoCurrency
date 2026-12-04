"""Fixtures for the HTTP API tests (spec 013): a fresh app per test on fixture data, tiny networks."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.app import service
from tests.app.conftest import TINY
from tests.conftest import FakeFetcher


@pytest.fixture
def fetcher(monkeypatch) -> FakeFetcher:
    """Synthetic long histories for every ticker; every download goes through it (``calls``)."""
    f = FakeFetcher(use_fixtures=False)
    monkeypatch.setattr(service, "get_fetcher", lambda: f)
    return f


@pytest.fixture
def tiny(monkeypatch) -> None:
    monkeypatch.setattr(service, "MODEL_OVERRIDES", TINY)


@pytest.fixture
def app(fetcher, tiny):
    application = create_app(static_dir=None)
    yield application
    application.state.jobs.shutdown()


@pytest.fixture
def client(app) -> TestClient:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def locked(tmp_config_dir) -> None:
    """The final holdout unlocked: every UI must refuse to run (FR-004)."""
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")


BODY = dict(ticker="BTC-USD", start="2024-06-01", end="2026-05-31", model="kalman", target="log_return",
            horizon=1, scheme="quick_split")


def run_body(**kw) -> dict:
    return {**BODY, **kw}
