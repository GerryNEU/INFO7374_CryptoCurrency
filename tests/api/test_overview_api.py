"""GET /api/overview (spec 013 FR-000, FR-010)."""

from src.app.overview import coin_overview


def test_overview_matches_module_and_caches(client, app, fetcher):
    first = client.get("/api/overview")
    assert first.status_code == 200
    body = first.json()
    assert [c["ticker"] for c in body["coins"]] == ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
    assert body == coin_overview(app.state.core.settings, load=app.state.core.load_data)
    n = len(fetcher.calls)
    client.get("/api/overview")
    assert len(fetcher.calls) == n                  # second call served from the in-memory data cache


def test_overview_coin_error_keeps_200(client, fetcher, monkeypatch):
    from src.data.errors import DataUnavailableError

    orig = fetcher.fetch

    def flaky(ticker, start, end):
        if ticker == "XRP-USD":
            raise DataUnavailableError("no data for XRP-USD")
        return orig(ticker, start, end)

    monkeypatch.setattr(fetcher, "fetch", flaky)
    body = client.get("/api/overview").json()
    xrp = next(c for c in body["coins"] if c["ticker"] == "XRP-USD")
    assert xrp["error"]["step"] == "data"
    assert all(c["error"] is None for c in body["coins"] if c["ticker"] != "XRP-USD")
