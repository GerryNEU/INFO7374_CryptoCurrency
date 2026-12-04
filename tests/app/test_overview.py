"""Coin overview (spec 013 FR-000, data-model.md Coin overview) including the holdout leakage guard."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.app import formatting as f
from src.app import service
from src.app.overview import coin_overview, downsample
from src.app.service import RunRequest
from src.app.settings import load_app_settings
from src.data.errors import DataUnavailableError
from src.data.assets import list_assets
from tests.conftest import FakeFetcher


def loader(fetcher, failing=()):
    def load(ticker, start, end):
        if ticker in failing:
            raise DataUnavailableError(f"provider down for {ticker}")
        req = RunRequest(ticker=ticker, start=start, end=end, model="garch", target="price", horizon=1,
                         scheme="quick_split")
        return service.load_data(req, fetcher=fetcher)
    return load


@pytest.fixture
def fetcher():
    return FakeFetcher(use_fixtures=False)     # synthetic history 2015-01-01..2026-11-30, past the cutoff


def test_one_card_per_in_scope_coin(fetcher):
    ov = coin_overview(load_app_settings(), load=loader(fetcher))
    assert [c["ticker"] for c in ov["coins"]] == [a.ticker for a in list_assets()]
    assert all(c["error"] is None for c in ov["coins"])
    btc = ov["coins"][0]
    assert btc["name"] == "Bitcoin"
    first, last = btc["first_close"]["value"], btc["latest_close"]["value"]
    assert btc["change"]["value"] == pytest.approx(last / first - 1)
    assert btc["change"]["text"] == f.pct(last / first - 1, signed=True)
    assert btc["change"]["tone"] == f.tone(last / first - 1)
    assert btc["latest_close"]["text"] == f.fixed(2)(last)
    assert btc["sparkline"][-1] == [btc["latest_date"], last]


def test_sparkline_is_downsampled(fetcher, tmp_config_dir):
    tmp_config_dir.set("app.yaml", "api.sparkline_points", 25)
    ov = coin_overview(load_app_settings(), load=loader(fetcher))
    spark = ov["coins"][0]["sparkline"]
    assert 2 <= len(spark) <= 25


def test_downsample_keeps_ends():
    s = pd.Series(range(1000), index=pd.date_range("2020-01-01", periods=1000))
    d = downsample(s, 10)
    assert len(d) == 10 and d.iloc[0] == 0 and d.iloc[-1] == 999
    assert downsample(s.iloc[:5], 10).equals(s.iloc[:5])


def test_a_failing_coin_does_not_break_the_others(fetcher):
    ov = coin_overview(load_app_settings(), load=loader(fetcher, failing={"SOL-USD"}))
    by = {c["ticker"]: c for c in ov["coins"]}
    assert by["SOL-USD"]["error"]["step"] == "data" and "provider down" in by["SOL-USD"]["error"]["message"]
    assert by["SOL-USD"]["latest_close"] is None and by["SOL-USD"]["sparkline"] == []
    assert all(by[t]["error"] is None for t in by if t != "SOL-USD")


def test_no_holdout_date_reaches_the_overview(fetcher, cutoff):
    """Leakage: the fixture history runs past the cutoff; no card may show a date on or after it."""
    ov = coin_overview(load_app_settings(), load=loader(fetcher), today=date(2026, 11, 30))
    assert date.fromisoformat(ov["period"]["end"]) < cutoff
    for c in ov["coins"]:
        assert date.fromisoformat(c["latest_date"]) < cutoff
        assert all(date.fromisoformat(d) < cutoff for d, _ in c["sparkline"])
    assert all(end < cutoff for _, _, end in fetcher.calls)
