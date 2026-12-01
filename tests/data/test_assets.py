import pytest

from src.data.assets import list_assets, resolve_asset
from src.data.errors import UnknownAssetError


def test_list_assets_has_the_eleven_guideline_assets():
    tickers = [a.ticker for a in list_assets()]
    assert tickers == ["BTC-USD", "GC=F", "CL=F", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
                       "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X", "CNY=X"]


def test_usd_cny_is_a_weekday_fx_asset():
    a = resolve_asset("CNY=X")
    assert (a.ticker, a.name, a.asset_class, a.calendar, a.has_volume) == \
        ("CNY=X", "USD/CNY", "fx", "weekday", False)


@pytest.mark.parametrize("alias,canonical", [("JPY=X", "USDJPY=X"), ("CAD=X", "USDCAD=X"),
                                             ("CHF=X", "USDCHF=X"), ("BTC-USD", "BTC-USD")])
def test_resolve_asset_aliases(alias, canonical):
    assert resolve_asset(alias).ticker == canonical


@pytest.mark.parametrize("bad", ["XAU=X", "AAPL", ""])
def test_unknown_asset_raises(bad):
    with pytest.raises(UnknownAssetError):
        resolve_asset(bad)


def test_calendar_and_volume_flags():
    by = {a.ticker: a for a in list_assets()}
    assert by["BTC-USD"].calendar == "7d" and by["BTC-USD"].has_volume
    for t, a in by.items():
        if a.asset_class == "fx":
            assert a.has_volume is False and a.calendar == "weekday", t
