"""Live smoke test against Yahoo Finance (quickstart.md §2). Run with: pytest -m network"""

import pytest

from src.data._cache import slug
from src.data.fetch import YFinanceFetcher
from src.data.loader import build_panel, load_series

pytestmark = pytest.mark.network

TICKERS = ["BTC-USD", "GC=F", "CL=F", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
           "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X"]


@pytest.mark.parametrize("ticker", TICKERS)
def test_every_asset_downloads_and_caches(ticker, tmp_config_dir):
    df, rep = load_series(ticker, "2023-01-01", "2023-12-31", fetcher=YFinanceFetcher())
    assert len(df) > 200, rep.summary()
    assert (tmp_config_dir.cache_dir / f"{slug(ticker)}.parquet").is_file()
    assert (tmp_config_dir.cache_dir / f"{slug(ticker)}.meta.json").is_file()


def test_btc_panel_live(tmp_config_dir):
    panel, rep = build_panel("BTC-USD", "2023-01-01", "2023-12-31", fetcher=YFinanceFetcher())
    assert len(panel) == 365
    for k in ("dxy", "vix", "spx", "eth"):
        assert panel[k].notna().mean() > 0.95, (k, rep.unavailable.get(k))
