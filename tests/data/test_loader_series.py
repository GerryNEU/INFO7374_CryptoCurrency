"""load_series (US1): FR-002, FR-004, FR-009a, FR-011, FR-017."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data.errors import InvalidDateRangeError, UnknownAssetError
from src.data.loader import load_series
from tests.conftest import load_fixture

BASE = ["close", "close_raw", "open_raw", "log_return", "flag_jump", "flag_corrected"]


def test_btc_columns_and_raw_close(fake_fetcher):
    df, rep = load_series("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert set(df.columns) == set(BASE) | {"volume"}
    fixture = load_fixture("btc_7d")
    pd.testing.assert_series_equal(df["close_raw"], fixture["close"], check_names=False)
    # open_raw is the provider open, passed through uncleaned (spec 007, research R7)
    pd.testing.assert_series_equal(df["open_raw"], fixture["open"], check_names=False)
    assert rep.ticker == "BTC-USD"
    assert rep.n_rows == 120
    assert len(pd.date_range("2023-01-01", "2023-04-30")) == len(df)   # one row per calendar day


def test_fx_has_no_volume_and_no_weekends(fake_fetcher):
    df, rep = load_series("EURUSD=X", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert set(df.columns) == set(BASE)
    assert rep.unavailable["volume"] == "all"
    assert (df.index.day_of_week < 5).all()


def test_raw_price_source(fake_fetcher):
    df, _ = load_series("BTC-USD", "2023-01-01", "2023-04-30", price_source="raw", fetcher=fake_fetcher)
    pd.testing.assert_series_equal(df["close"], df["close_raw"], check_names=False)
    pd.testing.assert_series_equal(df["log_return"], np.log(df["close_raw"]).diff(), check_names=False)


def test_actual_start_is_reported(fake_fetcher):
    df, rep = load_series("BTC-USD", "2022-12-01", "2023-01-31", fetcher=fake_fetcher)
    assert rep.requested_start == date(2022, 12, 1)
    assert rep.actual_start == date(2023, 1, 1)
    assert rep.actual_end == date(2023, 1, 31)


def test_end_date_is_inclusive(fake_fetcher):
    df, _ = load_series("BTC-USD", "2023-01-01", "2023-01-31", fetcher=fake_fetcher)
    assert df.index[-1] == pd.Timestamp("2023-01-31")


def test_invalid_ranges_and_tickers(fake_fetcher):
    with pytest.raises(InvalidDateRangeError):
        load_series("BTC-USD", "2023-02-01", "2023-01-01", fetcher=fake_fetcher)
    with pytest.raises(InvalidDateRangeError):
        load_series("BTC-USD", "not-a-date", "2023-01-01", fetcher=fake_fetcher)
    with pytest.raises(UnknownAssetError):
        load_series("XAU=X", "2023-01-01", "2023-02-01", fetcher=fake_fetcher)
    with pytest.raises(ValueError):
        load_series("BTC-USD", "2023-01-01", "2023-02-01", price_source="adj", fetcher=fake_fetcher)


def test_alias_resolves_to_canonical(fake_fetcher):
    df, rep = load_series("JPY=X", "2023-01-01", "2023-03-31", fetcher=fake_fetcher)
    assert rep.ticker == "USDJPY=X"
    assert fake_fetcher.calls[0][0] == "USDJPY=X"


@pytest.mark.parametrize("ticker", ["BTC-USD", "GC=F", "CL=F", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
                                    "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X"])
def test_every_guideline_asset_loads(fake_fetcher, ticker):
    start = "2020-03-02" if ticker == "CL=F" else "2023-01-01"
    end = "2020-05-29" if ticker == "CL=F" else "2023-03-31"
    df, rep = load_series(ticker, start, end, fetcher=fake_fetcher)
    assert len(df) > 40
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert ("volume" in df.columns) == (not ticker.endswith("=X"))
