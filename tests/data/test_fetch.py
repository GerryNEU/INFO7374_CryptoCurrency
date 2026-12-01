"""Offline tests for YFinanceFetcher (yfinance.download is monkeypatched)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import yfinance

from src.data.errors import DataUnavailableError
from src.data.fetch import Fetcher, YFinanceFetcher

RAW_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _provider_frame(tz=None, multi=False):
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz=tz)
    data = {
        "Open": np.arange(5.0) + 1, "High": np.arange(5.0) + 2, "Low": np.arange(5.0),
        "Close": np.arange(5.0) + 1.5, "Adj Close": np.arange(5.0) + 1.4, "Volume": np.arange(5) * 10,
    }
    df = pd.DataFrame(data, index=idx)
    df.index.name = "Date"
    if multi:
        df.columns = pd.MultiIndex.from_product([df.columns, ["BTC-USD"]], names=["Price", "Ticker"])
    return df


@pytest.fixture
def capture(monkeypatch):
    calls = {}

    def install(frame=None, exc=None):
        def fake_download(*args, **kwargs):
            calls["args"], calls["kwargs"] = args, kwargs
            if exc is not None:
                raise exc
            return frame
        monkeypatch.setattr(yfinance, "download", fake_download)
        return calls
    return install


def test_yfinance_fetcher_satisfies_protocol():
    assert isinstance(YFinanceFetcher(), Fetcher)


def test_download_arguments(capture):
    calls = capture(_provider_frame())
    YFinanceFetcher().fetch("BTC-USD", date(2024, 1, 1), date(2024, 1, 5))
    kw = calls["kwargs"]
    assert calls["args"][0] == "BTC-USD" or kw.get("tickers") == "BTC-USD"
    assert kw["start"] == "2024-01-01"
    assert kw["end"] == "2024-01-06"          # end is exclusive upstream -> +1 day
    assert kw["interval"] == "1d"
    assert kw["auto_adjust"] is False
    assert kw["actions"] is False
    assert kw["progress"] is False
    assert kw["multi_level_index"] is False


@pytest.mark.parametrize("tz,multi", [(None, False), ("America/New_York", False), ("UTC", True)])
def test_columns_and_index_are_normalized(capture, tz, multi):
    capture(_provider_frame(tz=tz, multi=multi))
    df = YFinanceFetcher().fetch("BTC-USD", date(2024, 1, 1), date(2024, 1, 5))
    assert list(df.columns) == RAW_COLUMNS
    assert df.index.name == "date"
    assert df.index.tz is None
    assert (df.index == df.index.normalize()).all()
    assert df.index[0] == pd.Timestamp("2024-01-01")
    assert all(df[c].dtype == "float64" for c in RAW_COLUMNS)
    assert df["adj_close"].iloc[0] == pytest.approx(1.4)


def test_rows_outside_requested_range_are_dropped(capture):
    capture(_provider_frame())
    df = YFinanceFetcher().fetch("BTC-USD", date(2024, 1, 2), date(2024, 1, 3))
    assert list(df.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


@pytest.mark.parametrize("frame,exc", [(pd.DataFrame(), None), (None, None),
                                       (None, RuntimeError("rate limited"))])
def test_empty_or_failing_provider_raises(capture, frame, exc):
    capture(frame, exc)
    with pytest.raises(DataUnavailableError) as err:
        YFinanceFetcher().fetch("GC=F", date(2024, 1, 1), date(2024, 1, 5))
    msg = str(err.value)
    assert "GC=F" in msg and "2024-01-01" in msg and "2024-01-05" in msg
