"""Raw Parquet cache (research.md R2; data-model.md Raw Price Record)."""

import json
import os
from datetime import date

import pandas as pd
import pytest

from src.data import _cache
from src.data._cache import RawCache, slug
from tests.conftest import synthetic_ohlcv


@pytest.mark.parametrize("ticker,expected", [
    ("EURUSD=X", "EURUSD_X"), ("^GSPC", "GSPC"), ("^VIX", "VIX"), ("BTC-USD", "BTC_USD"),
    ("GC=F", "GC_F"), ("DX-Y.NYB", "DX_Y_NYB"),
])
def test_slug(ticker, expected):
    assert slug(ticker) == expected


@pytest.fixture
def cache(tmp_path):
    return RawCache(tmp_path / "raw")


def _frame(start, end):
    return synthetic_ohlcv(calendar="7d", start=start, end=end, seed=1)


def test_write_then_read_roundtrip(cache):
    df = _frame("2023-01-01", "2023-03-31")
    cache.merge_and_write("BTC-USD", df, date(2023, 1, 1), date(2023, 3, 31))
    assert (cache.dir / "BTC_USD.parquet").is_file()
    assert (cache.dir / "BTC_USD.meta.json").is_file()
    got, meta = cache.read("BTC-USD")
    pd.testing.assert_frame_equal(got, df, check_freq=False)
    assert set(meta) == {"ticker", "covered_start", "covered_end", "fetched_at", "yfinance_version"}
    assert meta["ticker"] == "BTC-USD"
    assert meta["covered_start"] == date(2023, 1, 1) and meta["covered_end"] == date(2023, 3, 31)
    raw_meta = json.loads((cache.dir / "BTC_USD.meta.json").read_text())
    assert raw_meta["covered_start"] == "2023-01-01" and raw_meta["fetched_at"].endswith("+00:00")


def test_read_missing_returns_none(cache):
    assert cache.read("GC=F") is None


META = {"covered_start": date(2023, 2, 1), "covered_end": date(2023, 2, 28)}


@pytest.mark.parametrize("start,end,expected", [
    (date(2023, 2, 5), date(2023, 2, 20), []),                                            # none
    (date(2023, 1, 1), date(2023, 2, 10), [(date(2023, 1, 1), date(2023, 1, 31))]),        # head
    (date(2023, 2, 10), date(2023, 3, 15), [(date(2023, 3, 1), date(2023, 3, 15))]),       # tail
    (date(2023, 1, 1), date(2023, 3, 15), [(date(2023, 1, 1), date(2023, 1, 31)),
                                           (date(2023, 3, 1), date(2023, 3, 15))]),        # both
    (date(2023, 4, 1), date(2023, 4, 30), [(date(2023, 3, 1), date(2023, 4, 30))]),        # disjoint: fill gap
])
def test_missing_intervals(start, end, expected):
    assert RawCache.missing_intervals(META, start, end) == expected


def test_missing_intervals_without_cache():
    assert RawCache.missing_intervals(None, date(2023, 1, 1), date(2023, 1, 5)) == [
        (date(2023, 1, 1), date(2023, 1, 5))]


def test_merge_newer_rows_win_and_coverage_extends(cache):
    first = _frame("2023-01-01", "2023-01-31")
    cache.merge_and_write("BTC-USD", first, date(2023, 1, 1), date(2023, 1, 31))
    second = _frame("2023-01-31", "2023-02-28")
    second.loc["2023-01-31", "close"] = 999.0
    cache.merge_and_write("BTC-USD", second, date(2023, 1, 31), date(2023, 2, 28))
    got, meta = cache.read("BTC-USD")
    assert got.loc["2023-01-31", "close"] == 999.0
    assert got.index.is_unique and got.index.is_monotonic_increasing
    assert len(got) == 59
    assert (meta["covered_start"], meta["covered_end"]) == (date(2023, 1, 1), date(2023, 2, 28))


def test_failed_write_leaves_previous_files_intact(cache, monkeypatch):
    cache.merge_and_write("BTC-USD", _frame("2023-01-01", "2023-01-31"), date(2023, 1, 1), date(2023, 1, 31))
    before = (cache.dir / "BTC_USD.parquet").read_bytes(), (cache.dir / "BTC_USD.meta.json").read_text()

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(_cache.os, "replace", boom)
    with pytest.raises(OSError):
        cache.merge_and_write("BTC-USD", _frame("2023-02-01", "2023-02-28"), date(2023, 2, 1), date(2023, 2, 28))
    after = (cache.dir / "BTC_USD.parquet").read_bytes(), (cache.dir / "BTC_USD.meta.json").read_text()
    assert before == after
    assert sorted(p.name for p in cache.dir.iterdir()) == ["BTC_USD.meta.json", "BTC_USD.parquet"]


def test_rows_on_or_after_today_are_never_written(cache, monkeypatch):
    monkeypatch.setattr(_cache, "_utc_today", lambda: date(2023, 1, 20))
    cache.merge_and_write("BTC-USD", _frame("2023-01-01", "2023-01-31"), date(2023, 1, 1), date(2023, 1, 31))
    got, meta = cache.read("BTC-USD")
    assert got.index.max() == pd.Timestamp("2023-01-19")
    assert meta["covered_end"] == date(2023, 1, 19)


def test_invalidate(cache):
    cache.merge_and_write("BTC-USD", _frame("2023-01-01", "2023-01-31"), date(2023, 1, 1), date(2023, 1, 31))
    cache.invalidate("BTC-USD")
    assert cache.read("BTC-USD") is None
    cache.invalidate("BTC-USD")   # idempotent
