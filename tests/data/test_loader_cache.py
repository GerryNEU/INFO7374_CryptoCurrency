"""Loader + cache integration (US2; SC-002; FR-005, FR-006, FR-018)."""

import statistics
import time
from datetime import date

import pandas as pd
import pytest

from src.data.errors import DataUnavailableError
from src.data.loader import load_series
from tests.conftest import FakeFetcher, synthetic_ohlcv

CUTOFF = date(2026, 6, 1)


def test_repeat_and_subrange_requests_are_served_from_cache(fake_fetcher):
    a, _ = load_series("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert len(fake_fetcher.calls) == 1
    b, _ = load_series("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    c, _ = load_series("BTC-USD", "2023-02-01", "2023-02-28", fetcher=fake_fetcher)
    assert len(fake_fetcher.calls) == 1
    pd.testing.assert_frame_equal(a, b)
    assert c.index[0] == pd.Timestamp("2023-02-01") and c.index[-1] == pd.Timestamp("2023-02-28")


def test_wider_range_fetches_only_the_missing_tail(fake_fetcher):
    load_series("GC=F", "2023-01-01", "2023-06-30", fetcher=fake_fetcher)
    load_series("GC=F", "2023-01-01", "2023-12-31", fetcher=fake_fetcher)
    assert fake_fetcher.calls == [("GC=F", date(2023, 1, 1), date(2023, 6, 30)),
                                  ("GC=F", date(2023, 7, 1), date(2023, 12, 31))]


def test_refresh_refetches_the_full_range(fake_fetcher):
    load_series("GC=F", "2023-01-01", "2023-06-30", fetcher=fake_fetcher)
    load_series("GC=F", "2023-01-01", "2023-06-30", refresh=True, fetcher=fake_fetcher)
    assert fake_fetcher.calls[-1] == ("GC=F", date(2023, 1, 1), date(2023, 6, 30))
    assert len(fake_fetcher.calls) == 2


def test_failed_fetch_leaves_cache_untouched(fake_fetcher, tmp_config_dir):
    load_series("GC=F", "2023-01-01", "2023-06-30", fetcher=fake_fetcher)
    parquet = tmp_config_dir.cache_dir / "GC_F.parquet"
    meta = tmp_config_dir.cache_dir / "GC_F.meta.json"
    before = parquet.read_bytes(), meta.read_text()
    fake_fetcher.fail.add("GC=F")
    with pytest.warns(UserWarning, match="GC=F"):
        df, rep = load_series("GC=F", "2023-01-01", "2023-12-31", fetcher=fake_fetcher)
    assert df.index.max() <= pd.Timestamp("2023-06-30")          # cached part still served
    assert rep.unavailable["download"][0]["start"] == date(2023, 7, 1)
    assert (parquet.read_bytes(), meta.read_text()) == before


def test_no_cache_and_failed_fetch_raises(fake_fetcher):
    fake_fetcher.fail.add("GC=F")
    with pytest.raises(DataUnavailableError, match="GC=F"):
        load_series("GC=F", "2023-01-01", "2023-06-30", fetcher=fake_fetcher)


def test_dev_mode_never_downloads_holdout(fake_fetcher):
    df, rep = load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert all(end < CUTOFF for _, _, end in fake_fetcher.calls)
    assert df.index.max() < pd.Timestamp(CUTOFF)
    assert rep.truncated_by_holdout is True


def test_switching_to_final_eval_fetches_only_the_holdout_tail(fake_fetcher, tmp_config_dir):
    load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    n = len(fake_fetcher.calls)
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    df, rep = load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert fake_fetcher.calls[n:] == [("GC=F", CUTOFF, date(2026, 11, 30))]
    assert df.index.max() >= pd.Timestamp(CUTOFF)
    assert rep.truncated_by_holdout is False


def test_cached_load_is_fast():
    big = synthetic_ohlcv(calendar="7d", start="2011-01-01", end="2026-02-28", seed=9)
    assert len(big) > 5_500
    fetcher = FakeFetcher({"BTC-USD": big})
    load_series("BTC-USD", "2011-01-01", "2026-02-28", fetcher=fetcher)
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        load_series("BTC-USD", "2011-01-01", "2026-02-28", fetcher=fetcher)
        timings.append(time.perf_counter() - t0)
    assert len(fetcher.calls) == 1
    assert statistics.median(timings) < 1.0, timings
