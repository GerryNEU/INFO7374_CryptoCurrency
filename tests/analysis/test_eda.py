"""EDA loading and report tables (spec 009 T016)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.analysis.eda import eda_report, load_eda_series, rolling_volatility
from src.analysis.settings import load_analysis_settings
from src.data.errors import DataUnavailableError
from tests.analysis._helpers import CUTOFF


@pytest.fixture
def data(tiny, fetcher):
    return load_eda_series(load_analysis_settings(), fetcher=fetcher)


def test_load_eda_series(data):
    assert list(data.frame.columns) == ["close", "log_return"]
    assert data.frame.index.max() < pd.Timestamp(CUTOFF)
    assert data.frame.index.min() >= pd.Timestamp("2024-01-01")
    assert data.end == pd.Timestamp("2026-05-31")
    assert isinstance(data.n_corrected, int)
    assert data.price_source == "corrected"


def test_eda_report_tables(data):
    out = eda_report(data)
    assert set(out) == {"summary", "stationarity", "ljung_box", "arch_lm"}
    for table in out.values():
        assert isinstance(table, pd.DataFrame) and len(table)
    lb = out["ljung_box"]
    sq = lb[lb["test"] == "ljung_box_sq"]
    assert len(sq) == len(data.settings.ljung_box_lags)
    assert sq["reject"].all()                  # synthetic GARCH returns → ARCH effects
    assert out["arch_lm"]["verdict"].iloc[0] == "ARCH effects"


def test_rolling_volatility(data):
    s = data.settings
    vol = rolling_volatility(data.frame, s, asset=data.asset)
    w = s.rolling_vol_window
    assert vol.iloc[: w - 1].isna().all()
    assert vol.notna().sum() > 0
    expected = data.frame["log_return"].iloc[-w:].std() * 365 ** 0.5
    assert vol.iloc[-1] == pytest.approx(expected)


def test_offline_failure_names_ticker_and_range(tiny, fetcher):
    fetcher.fail.add("BTC-USD")
    with pytest.raises(DataUnavailableError) as exc:
        load_eda_series(load_analysis_settings(), fetcher=fetcher)
    msg = str(exc.value)
    assert "BTC-USD" in msg
    assert "2024-01-01" in msg and "2026-05-31" in msg


def test_partial_cache_then_offline_names_missing_range(tiny, fetcher, tmp_config_dir):
    from src.data.loader import load_series
    load_series("BTC-USD", date(2025, 1, 1), date(2026, 5, 31), fetcher=fetcher)   # fill the cache
    fetcher.fail.add("BTC-USD")
    with pytest.raises(DataUnavailableError) as exc, pytest.warns(UserWarning, match="cached data only"):
        load_eda_series(load_analysis_settings(), fetcher=fetcher)
    assert "2024-01-01..2024-12-31" in str(exc.value)
