"""build_panel end to end (US3; FR-012..FR-018, FR-019a)."""

import inspect
from datetime import date

import pandas as pd
import pytest

from src.data.loader import build_panel, load_series

CUTOFF = date(2026, 6, 1)
FACTOR_COLS = [f"{k}{s}" for k in ("dxy", "vix", "spx", "eth") for s in ("", "__filled", "__unavailable")]


def test_btc_panel_shape_and_columns(fake_fetcher):
    panel, rep = build_panel("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    series, _ = load_series("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert panel.index.equals(series.index)                                   # FR-013
    for col in FACTOR_COLS + ["vol_20", "vol_60", "volume", "log_volume", "close", "log_return"]:
        assert col in panel.columns, col
    for d in ["2023-03-04", "2023-03-05", "2023-03-06"]:                     # Sat, Sun, Mon
        assert panel.loc[d, "spx"] == pytest.approx(panel.loc["2023-03-04", "spx"])
    assert panel.loc["2023-03-05", "spx__filled"] and not panel.loc["2023-03-04", "spx__filled"]


def test_fx_panel_has_no_weekends_and_no_volume(fake_fetcher):
    panel, rep = build_panel("EURUSD=X", "2023-01-02", "2023-04-28", fetcher=fake_fetcher)
    assert (panel.index.day_of_week < 5).all()
    assert "volume" not in panel.columns and "log_volume" not in panel.columns
    assert rep.unavailable["volume"] == "all"


def test_factor_subset_and_unknown_key(fake_fetcher):
    panel, _ = build_panel("BTC-USD", "2023-01-01", "2023-04-30", factors=["spx"], fetcher=fake_fetcher)
    assert "spx" in panel.columns and "dxy" not in panel.columns and "eth" not in panel.columns
    with pytest.raises(ValueError, match="gold"):
        build_panel("BTC-USD", "2023-01-01", "2023-04-30", factors=["gold"], fetcher=fake_fetcher)


def test_report_lists_fills_and_unavailable_with_reasons(fake_fetcher):
    _, rep = build_panel("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert date(2023, 3, 5) in rep.filled["spx"]
    reasons = {e["reason"] for e in rep.unavailable["dxy"]}
    assert reasons == {"gap_exceeds_ffill_limit"}
    eth = rep.unavailable["eth"]
    assert eth[0]["date"] == date(2023, 1, 1) and eth[0]["reason"] == "factor_not_started"


def test_price_source_propagates(fake_fetcher):
    panel, _ = build_panel("BTC-USD", "2023-01-01", "2023-04-30", price_source="raw", fetcher=fake_fetcher)
    pd.testing.assert_series_equal(panel["close"], panel["close_raw"], check_names=False)


def test_build_panel_has_no_mode_parameter():
    assert "mode" not in inspect.signature(build_panel).parameters


def test_dev_mode_truncates_factor_sources(fake_fetcher):
    panel, rep = build_panel("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert all(end < CUTOFF for _, _, end in fake_fetcher.calls)
    assert {t for t, _, _ in fake_fetcher.calls} == {"GC=F", "DX-Y.NYB", "^VIX", "^GSPC", "ETH-USD"}
    assert panel.index.max() < pd.Timestamp(CUTOFF)
    assert rep.truncated_by_holdout


def test_short_range_warns_about_rolling_windows(fake_fetcher):
    with pytest.warns(UserWarning, match="vol_60"):
        panel, rep = build_panel("BTC-USD", "2023-01-01", "2023-01-31", fetcher=fake_fetcher)
    assert panel["vol_60"].isna().all()
    assert rep.unavailable["vol_60"] == "all"
    assert panel["vol_20"].notna().any() and "vol_20" not in rep.unavailable


def test_failed_factor_download_marks_factor_unavailable(fake_fetcher):
    fake_fetcher.fail.add("^VIX")
    panel, rep = build_panel("BTC-USD", "2023-01-01", "2023-04-30", fetcher=fake_fetcher)
    assert panel["vix__unavailable"].all() and panel["vix"].isna().all()
    assert rep.unavailable["vix"][0]["reason"] == "factor_download_failed"
