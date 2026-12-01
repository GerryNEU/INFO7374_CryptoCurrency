"""Cleaning rules: FR-007, FR-008, FR-009, FR-009a, FR-011 (research.md R5, R6)."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.cleaning import clean_series
from tests.conftest import load_fixture, synthetic_ohlcv

SPIKE = pd.Timestamp("2023-03-01")
CRASH = pd.Timestamp("2023-04-01")


@pytest.fixture
def ccfg():
    return load_config().data.cleaning


@pytest.fixture
def btc():
    return load_fixture("btc_7d")


def test_output_columns_and_log_returns(btc, ccfg):
    df, rep = clean_series(btc, ccfg, ticker="BTC-USD")
    assert list(df.columns) == ["close", "close_raw", "open_raw", "log_return", "volume", "flag_jump",
                                "flag_corrected"]
    expected = np.log(df["close"]).diff()
    pd.testing.assert_series_equal(df["log_return"], expected, check_names=False)
    assert np.isnan(df["log_return"].iloc[0])
    assert rep.n_rows == len(df) == len(btc)


def test_missing_close_is_dropped_not_filled(ccfg):
    raw = synthetic_ohlcv(n=80, seed=3)
    gap = raw.index[40]
    raw.loc[gap, "close"] = np.nan
    df, rep = clean_series(raw, ccfg)
    assert gap not in df.index
    assert {"date": gap.date(), "reason": "missing_close"} in rep.dropped
    # the next return spans the gap instead of using a filled value
    nxt = raw.index[41]
    assert df.loc[nxt, "log_return"] == pytest.approx(np.log(raw.loc[nxt, "close"] / raw.loc[raw.index[39], "close"]))


def test_non_positive_close_keeps_price_but_voids_log_returns(ccfg):
    raw = load_fixture("cl_negative")
    df, rep = clean_series(raw, ccfg, ticker="CL=F")
    neg = pd.Timestamp("2020-04-20")
    nxt = df.index[df.index.get_loc(neg) + 1]
    assert df.loc[neg, "close"] == pytest.approx(-37.63)
    assert np.isnan(df.loc[neg, "log_return"]) and np.isnan(df.loc[nxt, "log_return"])
    reasons = {(e["date"], e["reason"]) for e in rep.unavailable["log_return"]}
    assert (neg.date(), "log_return_undefined") in reasons
    assert (nxt.date(), "log_return_undefined") in reasons
    # all other log returns are finite
    others = df["log_return"].drop([df.index[0], neg, nxt])
    assert others.notna().all()


def test_duplicate_dates_keep_last(ccfg):
    raw = synthetic_ohlcv(n=30, seed=4)
    dup = raw.iloc[[10]].copy()
    dup["close"] = 123.456
    raw = pd.concat([raw, dup])
    df, _ = clean_series(raw, ccfg)
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert df.loc[dup.index[0], "close"] == pytest.approx(123.456)


def test_unsorted_input_is_sorted(btc, ccfg):
    df, _ = clean_series(btc.iloc[::-1], ccfg)
    assert df.index.is_monotonic_increasing


def _with_permanent_jump(pos: int, n: int = 100) -> pd.DataFrame:
    raw = synthetic_ohlcv(n=n, seed=5, vol=0.01)
    raw.iloc[pos:, raw.columns.get_loc("close")] *= 0.6
    return raw


def test_jump_needs_min_periods_of_history(ccfg):
    early, _ = clean_series(_with_permanent_jump(10), ccfg)   # only 9 past returns
    late, _ = clean_series(_with_permanent_jump(50), ccfg)
    assert not early["flag_jump"].any()
    assert late["flag_jump"].sum() == 1 and late["flag_jump"].iloc[50]


def test_jump_threshold_uses_jump_k(ccfg):
    raw = _with_permanent_jump(50)
    assert clean_series(raw, ccfg)[0]["flag_jump"].any()
    assert not clean_series(raw, replace(ccfg, jump_k=1000.0))[0]["flag_jump"].any()


def test_spike_reversal_is_corrected(btc, ccfg):
    df, rep = clean_series(btc, ccfg, ticker="BTC-USD")
    prev = df.index[df.index.get_loc(SPIKE) - 1]
    assert df.loc[SPIKE, "close"] == pytest.approx(btc.loc[prev, "close"])
    assert df.loc[SPIKE, "close_raw"] == pytest.approx(btc.loc[SPIKE, "close"])
    assert df.loc[SPIKE, "flag_corrected"]
    assert not df.loc[SPIKE, "flag_jump"]
    assert df["flag_corrected"].sum() == 1
    [entry] = rep.corrected
    assert entry["date"] == SPIKE.date()
    assert entry["original_close"] == pytest.approx(btc.loc[SPIKE, "close"])
    assert entry["new_close"] == pytest.approx(btc.loc[prev, "close"])
    assert entry["rule"] == "spike_reversal"


def test_non_reverting_jump_is_flagged_and_kept(btc, ccfg):
    df, rep = clean_series(btc, ccfg)
    assert df.loc[CRASH, "flag_jump"]
    assert not df.loc[CRASH, "flag_corrected"]
    assert df.loc[CRASH, "close"] == pytest.approx(btc.loc[CRASH, "close"])
    assert [j["date"] for j in rep.jumps] == [CRASH.date()]
    assert rep.jumps[0]["threshold"] > 0


def test_raw_price_source_keeps_provider_close(btc, ccfg):
    df, rep = clean_series(btc, ccfg, price_source="raw")
    pd.testing.assert_series_equal(df["close"], df["close_raw"], check_names=False)
    pd.testing.assert_series_equal(df["close"], btc["close"], check_names=False)
    pd.testing.assert_series_equal(df["log_return"], np.log(btc["close"]).diff(), check_names=False)
    assert df.loc[SPIKE, "flag_corrected"]          # informational only
    assert rep.corrected[0]["rule"] == "spike_reversal_not_applied"
    assert rep.corrected[0]["new_close"] == pytest.approx(btc.loc[SPIKE, "close"])


def test_invalid_price_source(btc, ccfg):
    with pytest.raises(ValueError):
        clean_series(btc, ccfg, price_source="adjusted")


def test_last_bar_is_never_corrected(btc, ccfg):
    upto_spike = btc.loc[:SPIKE]
    df, rep = clean_series(upto_spike, ccfg)
    assert df.index[-1] == SPIKE
    assert df.loc[SPIKE, "flag_jump"] and not df.loc[SPIKE, "flag_corrected"]
    assert df.loc[SPIKE, "close"] == pytest.approx(btc.loc[SPIKE, "close"])
    assert rep.corrected == []


@pytest.mark.parametrize("t", ["2023-02-10", "2023-03-01", "2023-03-02", "2023-04-01", "2023-04-15"])
def test_no_look_ahead_beyond_one_bar(btc, ccfg, t):
    """Appending future rows never changes any bar at or before t-1."""
    t = pd.Timestamp(t)
    short, _ = clean_series(btc.loc[:t], ccfg)
    full, _ = clean_series(btc, ccfg)
    upto = short.index[:-1]                       # bars <= t-1
    pd.testing.assert_frame_equal(short.loc[upto], full.loc[upto])
