"""Holdout lock (Constitution II; spec FR-018, FR-019, FR-019a)."""

from datetime import date, timedelta

import pandas as pd
import pytest

from src.config import load_config
from src.data.errors import HoldoutViolationError
from src.data.holdout import HoldoutPolicy
from tests.conftest import synthetic_ohlcv

CUTOFF = date(2026, 6, 1)


def _policy():
    return HoldoutPolicy(load_config().data.holdout)


def _frame():
    return synthetic_ohlcv(calendar="7d", start="2026-04-01", end="2026-07-31")


# ---- truncation core (T011) -------------------------------------------------------------

def test_dev_truncates_range_crossing_cutoff():
    df, truncated = _policy().apply(_frame(), "BTC-USD", date(2026, 4, 1), date(2026, 7, 31))
    assert truncated is True
    assert df.index.max() < pd.Timestamp(CUTOFF)
    assert df.index.max() == pd.Timestamp(CUTOFF - timedelta(days=1))


def test_dev_range_before_cutoff_is_untouched():
    frame = _frame().loc[:"2026-05-15"]
    df, truncated = _policy().apply(frame, "BTC-USD", date(2026, 4, 1), date(2026, 5, 15))
    assert truncated is False
    assert df.equals(frame)


@pytest.mark.parametrize("start", [CUTOFF, date(2026, 7, 1)])
def test_dev_range_entirely_in_holdout_raises(start):
    with pytest.raises(HoldoutViolationError):
        _policy().check_request("BTC-USD", start, date(2026, 8, 1))
    with pytest.raises(HoldoutViolationError):
        _policy().apply(_frame(), "BTC-USD", start, date(2026, 8, 1))


def test_fetch_end_is_clamped_in_dev_only(tmp_config_dir):
    p = _policy()
    assert p.fetch_end(date(2026, 11, 30)) == CUTOFF - timedelta(days=1)
    assert p.fetch_end(date(2026, 5, 1)) == date(2026, 5, 1)
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    assert _policy().fetch_end(date(2026, 11, 30)) == date(2026, 11, 30)


def test_policy_has_no_mode_override():
    import inspect
    params = inspect.signature(HoldoutPolicy).parameters
    assert list(params) == ["cfg"]


# ---- final_eval mode, access log, no mode override (T036) --------------------------------

import inspect
import json

from src.data.loader import load_series


def test_dev_load_up_to_today_stops_before_cutoff(fake_fetcher):
    df, rep = load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert df.index.max() < pd.Timestamp(CUTOFF)
    assert rep.truncated_by_holdout is True
    assert rep.actual_end < CUTOFF


def test_dev_load_inside_holdout_raises(fake_fetcher):
    with pytest.raises(HoldoutViolationError):
        load_series("GC=F", "2026-06-01", "2026-11-30", fetcher=fake_fetcher)
    assert fake_fetcher.calls == []


def test_final_eval_returns_holdout_and_logs_each_access(fake_fetcher, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    df, rep = load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert df.index.max() >= pd.Timestamp(CUTOFF)
    assert rep.truncated_by_holdout is False
    load_series("GC=F", "2026-06-01", "2026-07-31", fetcher=fake_fetcher)
    lines = tmp_config_dir.access_log.read_text().splitlines()
    assert len(lines) == 2
    entries = [json.loads(line) for line in lines]
    assert set(entries[0]) == {"ts", "ticker", "start", "end"}
    assert entries[0]["ticker"] == "GC=F" and entries[0]["end"] == "2026-11-30"
    assert entries[1]["start"] == "2026-06-01"


def test_final_eval_before_cutoff_is_not_logged(fake_fetcher, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    load_series("GC=F", "2025-01-01", "2025-12-31", fetcher=fake_fetcher)
    assert not tmp_config_dir.access_log.exists()


def test_dev_mode_never_writes_access_log(fake_fetcher, tmp_config_dir):
    load_series("GC=F", "2026-01-01", "2026-11-30", fetcher=fake_fetcher)
    assert not tmp_config_dir.access_log.exists()


def test_load_series_has_no_mode_parameter():
    assert "mode" not in inspect.signature(load_series).parameters
