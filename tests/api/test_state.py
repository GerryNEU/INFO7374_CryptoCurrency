"""AppState stores and identifiers (spec 013, data-model.md Identifiers and Stores)."""

import threading
import time
from datetime import date

import pytest

from src.api.state import LRU, AppState, comparison_id, run_id
from src.app.backtesting import ComparisonRequest
from src.app.settings import load_app_settings
from tests.app.conftest import make_request


def test_run_id_is_stable_and_short():
    a, b = make_request(), make_request()
    assert run_id(a) == run_id(b)
    assert len(run_id(a)) == 16 and int(run_id(a), 16) >= 0


@pytest.mark.parametrize("field,value", [("ticker", "ETH-USD"), ("start", date(2024, 6, 2)),
                                         ("end", date(2026, 5, 30)), ("model", "garch"),
                                         ("target", "price"), ("horizon", 5), ("scheme", "walk_forward")])
def test_run_id_changes_with_every_field(field, value):
    assert run_id(make_request(**{field: value})) != run_id(make_request())


def test_run_id_follows_request_normalisation():
    # A classifier ignores the target (RunRequest forces "direction"), so both requests are the same run.
    assert run_id(make_request(model="rnn_dir", target="price")) == run_id(make_request(model="rnn_dir"))
    assert run_id(make_request(start="2024-06-01")) == run_id(make_request())


def test_comparison_id():
    c = ComparisonRequest("BTC-USD", date(2024, 6, 1), date(2026, 5, 31), "log_return", 1, "quick_split",
                          ("kalman", "garch"))
    same = ComparisonRequest("BTC-USD", date(2024, 6, 1), date(2026, 5, 31), "log_return", 1, "quick_split",
                             ("garch", "kalman"))      # models are put in registry order
    assert comparison_id(c) == comparison_id(same) and len(comparison_id(c)) == 16
    assert comparison_id(c) != run_id(make_request())


def test_lru_evicts_oldest():
    lru = LRU(2)
    lru.put("a", 1)
    lru.put("b", 2)
    assert lru.get("a") == 1           # a is now most recent
    lru.put("c", 3)
    assert "b" not in lru and "a" in lru and "c" in lru and len(lru) == 2
    with pytest.raises(ValueError):
        LRU(0)


def test_store_bounds_come_from_config(tmp_config_dir):
    tmp_config_dir.set("app.yaml", "api.cache.backtest_entries", 3)
    tmp_config_dir.set("app.yaml", "api.cache.data_entries", 2)
    s = AppState(load_app_settings())
    assert s.backtests.capacity == s.leaderboards.capacity == 3 and s.data.capacity == 2


def test_store_run_indexes_by_request(tmp_config_dir):
    class Fake:
        request = make_request()
    s = AppState(load_app_settings())
    rid = s.store_run(Fake())
    assert s.runs[rid] is not None and s.run_requests[make_request()] == rid
    assert s.runs_by_request() == {make_request(): s.runs[rid]}


def test_load_data_downloads_once_under_concurrency():
    s = AppState(load_app_settings())
    calls = []

    def loader(req, fetcher=None):
        calls.append(req)
        time.sleep(0.05)
        return ("frame", "quality")

    threads = [threading.Thread(target=s.load_data, args=("BTC-USD", date(2024, 1, 1), date(2024, 6, 1)),
                                kwargs={"loader": loader}) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert s.load_data("BTC-USD", date(2024, 1, 1), date(2024, 6, 1), loader=loader) == ("frame", "quality")
    assert len(calls) == 1
