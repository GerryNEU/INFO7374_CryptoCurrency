"""CSV/JSON exports round-trip (spec 007 FR-017, contracts/backtest_api.md)."""

from __future__ import annotations

import io
import json

import pandas as pd

from src.strategy import ledger_csv, run_backtest, summary_json
from src.strategy.export import summary_from_json
from src.strategy.settings import load_backtest_settings
from tests.strategy.conftest import random_prices


def _result():
    prices = random_prices(80, seed=4)
    f = pd.Series(0.01, index=prices.index[5:75])
    f.iloc[::3] = -0.01
    s = load_backtest_settings().with_overrides(min_days=2, fill="open_next")
    return run_backtest(f, prices, asset="BTC-USD", target="log_return", horizon=5, settings=s)


def test_ledger_csv_round_trip():
    res = _result()
    text = ledger_csv(res)
    assert text.splitlines()[0].startswith("date,")
    back = pd.read_csv(io.StringIO(text), parse_dates=["date"], index_col="date")
    pd.testing.assert_frame_equal(back, res.ledger, check_exact=True, check_freq=False,
                                  check_dtype=False)   # "%.17g" writes 1.0 as 1


def test_summary_json_round_trip_with_nulls():
    res = _result()
    text = summary_json(res)
    data = json.loads(text)
    assert set(data) == {"description", "summary"}
    assert data["description"]["asset"] == "BTC-USD"
    assert data["description"]["start"] == res.ledger.index[0].date().isoformat()
    assert "NaN" not in text
    back = summary_from_json(text)
    pd.testing.assert_frame_equal(back, res.summary, check_exact=True)


def test_class_run_exports_probabilities_and_description():
    from src.strategy.engine import run_class_backtest
    from tests.strategy.conftest import random_proba
    prices = random_prices(80, seed=7)
    p = random_proba(prices.index[5:75], seed=7)
    s = load_backtest_settings().with_overrides(min_days=2, min_confidence=0.4)
    res = run_class_backtest(p, prices, asset="BTC-USD", horizon=1, settings=s, meta={"band_k": 0.25})
    header = ledger_csv(res).splitlines()[0].split(",")
    assert header[-3:] == ["p_down", "p_flat", "p_up"]
    d = json.loads(summary_json(res))["description"]
    assert (d["signal_source"], d["min_confidence"], d["dead_band_used"], d["band_k"], d["target"]) == \
        ("class", 0.4, False, 0.25, "direction")
