"""Sign-only vs vol-targeted sizing on the saved development grid (spec 012, issue #23)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.comparison import backtest_leaderboard, run_grid, save_grid
from src.analysis.errors import AnalysisModeError
from src.analysis.manifest import current_settings
from src.analysis.settings import load_analysis_settings
from src.analysis.sizing import TABLE_NAME, save_sizing_outputs, sizing_table
from src.strategy.settings import SIZING_KEYS
from tests.analysis._helpers import set_mode


@pytest.fixture
def saved(tiny, fetcher):
    run = run_grid(load_analysis_settings(), fetcher=fetcher)
    save_grid(run)
    return run


@pytest.fixture
def table(saved, fetcher):
    t, failed = sizing_table(load_analysis_settings(), fetcher=fetcher)
    assert failed == {}
    return t


def test_sign_rows_reproduce_the_grid_backtests(saved, table):
    board = backtest_leaderboard(saved, "net").set_index(["model", "target", "horizon"])
    sign = table[(table["sizing"] == "sign") & (table["basis"] == "net")]
    for _, row in sign.iterrows():
        key = ("naive (baseline)" if row["model"] == "naive" else row["model"], row["target"], row["horizon"])
        assert row["total_return"] == pytest.approx(board.loc[key, "total_return"])


def test_variants_and_benchmarks(table):
    garch = table[(table["model"] == "garch") & (table["basis"] == "net")]
    assert set(zip(garch["sizing"], garch["vol_source"])) == {("sign", ""), ("vol_target", "ewma"),
                                                              ("vol_target", "forecast")}
    bh = table[table["model"] == "buy_and_hold"]
    assert set(zip(bh["sizing"], bh["vol_source"])) == {("sign", ""), ("vol_target", "ewma")}
    sized = table[table["sizing"] == "vol_target"]
    assert (sized["mean_abs_exposure"] <= 1.0 + 1e-12).all()
    assert set(table["basis"]) == {"net", "gross"}


def test_outputs(table, tiny):
    paths = save_sizing_outputs(load_analysis_settings(), table)
    names = {p.name for p in paths}
    assert {f"{TABLE_NAME}.md", f"{TABLE_NAME}_btc_h1.md"} <= names
    md = next(p for p in paths if p.name == f"{TABLE_NAME}.md").read_text()
    assert "vol target 0.2, cap 1" in md.splitlines()[0]


def test_refuses_outside_dev_mode(saved, tiny, fetcher):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        sizing_table(load_analysis_settings(), fetcher=fetcher)


def test_sign_sizing_keeps_the_frozen_fingerprint(tiny):
    """Sizing keys enter the manifest only when they change the backtest (sizing: vol_target)."""
    block = current_settings(load_analysis_settings())
    assert not set(SIZING_KEYS) & set(block["backtest"])
    tiny.set("backtest.yaml", "sizing", "vol_target")
    block = current_settings(load_analysis_settings())
    assert set(SIZING_KEYS) <= set(block["backtest"])


def test_ewma_settings_enter_the_fingerprint_under_ewma_sizing(tiny):
    from src.analysis.manifest import fingerprint
    tiny.set("backtest.yaml", "sizing", "vol_target")
    tiny.set("backtest.yaml", "vol_source", "ewma")
    block = current_settings(load_analysis_settings())
    assert block["backtest"]["vol_ewma"] == {"ewma_lambda": 0.94, "ewma_init_obs": 20}
    before = fingerprint(block)
    tiny.set("volatility.yaml", "baselines.ewma_lambda", 0.5)
    assert fingerprint(current_settings(load_analysis_settings())) != before
    tiny.set("backtest.yaml", "vol_source", "forecast")
    assert "vol_ewma" not in current_settings(load_analysis_settings())["backtest"]


def test_replay_uses_the_saved_grid_history(saved, table, tiny, fetcher):
    """Changing comparison_start after the grid was saved must not change the replay."""
    from tests.analysis._helpers import write_analysis
    write_analysis(tiny, comparison_start="2025-03-01")
    again, failed = sizing_table(load_analysis_settings(), fetcher=fetcher)
    assert failed == {}
    pd.testing.assert_frame_equal(again, table)
