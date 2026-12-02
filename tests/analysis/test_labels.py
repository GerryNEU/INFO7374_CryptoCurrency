"""FR-008 label line (spec 009 T011)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.labels import SOURCES, RunLabel, costs_text
from src.strategy.settings import load_backtest_settings
from src.validation.results import RunDescription


def test_full_label():
    label = RunLabel("BTC-USD", "2018-01-01", "2026-05-31", "walk-forward", target="price", horizon=1,
                     scheme="expanding", costs="0.1% per side, gross and net")
    text = label.render()
    for part in ("BTC-USD", "2018-01-01..2026-05-31", "price h=1", "expanding", "walk-forward",
                 "0.1% per side"):
        assert part in text
    assert "\n" not in text


def test_descriptive_label_has_no_target_and_no_trading():
    text = RunLabel("BTC-USD", "2014-09-17", "2026-05-31", "descriptive").render()
    assert "h=" not in text
    assert "no trading" in text


@pytest.mark.parametrize("source", SOURCES)
def test_every_source_is_accepted(source):
    RunLabel("BTC-USD", "2020-01-01", "2020-02-01", source)


def test_bad_source_rejected():
    with pytest.raises(ValueError):
        RunLabel("BTC-USD", "2020-01-01", "2020-02-01", "holdout-ish")


def test_from_description_and_costs_text():
    d = RunDescription(asset="BTC-USD", model="garch", start=pd.Timestamp("2026-06-01"),
                       end=pd.Timestamp("2026-09-30"), target="log_return", horizon=5,
                       fold_spec={"scheme": "expanding"}, n_folds=1, seed=42, evaluation="final_holdout")
    costs = costs_text(load_backtest_settings())
    assert costs == "0.1% per side, gross and net"
    text = RunLabel.from_description(d, costs=costs).render()
    assert "final holdout" in text and "log_return h=5" in text and "2026-06-01..2026-09-30" in text
