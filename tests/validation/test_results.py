from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from src.models.naive import NaiveForecaster
from src.validation.results import ComparisonResult, RunDescription
from src.validation.runner import walk_forward
from tests.validation._helpers import series

FR016 = {"asset", "model", "start", "end", "target", "horizon", "fold_spec", "n_folds", "seed",
         "evaluation"}


def _desc(**kw):
    base = dict(asset="BTC-USD", model="naive", start=pd.Timestamp("2016-01-01"),
                end=pd.Timestamp("2026-05-31"), target="log_return", horizon=1,
                fold_spec={"scheme": "expanding", "train_size": 365, "test_size": 30, "step": 30,
                           "purge_gap": 1, "horizon": 1, "min_last_test": 15, "max_folds": 500},
                n_folds=110, seed=42, evaluation="walk_forward")
    base.update(kw)
    return RunDescription(**base)


def test_run_description_frozen():
    with pytest.raises(FrozenInstanceError):
        _desc().asset = "X"


def test_results_frozen():
    res = walk_forward(NaiveForecaster("log_return", 1), series(250), asset="SYN",
                       train_size=100, test_size=20)
    with pytest.raises(FrozenInstanceError):
        res.records = None
    cmp = ComparisonResult(table=pd.DataFrame(), results={}, plan=res.plan, baseline_label="b")
    with pytest.raises(FrozenInstanceError):
        cmp.baseline_label = "c"


def test_to_dict_has_every_fr016_field():
    d = _desc().to_dict()
    assert FR016 <= set(d)
    assert d["start"] == "2016-01-01" and d["end"] == "2026-05-31"
    assert d["dropped_last"] is None


def test_str_is_one_line_summary():
    s = str(_desc())
    assert "\n" not in s
    for part in ("BTC-USD", "log_return", "h=1", "expanding", "110 folds", "walk_forward"):
        assert part in s
    assert "dropped" not in s


def test_str_mentions_dropped_window():
    assert "dropped last test window 2026-05-20..2026-05-31" in str(
        _desc(dropped_last="2026-05-20..2026-05-31"))
