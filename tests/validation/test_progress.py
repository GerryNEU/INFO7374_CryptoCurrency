"""Fold progress callback on walk_forward / compare_models (spec 006, contracts/validation_progress.md)."""

import pandas as pd
import pytest

from src.models.naive import NaiveForecaster
from src.validation import FoldProgress, compare_models, walk_forward
from src.validation.compare import BASELINE_LABEL
from tests.validation._helpers import SigmaForecaster, series

FOLDS = {"train_size": 100, "test_size": 20}


@pytest.fixture
def df():
    return series(250)


def test_walk_forward_reports_each_fold(df):
    seen: list[FoldProgress] = []
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", on_fold=seen.append, **FOLDS)
    n = len(res.plan.folds)
    assert n > 1
    assert [p.done for p in seen] == list(range(1, n + 1))
    assert {p.total for p in seen} == {n}
    assert [p.fold for p in seen] == [f.number for f in res.plan.folds]
    assert {p.label for p in seen} == {"naive"}


def test_results_identical_with_and_without_callback(df):
    a = walk_forward(SigmaForecaster("price", 2), df, asset="SYN", **FOLDS)
    b = walk_forward(SigmaForecaster("price", 2), df, asset="SYN", on_fold=lambda p: None, **FOLDS)
    pd.testing.assert_frame_equal(a.records, b.records)
    pd.testing.assert_frame_equal(a.fold_metrics, b.fold_metrics)
    pd.testing.assert_series_equal(a.aggregate, b.aggregate)
    assert a.description == b.description


def test_compare_models_counts_across_models_baseline_last(df):
    seen: list[FoldProgress] = []
    cmp_ = compare_models({"m1": SigmaForecaster("log_return", 1), "m2": NaiveForecaster("log_return", 1)},
                          df, asset="SYN", on_fold=seen.append, **FOLDS)
    n = len(cmp_.plan.folds)
    assert {p.total for p in seen} == {3 * n}
    assert [p.done for p in seen] == list(range(1, 3 * n + 1))
    labels = [p.label for p in seen]
    assert labels[:n] == ["m1"] * n and labels[-n:] == [BASELINE_LABEL] * n


def test_compare_models_identical_with_and_without_callback(df):
    a = compare_models({"m": SigmaForecaster("price", 1)}, df, asset="SYN", **FOLDS)
    b = compare_models({"m": SigmaForecaster("price", 1)}, df, asset="SYN", on_fold=lambda p: None, **FOLDS)
    pd.testing.assert_frame_equal(a.table, b.table)
    for label in a.results:
        pd.testing.assert_frame_equal(a.results[label].records, b.results[label].records)


class _Stop(Exception):
    pass


def test_callback_exception_propagates(df):
    calls = []

    def cb(p: FoldProgress) -> None:
        calls.append(p)
        if p.done == 2:
            raise _Stop

    with pytest.raises(_Stop):
        compare_models({"m": NaiveForecaster("log_return", 1)}, df, asset="SYN", on_fold=cb, **FOLDS)
    assert len(calls) == 2
