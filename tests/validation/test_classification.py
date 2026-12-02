"""Walk-forward evaluation of direction classifiers (spec 010 FR-011–FR-014; research R5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.direction import LSTMDirectionClassifier, direction_labels
from src.validation import make_fold_spec, make_folds, walk_forward
from src.validation.classification import ClassificationResult, walk_forward_classifier
from src.validation.errors import WalkForwardError
from tests.models.conftest import TINY_DIR
from tests.validation._direction_stubs import MomentumStub
from src.models.naive import NaiveForecaster
from tests.validation._helpers import series

FOLDS = dict(train_size=200, test_size=30)


@pytest.fixture
def df():
    return series(320, seed=4)


def _run(model, df, **kw):
    return walk_forward_classifier(model, df, asset="BTC-USD", **{**FOLDS, **kw})


def test_same_folds_and_rows_as_forecaster_walk_forward(df):
    plan = make_folds(df.index, make_fold_spec(5, **FOLDS))
    res = walk_forward_classifier(MomentumStub(5), df, asset="BTC-USD", plan=plan)
    ref = walk_forward(NaiveForecaster("log_return", 5), df, asset="BTC-USD", plan=plan)
    assert isinstance(res, ClassificationResult)
    assert res.records.index.equals(ref.records.index)
    np.testing.assert_array_equal(res.records["fold"], ref.records["fold"])
    for f in plan.folds:   # a fold's own purge rows never appear among that fold's records
        own = set(res.records.index[res.records["fold"] == f.number])
        assert not {df.index[i] for i in f.purge} & own
    assert res.plan is plan


def test_schema_and_description(df):
    res = _run(MomentumStub(1), df)
    assert list(res.records.columns) == ["fold", "move", "band", "y_true", "p_down", "p_flat", "p_up",
                                         "y_class", "base_majority", "base_persistence", "scored"]
    assert res.records.index.name == "date"
    for col in ("accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share", "band",
                "collapsed", "n_train_down", "n_train_flat", "n_train_up", "n_test_down",
                "n_test_flat", "n_test_up"):
        assert col in res.fold_metrics.columns, col
    for key in ("n_test", "n_scored", "n_unscored", "accuracy", "bal_acc", "macro_f1", "log_loss",
                "dir_acc", "n_dir_excluded", "flat_share", "collapsed", "n_test_down"):
        assert key in res.aggregate.index, key
    assert list(res.baselines.index) == ["majority", "persistence"]
    assert res.confusion.shape == (3, 3)
    assert list(res.confusion.index) == [-1, 0, 1] and list(res.confusion.columns) == [-1, 0, 1]
    assert int(res.confusion.to_numpy().sum()) == int(res.aggregate["n_scored"])
    d = res.description
    assert (d.target, d.horizon, d.evaluation, d.asset) == ("direction", 1, "walk_forward", "BTC-USD")
    assert "direction h=1" in str(d)
    assert res.band_k == 0.25
    assert list(res.bands.index) == list(range(len(res.plan.folds)))


def test_labels_use_each_folds_own_band():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, 0.005, 230), rng.normal(0, 0.05, 200)])
    from tests.models._direction_sim import _frame
    frame = _frame(r)
    res = walk_forward_classifier(MomentumStub(1), frame, asset="BTC-USD", train_size=200, test_size=30)
    assert res.bands.iloc[-1] > 2 * res.bands.iloc[0]
    for fold, band in res.bands.items():
        rec = res.records[res.records["fold"] == fold]
        assert (rec["band"] == band).all()
        np.testing.assert_array_equal(rec["y_true"], direction_labels(rec["move"].to_numpy(), band))


def test_move_and_persistence_by_hand(df):
    h = 5
    res = _run(MomentumStub(h), df)
    lc = np.log(df["close"].to_numpy())
    pos = df.index.get_indexer(res.records.index)
    np.testing.assert_allclose(res.records["move"], lc[pos] - lc[pos - h], atol=1e-12)
    prev = lc[pos - h] - lc[pos - 2 * h]
    folds = res.records["fold"].to_numpy()
    for f, b in res.bands.items():
        np.testing.assert_array_equal(res.records["base_persistence"].to_numpy()[folds == f],
                                      direction_labels(prev[folds == f], b))


def test_majority_uses_training_labels_only(df):
    base = _run(MomentumStub(1), df)
    changed = df.copy()
    first_fold = base.plan.folds[0]
    changed.iloc[first_fold.train.stop:, :] = changed.iloc[first_fold.train.stop:, :] * 1.7
    changed["log_return"] = np.log(changed["close"]).diff()
    again = _run(MomentumStub(1), changed)
    f0 = base.records["fold"] == 0
    np.testing.assert_array_equal(base.records.loc[f0, "base_majority"], again.records.loc[f0, "base_majority"])
    assert set(np.unique(base.records["base_majority"])) <= {-1, 0, 1}


def test_class_counts_per_fold(df):
    res = _run(LSTMDirectionClassifier(1, **TINY_DIR), df)
    for fold in res.fold_metrics.index:
        model = LSTMDirectionClassifier(1, **TINY_DIR).fit(df.iloc[res.plan.folds[fold].train])
        got = tuple(int(res.fold_metrics.loc[fold, f"n_train_{k}"]) for k in ("down", "flat", "up"))
        assert got == model.summary.class_counts_fit
        rec = res.records[(res.records["fold"] == fold) & res.records["scored"]]
        assert int(res.fold_metrics.loc[fold, "n_test_up"]) == int((rec["y_true"] == 1).sum())


def test_collapse_flag(df):
    assert bool(_run(MomentumStub(1, mode="constant"), df).aggregate["collapsed"])
    assert not bool(_run(MomentumStub(1), df).aggregate["collapsed"])


def test_baselines_scored_on_same_rows(df):
    res = _run(MomentumStub(1), df)
    assert (res.baselines["n_scored"] == res.aggregate["n_scored"]).all()
    assert res.baselines.loc["majority", "bal_acc"] <= 0.5 + 1e-12


def test_plan_errors(df):
    plan = make_folds(df.index, make_fold_spec(1, **FOLDS))
    with pytest.raises(ValueError, match="either"):
        walk_forward_classifier(MomentumStub(1), df, asset="BTC-USD", plan=plan, test_size=10)
    with pytest.raises(ValueError, match="rows"):
        walk_forward_classifier(MomentumStub(1), df.iloc[:-5], asset="BTC-USD", plan=plan)
    with pytest.raises(ValueError, match="purge_gap"):
        walk_forward_classifier(MomentumStub(5), df, asset="BTC-USD", plan=plan)
    fitted = MomentumStub(1).fit(df)
    with pytest.raises(ValueError, match="unfitted"):
        walk_forward_classifier(fitted, df, asset="BTC-USD", **FOLDS)


def test_errors_are_wrapped_and_progress_reported(df):
    with pytest.raises(WalkForwardError, match=r"momentum_dir: fit failed in fold 0"):
        _run(MomentumStub(1, mode="fail_fit"), df)
    seen = []
    res = _run(MomentumStub(1), df, on_fold=seen.append)
    assert [p.done for p in seen] == list(range(1, len(res.plan.folds) + 1))
    assert all(p.total == len(res.plan.folds) for p in seen)


def test_seeded_runs_are_identical(df):
    a = _run(LSTMDirectionClassifier(5, **TINY_DIR), df)
    b = _run(LSTMDirectionClassifier(5, **TINY_DIR), df)
    pd.testing.assert_frame_equal(a.records, b.records)


def test_non_positive_close_is_unscored_and_counted():
    """Spec 010 edge case (CL=F, April 2020): an undefined return gives no label for any h-step move
    that spans it; those days are unscored and counted, and inputs follow 005 (missing -> train mean)."""
    from tests.conftest import load_fixture
    raw = load_fixture("cl_negative")
    df = raw[["close"]].copy()
    df["log_return"] = np.log(df["close"].where(df["close"] > 0)).diff()
    h = 2
    res = walk_forward_classifier(LSTMDirectionClassifier(h, **TINY_DIR), df, asset="CL=F",
                                  train_size=30, test_size=15)
    rec = res.records
    bad_row = df.index.get_loc(df.index[df["close"] <= 0][0])
    pos = df.index.get_indexer(rec.index)
    spans = (pos - h < bad_row + 1) & (pos >= bad_row)          # moves r[d-h+1..d] that include it
    assert spans.any()
    assert rec.loc[spans, "move"].isna().all() and not rec.loc[spans, "scored"].any()
    assert rec.loc[~spans, "scored"].all()
    assert res.aggregate["n_unscored"] == spans.sum()
    p = rec[["p_down", "p_flat", "p_up"]].to_numpy()
    assert np.isfinite(p).all()                                  # predictions still made for every day
