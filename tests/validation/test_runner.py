import time

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.models.naive import NaiveForecaster
from src.validation.errors import WalkForwardError
from src.validation.folds import make_fold_spec, make_folds
from src.validation.metrics import compute_metrics
from src.validation.runner import walk_forward
from tests.validation._helpers import (FailingForecaster, NaNForecaster, SigmaForecaster,
                                       SpyForecaster, series)

FOLDS = {"train_size": 100, "test_size": 20}


@pytest.fixture
def df():
    return series(250)


@pytest.fixture(autouse=True)
def _reset_spy():
    SpyForecaster.reset()


# --- frame isolation (leakage tests, FR-004/005/007/008) --------------------------------------

def test_fit_and_predict_frames_are_exact_slices(df):
    original = df.copy(deep=True)
    res = walk_forward(SpyForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    fits, preds = SpyForecaster.frames("fit"), SpyForecaster.frames("predict")
    assert len(fits) == len(preds) == len(res.plan.folds)
    for fold, fit_df, pred_df in zip(res.plan.folds, fits, preds):
        pd.testing.assert_frame_equal(fit_df, original.iloc[fold.train])
        pd.testing.assert_frame_equal(pred_df, original.iloc[fold.purge.start:fold.test.stop])
        assert fit_df.index.max() < original.index[fold.purge.start]
        assert pred_df.index.max() == original.index[fold.test.stop - 1]   # nothing after the test window
    pd.testing.assert_frame_equal(df, original)   # the spy mutated its copies, not the caller's frame


def test_fresh_model_per_fold(df):
    template = SpyForecaster("log_return", 1)
    walk_forward(template, df, asset="SYN", **FOLDS)
    fit_ids = [i for m, _, i in SpyForecaster.calls if m == "fit"]
    assert len(set(fit_ids)) == len(fit_ids)          # one instance per fold
    assert id(template) not in fit_ids
    assert not template.is_fitted


def test_purge_forecasts_discarded(df):
    res = walk_forward(SpyForecaster("log_return", 2), df, asset="SYN", purge_gap=3, **FOLDS)
    test_dates = pd.DatetimeIndex([d for f in res.plan.folds for d in df.index[f.test]])
    assert res.records.index.equals(test_dates)
    assert res.records.index.name == "date"


# --- results ----------------------------------------------------------------------------------

@pytest.mark.parametrize("target", ["log_return", "price"])
def test_naive_records_match_hand_rule(df, target):
    res = walk_forward(NaiveForecaster(target, 1), df, asset="SYN", **FOLDS)
    col = "close" if target == "price" else "log_return"
    assert res.records.index.is_unique
    assert list(res.records.columns) == ["fold", "y_true", "y_pred", "scored"]
    for f in res.plan.folds:
        rec = res.records[res.records.fold == f.number]
        np.testing.assert_allclose(rec.y_true, df[col].iloc[f.test])
        # naive h=1: the forecast for test row p is the actual value at p-1 (the first one is a purge row)
        np.testing.assert_allclose(rec.y_pred, df[col].iloc[f.test.start - 1:f.test.stop - 1])


def test_optional_columns_only_when_returned(df):
    res = walk_forward(SigmaForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    assert {"sigma", "lower", "upper"} <= set(res.records.columns)


def test_missing_actuals_unscored(df):
    df.iloc[[150, 151], df.columns.get_loc("log_return")] = np.nan
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    assert not res.records.loc[df.index[[150, 151]], "scored"].any()
    fold = int(res.records.loc[df.index[150], "fold"])
    assert res.fold_metrics.loc[fold, "n_unscored"] == 2
    assert res.aggregate["n_unscored"] == 2
    assert res.aggregate["n_scored"] == res.records.scored.sum()


def test_fold_metrics_columns_and_values(df):
    res = walk_forward(NaiveForecaster("price", 1), df, asset="SYN", **FOLDS)
    fm = res.fold_metrics
    assert list(fm.columns) == ["test_start", "test_end", "n_test", "n_scored", "n_unscored", "rmse",
                                "mae", "mape", "dir_acc", "n_dir_excluded", "n_mape_excluded"]
    assert fm.index.name == "fold" and len(fm) == len(res.plan.folds)
    # naive price forecast never changes from the origin -> direction undefined (N/A), not 0
    assert fm["dir_acc"].isna().all()
    assert (fm["n_dir_excluded"] == fm["n_scored"]).all()
    assert np.isnan(res.aggregate["dir_acc"])
    f0 = res.plan.folds[0]
    rec = res.records[res.records.fold == 0]
    expected = compute_metrics(rec.y_true, rec.y_pred, target="price",
                               ref=df["close"].iloc[f0.test.start - 1:f0.test.stop - 1].to_numpy())
    assert fm.loc[0, "rmse"] == pytest.approx(expected["rmse"], abs=1e-12)
    assert fm.loc[0, "mape"] == pytest.approx(expected["mape"], abs=1e-12)


def test_log_return_fold_metrics_have_no_mape(df):
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    assert "mape" not in res.fold_metrics.columns
    assert "mape" not in res.aggregate.index


def test_aggregate_pooled_and_mean_of_folds(df):
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    pooled = compute_metrics(res.records.y_true, res.records.y_pred, target="log_return")
    for key in ("rmse", "mae", "dir_acc", "n_scored", "n_dir_excluded"):
        assert res.aggregate[key] == pytest.approx(pooled[key], abs=1e-12)
    assert res.aggregate.name == "aggregate"
    assert res.mean_of_folds.name == "mean_of_folds"
    assert res.mean_of_folds["rmse"] == pytest.approx(res.fold_metrics["rmse"].mean(), abs=1e-12)


def test_mean_of_folds_skips_nan_folds(df):
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    fm = res.fold_metrics
    assert res.mean_of_folds["dir_acc"] == pytest.approx(fm["dir_acc"].mean(skipna=True), abs=1e-12)


def test_description_fields(df):
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", label="my naive", **FOLDS)
    d = res.description
    assert (d.asset, d.model, d.target, d.horizon) == ("SYN", "my naive", "log_return", 1)
    assert d.start == df.index[0] and d.end == res.records.index[-1]
    assert d.fold_spec == res.plan.spec.to_dict()
    assert d.n_folds == len(res.plan.folds)
    assert d.seed == load_config().experiment.seed
    assert d.evaluation == "walk_forward"
    assert "\n" not in str(d) and "walk_forward" in str(d)


def test_dropped_last_reported(df):
    # 250 rows, train 100 + gap 1: tests 101..240 full (7 folds), tail [241, 250) has 9 < 10 rows
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    assert res.plan.dropped_last == range(241, 250)
    assert res.description.dropped_last == f"{df.index[241].date()}..{df.index[249].date()}"
    assert "dropped" in str(res.description)


def test_no_drop_reports_none():
    res = walk_forward(NaiveForecaster("log_return", 1), series(241), asset="SYN", **FOLDS)
    assert res.plan.dropped_last is None and res.description.dropped_last is None


def test_reuse_shared_plan(df):
    plan = make_folds(df.index, make_fold_spec(1, **FOLDS))
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", plan=plan)
    assert res.plan is plan


# --- errors and reproducibility -----------------------------------------------------------------

def test_fitted_template_rejected(df):
    m = NaiveForecaster("log_return", 1).fit(df)
    with pytest.raises(ValueError, match="unfitted"):
        walk_forward(m, df, asset="SYN", **FOLDS)


def test_missing_target_column_rejected(df):
    with pytest.raises(ValueError, match="log_return"):
        walk_forward(NaiveForecaster("log_return", 1), df.drop(columns="log_return"), asset="SYN", **FOLDS)


def test_nan_forecast_is_failure(df):
    bad = [df.index[125], df.index[130]]
    with pytest.raises(WalkForwardError) as exc:
        walk_forward(NaNForecaster("log_return", 1, nan_dates=bad), df, asset="SYN", **FOLDS)
    msg = str(exc.value)
    assert "nan" in msg and "fold 1" in msg and "2 missing" in msg
    assert str(df.index[121].date()) in msg      # fold 1 test window starts at row 121


def test_nan_forecast_in_purge_row_is_ignored(df):
    # row 100 is fold 0's purge row: its forecast is discarded, so a NaN there is harmless
    res = walk_forward(NaNForecaster("log_return", 1, nan_dates=[df.index[100]]), df, asset="SYN", **FOLDS)
    assert len(res.plan.folds) == 7


@pytest.mark.parametrize("where", ["fit", "predict"])
def test_fit_or_predict_failure_wrapped(df, where):
    with pytest.raises(WalkForwardError, match=rf"failing: {where} failed in fold 2") as exc:
        walk_forward(FailingForecaster("log_return", 1, where=where, fail_from=140), df, asset="SYN", **FOLDS)
    assert isinstance(exc.value.__cause__, RuntimeError)


def test_reproducible(df):
    a = walk_forward(SigmaForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    b = walk_forward(SigmaForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    pd.testing.assert_frame_equal(a.records, b.records)
    pd.testing.assert_frame_equal(a.fold_metrics, b.fold_metrics)


def test_seed_set_before_each_fit(df, monkeypatch):
    seen = []
    monkeypatch.setattr("src.validation.runner.set_seed", lambda s: seen.append(s))
    res = walk_forward(NaiveForecaster("log_return", 1), df, asset="SYN", **FOLDS)
    assert seen == [load_config().experiment.seed] * len(res.plan.folds)


def test_performance_sc004():
    """SC-004: ~10 years of daily 7-day data, 30-row test windows (~110 folds) in under 5 s."""
    big = series(3650)
    t0 = time.perf_counter()
    res = walk_forward(NaiveForecaster("log_return", 1), big, asset="SYN", test_size=30)
    assert time.perf_counter() - t0 < 5.0
    assert len(res.plan.folds) > 100
