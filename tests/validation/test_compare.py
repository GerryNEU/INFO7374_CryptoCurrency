import pytest

from src.models.naive import NaiveForecaster
from src.validation.compare import BASELINE_LABEL, compare_models
from tests.validation._helpers import SigmaForecaster, SpyForecaster, series

FOLDS = {"train_size": 100, "test_size": 20}


@pytest.fixture
def df():
    return series(250)


def test_n_plus_one_rows_with_baseline(df):
    cmp = compare_models([SpyForecaster("log_return", 1), SigmaForecaster("log_return", 1)], df,
                         asset="SYN", **FOLDS)
    assert len(cmp.table) == 3
    assert list(cmp.table.index) == ["spy", "sigma", BASELINE_LABEL]
    assert cmp.table.index.name == "label"
    assert cmp.baseline_label == BASELINE_LABEL == "naive (baseline)"


def test_baseline_ratios_are_one_and_others_relative(df):
    cmp = compare_models({"a": SigmaForecaster("price", 1)}, df, asset="SYN", **FOLDS)
    t = cmp.table
    assert t.loc[BASELINE_LABEL, "rmse_ratio"] == 1.0 and t.loc[BASELINE_LABEL, "mae_ratio"] == 1.0
    assert t.loc["a", "rmse_ratio"] == pytest.approx(t.loc["a", "rmse"] / t.loc[BASELINE_LABEL, "rmse"])
    assert t.loc["a", "mae_ratio"] == pytest.approx(t.loc["a", "mae"] / t.loc[BASELINE_LABEL, "mae"])
    assert "mape" in t.columns


def test_shared_plan_and_scored_dates(df):
    cmp = compare_models([SpyForecaster("log_return", 1), SigmaForecaster("log_return", 1)], df,
                         asset="SYN", **FOLDS)
    dates = [r.records.index[r.records.scored] for r in cmp.results.values()]
    assert all(d.equals(dates[0]) for d in dates)
    assert all(r.plan is cmp.plan for r in cmp.results.values())
    assert set(cmp.results) == set(cmp.table.index)


def test_duplicate_names_get_suffixes(df):
    cmp = compare_models([SigmaForecaster("log_return", 1), SigmaForecaster("log_return", 1),
                          SigmaForecaster("log_return", 1)], df, asset="SYN", **FOLDS)
    assert list(cmp.table.index[:3]) == ["sigma", "sigma#2", "sigma#3"]


def test_explicit_naive_still_adds_baseline(df):
    cmp = compare_models([NaiveForecaster("log_return", 1)], df, asset="SYN", **FOLDS)
    assert list(cmp.table.index) == ["naive", BASELINE_LABEL]


def test_mixed_targets_rejected(df):
    with pytest.raises(ValueError) as exc:
        compare_models({"p": SigmaForecaster("price", 1), "r": SigmaForecaster("log_return", 1)}, df,
                       asset="SYN", **FOLDS)
    assert "p: price/1" in str(exc.value) and "r: log_return/1" in str(exc.value)


def test_mixed_horizons_rejected(df):
    with pytest.raises(ValueError, match="b: log_return/2"):
        compare_models({"a": SigmaForecaster("log_return", 1), "b": SigmaForecaster("log_return", 2)},
                       df, asset="SYN", purge_gap=2, **FOLDS)


def test_baseline_label_reserved(df):
    with pytest.raises(ValueError, match="reserved"):
        compare_models({BASELINE_LABEL: SigmaForecaster("log_return", 1)}, df, asset="SYN", **FOLDS)


def test_empty_rejected(df):
    with pytest.raises(ValueError, match="at least one"):
        compare_models([], df, asset="SYN", **FOLDS)


def test_evaluation_column(df):
    cmp = compare_models([SigmaForecaster("log_return", 1)], df, asset="SYN", **FOLDS)
    assert (cmp.table["evaluation"] == "walk_forward").all()


def test_comparison_table_matches_compare_models(df):
    import pandas as pd

    from src.validation.compare import comparison_table
    cmp = compare_models([SpyForecaster("log_return", 1), SigmaForecaster("log_return", 1)], df,
                         asset="SYN", **FOLDS)
    pd.testing.assert_frame_equal(comparison_table(cmp.results), cmp.table)
    without = {k: v for k, v in cmp.results.items() if k != BASELINE_LABEL}
    with pytest.raises(ValueError, match="baseline"):
        comparison_table(without)
