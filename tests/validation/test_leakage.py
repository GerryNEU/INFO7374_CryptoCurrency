import pytest

from src.models.naive import NaiveForecaster
from src.validation.folds import make_fold_spec, make_folds
from src.validation.leakage import check_walk_forward_leakage
from tests.validation._helpers import LeakyFeatureForecaster, SpyForecaster, leaky_prepare, series

FOLDS = {"train_size": 100, "test_size": 20}


@pytest.fixture
def df():
    return series(250)


@pytest.mark.parametrize("target", ["log_return", "price"])
def test_naive_passes(df, target):
    check_walk_forward_leakage(NaiveForecaster(target, 1), df, **FOLDS)


def test_naive_passes_with_longer_horizon(df):
    check_walk_forward_leakage(NaiveForecaster("price", 3), df, purge_gap=3, **FOLDS)


@pytest.mark.parametrize("seed", range(10))
def test_leaky_feature_fails_every_seed(df, seed):
    """SC-002: a whole-series feature built with shift(-1) is caught in 100% of trials."""
    with pytest.raises(AssertionError, match=r"fold \d+.*changed from"):
        check_walk_forward_leakage(LeakyFeatureForecaster(), df, prepare=leaky_prepare, seed=seed, **FOLDS)


def test_default_fold_is_middle_fold_with_later_rows(df):
    plan = make_folds(df.index, make_fold_spec(1, **FOLDS))
    candidates = [f.number for f in plan.folds if f.test.stop < len(df)]
    SpyForecaster.reset()
    chosen = check_walk_forward_leakage(SpyForecaster("log_return", 1), df, **FOLDS)
    assert chosen == candidates[len(candidates) // 2]


def test_explicit_fold_honoured(df):
    assert check_walk_forward_leakage(NaiveForecaster("log_return", 1), df, fold=1, **FOLDS) == 1


def test_fold_without_later_rows_rejected():
    df = series(240)   # 7 full folds; the last test window ends at the last row
    plan = make_folds(df.index, make_fold_spec(1, **FOLDS))
    last = plan.folds[-1].number
    with pytest.raises(ValueError, match="later rows"):
        check_walk_forward_leakage(NaiveForecaster("log_return", 1), df, fold=last, **FOLDS)
