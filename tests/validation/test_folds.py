import math

import pandas as pd
import pytest

from src.config import load_config
from src.validation.errors import FoldConfigError
from src.validation.folds import FoldSpec, make_fold_spec, make_folds


def idx(n: int, calendar: str = "7d") -> pd.DatetimeIndex:
    return (pd.date_range("2020-01-01", periods=n, freq="D") if calendar == "7d"
            else pd.bdate_range("2020-01-01", periods=n))


# --- make_fold_spec ---------------------------------------------------------------------------

def test_spec_defaults_from_config():
    v = load_config().validation
    spec = make_fold_spec(1)
    assert spec.scheme == v.scheme
    assert spec.train_size == v.min_train_size
    assert spec.test_size == v.test_size
    assert spec.step == v.test_size            # step: null -> test_size
    assert spec.purge_gap == 1                 # purge_gap: null -> horizon
    assert spec.horizon == 1
    assert spec.min_last_test == math.ceil(v.min_last_test_fraction * v.test_size)
    assert spec.max_folds == v.max_folds


def test_train_size_maps_by_scheme(tmp_config_dir):
    tmp_config_dir.set("validation.yaml", "min_train_size", 100)
    tmp_config_dir.set("validation.yaml", "train_window", 200)
    assert make_fold_spec(1, scheme="expanding").train_size == 100
    assert make_fold_spec(1, scheme="rolling").train_size == 200
    assert make_fold_spec(1, scheme="rolling", train_size=50).train_size == 50


def test_purge_gap_none_resolves_to_horizon_and_config_value_is_used(tmp_config_dir):
    assert make_fold_spec(3).purge_gap == 3
    tmp_config_dir.set("validation.yaml", "purge_gap", 5)
    assert make_fold_spec(3).purge_gap == 5


def test_overrides_and_min_last_test():
    spec = make_fold_spec(2, test_size=50, step=10, purge_gap=4, min_last_test_fraction=0.3,
                          max_folds=7)
    assert (spec.test_size, spec.step, spec.purge_gap, spec.max_folds) == (50, 10, 4, 7)
    assert spec.min_last_test == 15


def test_purge_gap_smaller_than_horizon_rejected():
    """Leakage guard (Constitution II): the purge gap must cover the horizon."""
    with pytest.raises(FoldConfigError, match=r"purge_gap=1 is smaller than horizon=2"):
        make_fold_spec(2, purge_gap=1)


def test_config_purge_gap_smaller_than_horizon_rejected(tmp_config_dir):
    tmp_config_dir.set("validation.yaml", "purge_gap", 1)
    with pytest.raises(FoldConfigError, match="purge_gap=1 is smaller than horizon=3"):
        make_fold_spec(3)


@pytest.mark.parametrize("override", [
    {"train_size": 0}, {"test_size": 0}, {"step": 0}, {"max_folds": 0}, {"purge_gap": 0},
    {"min_last_test_fraction": 0}, {"min_last_test_fraction": 1.5}, {"scheme": "anchored"},
])
def test_invalid_overrides(override):
    with pytest.raises(FoldConfigError):
        make_fold_spec(1, **override)


def test_invalid_horizon():
    with pytest.raises(FoldConfigError):
        make_fold_spec(0)


def test_unknown_override_is_type_error():
    with pytest.raises(TypeError, match="window"):
        make_fold_spec(1, window=10)


def test_to_dict_round_trips():
    spec = make_fold_spec(1, train_size=10, test_size=5)
    assert FoldSpec(**spec.to_dict()) == spec


# --- make_folds -------------------------------------------------------------------------------

def test_spec_scenario_1_expanding():
    plan = make_folds(idx(1000), make_fold_spec(1, scheme="expanding", train_size=500, test_size=50))
    assert len(plan.folds) == 10
    assert len(plan.folds[-1].test) == 49
    assert plan.dropped_last is None
    assert plan.n_rows == 1000
    for k, f in enumerate(plan.folds):
        assert f.number == k
        assert f.train.start == 0
        assert len(f.purge) == 1
    for a, b in zip(plan.folds, plan.folds[1:]):
        assert a.test.stop == b.test.start           # contiguous and disjoint


def test_spec_scenario_2_rolling():
    plan = make_folds(idx(1000), make_fold_spec(1, scheme="rolling", train_size=500, test_size=50))
    assert all(len(f.train) == 500 for f in plan.folds)
    for a, b in zip(plan.folds, plan.folds[1:]):
        assert b.train.start == a.train.start + 50


def test_too_short_series():
    with pytest.raises(FoldConfigError, match="needs 526 rows, got 400"):
        make_folds(idx(400), make_fold_spec(1, train_size=500, test_size=50))


def test_short_last_window_dropped():
    # test starts 501, 551, ..., 951; last window [951, 960) has 9 rows < ceil(0.5*50) = 25
    plan = make_folds(idx(960), make_fold_spec(1, train_size=500, test_size=50))
    assert len(plan.folds) == 9
    assert plan.dropped_last == range(951, 960)
    assert all(len(f.test) == 50 for f in plan.folds)


def test_too_many_folds():
    with pytest.raises(FoldConfigError, match=r"11 folds.*max_folds=10"):
        make_folds(idx(1050), make_fold_spec(1, train_size=500, test_size=50, max_folds=10))


@pytest.mark.parametrize("index", [
    pd.DatetimeIndex(["2020-01-02", "2020-01-01", "2020-01-03"]),
    pd.DatetimeIndex(["2020-01-01", "2020-01-01", "2020-01-03"]),
])
def test_unordered_index(index):
    with pytest.raises(FoldConfigError, match="strictly increasing"):
        make_folds(index, make_fold_spec(1, train_size=1, test_size=1))


GRID = [
    (scheme, train, test, step, gap, h, cal)
    for scheme in ("expanding", "rolling")
    for train, test in ((50, 10), (30, 7))
    for step in (None, 3, 15)
    for h, gap in ((1, None), (1, 4), (5, 5), (3, 6))
    for cal in ("7d", "weekday")
]


@pytest.mark.parametrize("scheme,train,test,step,gap,h,cal", GRID)
def test_fold_invariants(scheme, train, test, step, gap, h, cal):
    """Leakage invariants (FR-002, FR-005, SC-001) over a grid of settings and both calendars."""
    index = idx(203, cal)
    kw = {"scheme": scheme, "train_size": train, "test_size": test, "purge_gap": gap}
    if step is not None:
        kw["step"] = step
    spec = make_fold_spec(h, **kw)
    plan = make_folds(index, spec)
    assert plan.folds
    for f in plan.folds:
        assert f.train.stop == f.purge.start
        assert f.purge.stop == f.test.start
        assert len(f.purge) == spec.purge_gap >= h
        assert len(f.train) >= 1 and 1 <= len(f.test) <= spec.test_size
        assert max(f.train) < min(f.purge) <= max(f.purge) < min(f.test)
        assert f.test.stop <= len(index)
        if scheme == "rolling":
            assert len(f.train) == train
        assert f.train_dates == (index[f.train.start], index[f.train.stop - 1])
        assert f.purge_dates == (index[f.purge.start], index[f.purge.stop - 1])
        assert f.test_dates == (index[f.test.start], index[f.test.stop - 1])
    for a, b in zip(plan.folds, plan.folds[1:]):
        assert a.test.start < b.test.start
    for f in plan.folds[:-1]:
        assert len(f.test) == spec.test_size          # only the last fold may be short
    if spec.step == spec.test_size:
        dates = [d for f in plan.folds for d in index[f.test]]
        assert len(dates) == len(set(dates))          # no test date scored twice
