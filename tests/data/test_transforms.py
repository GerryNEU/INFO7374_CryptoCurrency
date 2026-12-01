"""Train-window-only transforms (FR-020; Constitution II)."""

import numpy as np
import pandas as pd
import pytest

from src.data.errors import NotFittedError
from src.data.transforms import FittedTransform, StandardScaler


def _frames(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=100, freq="D")
    df = pd.DataFrame({"a": rng.normal(5, 2, 100), "b": rng.normal(-1, 0.5, 100),
                       "flag": rng.random(100) > 0.5}, index=idx)
    return df.iloc[:70], df.iloc[70:]


def test_protocol():
    assert isinstance(StandardScaler(), FittedTransform)


def test_transform_before_fit_raises():
    train, test = _frames()
    with pytest.raises(NotFittedError):
        StandardScaler().transform(test)


def test_uses_training_statistics_only():
    train, test = _frames()
    sc = StandardScaler().fit(train)
    out = sc.transform(test)
    for col in ["a", "b"]:
        expected = (test[col] - train[col].mean()) / train[col].std(ddof=0)
        pd.testing.assert_series_equal(out[col], expected, check_names=False)
    pd.testing.assert_series_equal(out["flag"], test["flag"])     # non-numeric untouched
    assert sc.params_["mean"].index.tolist() == ["a", "b"]


def test_params_do_not_depend_on_test_data():
    """Leakage test: arbitrary changes to the test window leave the fitted state bit-identical."""
    train, test = _frames()
    sc = StandardScaler().fit(train)
    before = {k: v.copy() for k, v in sc.params_.items()}
    sc.transform(test * 1000 + 7)
    sc.transform(test.assign(a=np.nan))
    for k in before:
        pd.testing.assert_series_equal(sc.params_[k], before[k], check_exact=True)
    refit = StandardScaler().fit(pd.concat([train, test]))
    assert not refit.params_["mean"].equals(before["mean"])


def test_fit_transform_matches_fit_then_transform():
    train, _ = _frames()
    pd.testing.assert_frame_equal(StandardScaler().fit_transform(train),
                                  StandardScaler().fit(train).transform(train))


def test_constant_column_does_not_divide_by_zero():
    train, test = _frames()
    train = train.assign(c=3.0)
    out = StandardScaler().fit(train).transform(test.assign(c=3.0))
    assert (out["c"] == 0).all()


def test_explicit_columns():
    train, test = _frames()
    out = StandardScaler(columns=["a"]).fit(train).transform(test)
    pd.testing.assert_series_equal(out["b"], test["b"])
