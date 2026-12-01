import numpy as np
import pandas as pd
import pytest

from src.models.base import check_conformance
from src.models.naive import NaiveForecaster
from tests.models.test_base import TEST, TRAIN


@pytest.mark.parametrize("target", ["price", "log_return"])
@pytest.mark.parametrize("horizon", [1, 3])
def test_naive_passes_conformance(target, horizon):
    check_conformance(NaiveForecaster(target, horizon), TRAIN, TEST)


@pytest.mark.parametrize("target,col", [("price", "close"), ("log_return", "log_return")])
@pytest.mark.parametrize("horizon", [1, 3])
def test_naive_values(target, col, horizon):
    out = NaiveForecaster(target, horizon).fit(TRAIN).predict(TEST)
    y = TEST[col].to_numpy()
    last_train = TRAIN[col].iloc[-1]
    expected = np.array([y[i - horizon] if i >= horizon else last_train for i in range(len(TEST))])
    np.testing.assert_allclose(out["y_pred"].to_numpy(), expected)
    assert list(out.columns) == ["y_pred"]
    assert out.attrs == {"model": "naive", "target": target, "horizon": horizon}
    assert out.index.equals(TEST.index)


def test_naive_skips_missing_values():
    test = TEST.copy()
    test.iloc[2, test.columns.get_loc("close")] = np.nan
    out = NaiveForecaster("price", 1).fit(TRAIN).predict(test)
    assert out["y_pred"].iloc[3] == pytest.approx(test["close"].iloc[1])
