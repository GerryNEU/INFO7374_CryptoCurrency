"""Price target through the 002 walk-forward comparison against naive (spec 005 FR-025, SC-007). Slow."""

import numpy as np
import pytest

from src.models.lstm import LSTMForecaster
from src.models.rnn import RNNForecaster
from src.validation import compare_models
from src.validation.compare import BASELINE_LABEL
from tests.models.conftest import ar1_returns, price_frame

pytestmark = pytest.mark.slow


def test_price_forecasts_compared_with_naive():
    df = price_frame(ar1_returns(900, phi=0.3, sigma=0.02, seed=21))
    models = [RNNForecaster.from_config("price"), LSTMForecaster.from_config("price")]
    res = compare_models(models, df, asset="BTC-USD")  # default configs/validation.yaml
    table = res.table
    print(table[["rmse_ratio", "mae_ratio"]])
    assert {"rnn", "lstm", BASELINE_LABEL} <= set(table.index)
    assert np.isfinite(table.loc[["rnn", "lstm"], ["rmse_ratio", "mae_ratio"]].to_numpy()).all()
    assert table.loc[BASELINE_LABEL, "rmse_ratio"] == 1.0
    for name in ("rnn", "lstm"):
        rec = res.results[name].records
        assert np.isfinite(rec["y_pred"]).all() and (rec["y_pred"] > 0).all()
        assert (rec["lower"] > 0).all() and (rec["lower"] <= rec["upper"]).all()
