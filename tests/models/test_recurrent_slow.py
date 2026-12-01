"""Full-training checks with production configs (spec 005 SC-002, SC-008). Marked slow: no time limit."""

import numpy as np
import pytest

from src.models.lstm import LSTMForecaster
from src.models.rnn import RNNForecaster
from tests.models.conftest import ar1_returns, price_frame

pytestmark = pytest.mark.slow

PHI = 0.5


@pytest.fixture(scope="module")
def ar1():
    df = price_frame(ar1_returns(1500, phi=PHI, seed=7))
    cut = int(len(df) * 0.8)
    return df, cut


@pytest.mark.parametrize("M", [RNNForecaster, LSTMForecaster], ids=["rnn", "lstm"])
def test_ar1_accuracy_and_interval_coverage(M, ar1):
    df, cut = ar1
    train, test = df.iloc[:cut], df.iloc[cut:]
    m = M("log_return", 1).fit(train)  # production configs/models/<name>.yaml
    out = m.predict(test)
    y = test["log_return"].to_numpy()
    prev = df["log_return"].shift(1).iloc[cut:].to_numpy()
    rmse = np.sqrt(np.mean((out["y_pred"].to_numpy() - y) ** 2))
    rmse_zero = np.sqrt(np.mean(y ** 2))
    rmse_oracle = np.sqrt(np.mean((y - PHI * prev) ** 2))
    coverage = np.mean((y >= out["lower"].to_numpy()) & (y <= out["upper"].to_numpy()))
    print(f"{M.name}: rmse/zero={rmse / rmse_zero:.3f} rmse/oracle={rmse / rmse_oracle:.3f} "
          f"coverage95={coverage:.3f} epochs={m.summary.epochs_run} best={m.summary.best_epoch}")
    assert rmse <= 0.9 * rmse_zero                      # SC-002: >= 10% better than always-zero
    assert rmse <= 1.15 * rmse_oracle                   # SC-002: within 15% of the true predictor
    assert 0.88 <= coverage <= 0.99                     # SC-008
    assert not m.summary.collapsed                      # FR-029
