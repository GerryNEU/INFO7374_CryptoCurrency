"""SC-001: both models x both targets x h in {1, 5, 10} pass the unified contract check."""

import pytest

from src.models.base import check_conformance
from src.models.lstm import LSTMForecaster
from src.models.rnn import RNNForecaster
from tests.models.conftest import ar1_returns, price_frame

DF = price_frame(ar1_returns(260, seed=11))
TRAIN, TEST = DF.iloc[:220], DF.iloc[220:]


@pytest.mark.parametrize("M", [RNNForecaster, LSTMForecaster], ids=["rnn", "lstm"])
@pytest.mark.parametrize("target", ["price", "log_return"])
@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_conformance(M, target, horizon, tiny_overrides):
    check_conformance(M(target, horizon, **tiny_overrides), TRAIN, TEST)
