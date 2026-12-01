"""RNNForecaster: guideline recurrence and contract conformance (spec 005 FR-007, US1)."""

import numpy as np
import pytest
import torch

from src.models.base import check_conformance
from src.models.recurrent import load_recurrent_config
from src.models.rnn import RNNForecaster
from tests.models.conftest import ar1_returns, price_frame


def test_one_step_matches_guideline_equations():
    cfg = load_recurrent_config("rnn", {"n_layers": 1, "hidden_size": 3})
    torch.manual_seed(0)
    net = RNNForecaster("log_return", 1, n_layers=1, hidden_size=3)._build_net(cfg).double()
    x = torch.tensor(np.random.default_rng(0).normal(size=(2, 4, 1)))
    rnn = net.recurrent
    U, W = rnn.weight_ih_l0, rnn.weight_hh_l0
    b = rnn.bias_ih_l0 + rnn.bias_hh_l0
    V, c = net.head.weight, net.head.bias
    with torch.no_grad():
        h = torch.zeros(2, 3, dtype=torch.float64)
        for t in range(4):
            a = b + h @ W.T + x[:, t, :] @ U.T       # a(t) = b + W h(t-1) + U x(t)
            h = torch.tanh(a)                        # h(t) = tanh(a(t))
        o = (c + h @ V.T).squeeze(-1)                # o(t) = c + V h(t), linear output
        torch.testing.assert_close(net(x), o, rtol=0, atol=1e-12)


@pytest.mark.parametrize("target", ["log_return", "price"])
def test_conformance_h1(target, tiny_overrides):
    df = price_frame(ar1_returns(220, seed=1))
    check_conformance(RNNForecaster(target, 1, **tiny_overrides), df.iloc[:180], df.iloc[180:])


def test_name_and_from_config(tiny_overrides):
    m = RNNForecaster.from_config("price", **tiny_overrides)
    assert m.name == "rnn" and m.horizon == 1 and m.config.hidden_size == 4
