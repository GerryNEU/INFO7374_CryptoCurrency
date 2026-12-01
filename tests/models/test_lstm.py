"""LSTMForecaster: guideline cell and contract conformance (spec 005 FR-008, US1)."""

import numpy as np
import pytest
import torch

from src.models.base import check_conformance
from src.models.lstm import LSTMForecaster
from src.models.recurrent import load_recurrent_config
from tests.models.conftest import ar1_returns, price_frame


def test_cell_matches_guideline_equations():
    H = 3
    cfg = load_recurrent_config("lstm", {"n_layers": 1, "hidden_size": H})
    torch.manual_seed(0)
    net = LSTMForecaster("log_return", 1, n_layers=1, hidden_size=H)._build_net(cfg).double()
    x = torch.tensor(np.random.default_rng(0).normal(size=(2, 4, 1)))
    lstm = net.recurrent
    Wi, Wh = lstm.weight_ih_l0, lstm.weight_hh_l0
    b = lstm.bias_ih_l0 + lstm.bias_hh_l0
    with torch.no_grad():
        h = torch.zeros(2, H, dtype=torch.float64)
        c = torch.zeros(2, H, dtype=torch.float64)
        for t in range(4):
            z = x[:, t, :] @ Wi.T + h @ Wh.T + b      # PyTorch gate order: i, f, g (= C~), o
            i, f = torch.sigmoid(z[:, :H]), torch.sigmoid(z[:, H:2 * H])
            c_tilde, o = torch.tanh(z[:, 2 * H:3 * H]), torch.sigmoid(z[:, 3 * H:])
            c = f * c + i * c_tilde                   # c(t) = f∘c(t-1) + i∘C~(t)
            h = o * torch.tanh(c)                     # h(t) = o∘tanh(c(t))
        y = (h @ net.head.weight.T + net.head.bias).squeeze(-1)   # y(t) = h(t) W_y + b_y
        torch.testing.assert_close(net(x), y, rtol=0, atol=1e-12)


@pytest.mark.parametrize("target", ["log_return", "price"])
def test_conformance_h1(target, tiny_overrides):
    df = price_frame(ar1_returns(220, seed=2))
    check_conformance(LSTMForecaster(target, 1, **tiny_overrides), df.iloc[:180], df.iloc[180:])


def test_name_and_from_config(tiny_overrides):
    m = LSTMForecaster.from_config("log_return", **tiny_overrides)
    assert m.name == "lstm" and m.horizon == 1 and m.config.window == 5
