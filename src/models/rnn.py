"""Elman RNN forecaster (spec 005, FR-007; research R2).

The guideline's recurrence ``a(t) = b + W h(t-1) + U x(t)``, ``h(t) = tanh(a(t))``,
``o(t) = c + V h(t)`` is ``torch.nn.RNN(nonlinearity="tanh")`` (with ``b = b_ih + b_hh``) followed by
a linear head. Everything else (windowing, scaling, training, intervals) is shared in
``src.models.recurrent``. Hyperparameters: ``configs/models/rnn.yaml``.
"""

from __future__ import annotations

from torch import nn

from src.models.recurrent import RecurrentConfig, RecurrentForecaster, SequenceRegressor


class RNNForecaster(RecurrentForecaster):
    name = "rnn"

    def _build_net(self, cfg: RecurrentConfig) -> nn.Module:
        cell = nn.RNN(input_size=1, hidden_size=cfg.hidden_size, num_layers=cfg.n_layers,
                      nonlinearity="tanh", dropout=cfg.dropout if cfg.n_layers > 1 else 0.0,
                      batch_first=True)
        return SequenceRegressor(cell, cfg.hidden_size)
