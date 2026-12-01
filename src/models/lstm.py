"""LSTM forecaster (spec 005, FR-008; research R2).

``torch.nn.LSTM`` implements the guideline's cell: input, forget and output gates, candidate memory
``C~(t)``, ``c(t) = f*c(t-1) + i*C~(t)`` and ``h(t) = o*tanh(c(t))``; the linear head gives
``y(t) = h(t) W_y + b_y``. Everything else is shared in ``src.models.recurrent``.
Hyperparameters: ``configs/models/lstm.yaml``.
"""

from __future__ import annotations

from torch import nn

from src.models.recurrent import RecurrentConfig, RecurrentForecaster, SequenceRegressor


class LSTMForecaster(RecurrentForecaster):
    name = "lstm"

    def _build_net(self, cfg: RecurrentConfig) -> nn.Module:
        cell = nn.LSTM(input_size=1, hidden_size=cfg.hidden_size, num_layers=cfg.n_layers,
                       dropout=cfg.dropout if cfg.n_layers > 1 else 0.0, batch_first=True)
        return SequenceRegressor(cell, cfg.hidden_size)
