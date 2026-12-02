"""Fixtures for the app tests: long synthetic histories for every ticker and tiny neural nets."""

from __future__ import annotations

from datetime import date

import pytest

from src.app.service import RunRequest
from tests.conftest import FakeFetcher

TINY_NN = {"hidden_size": 4, "n_layers": 1, "max_epochs": 3, "patience": 2}
TINY = {"rnn": TINY_NN, "lstm": TINY_NN, "rnn_dir": TINY_NN, "lstm_dir": TINY_NN}

END = date(2026, 5, 31)        # day before the holdout cutoff
START = date(2024, 6, 1)       # two years: enough for walk-forward, quick to run


@pytest.fixture
def fetcher() -> FakeFetcher:
    """Synthetic 2015-01-01..2026-11-30 history for every ticker (the CSV fixtures are too short)."""
    return FakeFetcher(use_fixtures=False)


def make_request(**kw) -> RunRequest:
    base = dict(ticker="BTC-USD", start=START, end=END, model="kalman", target="log_return",
                horizon=1, scheme="quick_split")
    base.update(kw)
    return RunRequest(**base)
