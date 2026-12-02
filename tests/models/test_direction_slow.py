"""SC-001 with the production configuration (spec 010; research R10). Marked slow: real training.

* Persistent direction regimes: walk-forward balanced accuracy beats the majority-class baseline by
  at least 10 percentage points.
* Pure random walk: it stays within 5 percentage points of that baseline (no spurious skill).
"""

from __future__ import annotations

import pytest

from src.models.direction import LSTMDirectionClassifier, RNNDirectionClassifier
from src.validation import walk_forward_classifier
from tests.models._direction_sim import random_walk, regime_drift

pytestmark = pytest.mark.slow
FOLDS = dict(train_size=730, test_size=90)


@pytest.mark.parametrize("cls", [RNNDirectionClassifier, LSTMDirectionClassifier])
def test_regime_series_beats_majority_by_10pp(cls):
    df = regime_drift(1180, mu=0.01, sigma=0.01, persistence=0.99, seed=1)   # research R10
    res = walk_forward_classifier(cls(1), df, asset="BTC-USD", **FOLDS)
    model, base = res.aggregate["bal_acc"], res.baselines.loc["majority", "bal_acc"]
    assert model - base >= 0.10, (model, base)


@pytest.mark.parametrize("cls", [RNNDirectionClassifier, LSTMDirectionClassifier])
def test_random_walk_has_no_skill(cls):
    df = random_walk(1180, sigma=0.02, seed=2)
    res = walk_forward_classifier(cls(1), df, asset="BTC-USD", **FOLDS)
    model, base = res.aggregate["bal_acc"], res.baselines.loc["majority", "bal_acc"]
    assert abs(model - base) <= 0.05, (model, base)
