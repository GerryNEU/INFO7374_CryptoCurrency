"""Both direction classifiers satisfy the declared classifier contract (spec 010 FR-008/FR-009, SC-003)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.direction import (CLASS_COLUMNS, DirectionClassifier, LSTMDirectionClassifier,
                                  RNNDirectionClassifier, check_classifier_conformance)
from tests.models._direction_sim import random_walk
from tests.models.conftest import TINY_DIR


@pytest.fixture
def frames():
    df = random_walk(360, seed=11)
    return df.iloc[:300], df.iloc[300:]


@pytest.mark.parametrize("cls", [RNNDirectionClassifier, LSTMDirectionClassifier])
@pytest.mark.parametrize("h", [1, 5, 10])
def test_recurrent_classifiers_conform(cls, h, frames):
    check_classifier_conformance(cls(h, **TINY_DIR), *frames)


class _Stub(DirectionClassifier):
    """Probabilities from the *test row's own* return: leaks for any h >= 1."""

    name = "stub_dir"

    class config:  # noqa: N801 - mimic the attribute the base reads for band_k
        band_k = 0.25

    def __init__(self, horizon=1, mode="leak"):
        super().__init__(horizon)
        self.mode = mode

    def fit(self, train_df):
        self._band, self._fitted = 0.0, True
        return self

    def predict(self, test_df):
        self._check_fitted()
        r = test_df["log_return"].fillna(0.0).to_numpy()
        if self.mode == "ok":
            r = np.concatenate([np.zeros(self.horizon), r])[: len(r)]
        z = np.tanh(r * 50)
        p = np.column_stack([(1 - z) / 3, np.full_like(z, 1 / 3), (1 + z) / 3])
        out = self._finalize_output(p, test_df)
        if self.mode == "bad_column":
            out = out.rename(columns={"p_up": "p_rise"})
        elif self.mode == "bad_attrs":
            out.attrs = {"model": "x"}
        elif self.mode == "bad_sum":
            out["p_flat"] = 0.9
        elif self.mode == "bad_class":
            out["y_class"] = np.int8(1)
        return out


def test_correctly_shifted_stub_conforms(frames):
    check_classifier_conformance(_Stub(3, "ok"), *frames)


@pytest.mark.parametrize("mode,msg", [("leak", "information leak"), ("bad_column", "columns"),
                                      ("bad_attrs", "attrs"), ("bad_sum", "sum to 1"),
                                      ("bad_class", "argmax")])
def test_violations_are_named(mode, msg, frames):
    with pytest.raises(AssertionError, match=msg):
        check_classifier_conformance(_Stub(2, mode), *frames)


def test_predict_before_fit_must_raise(frames):
    class NoGuard(_Stub):
        def predict(self, test_df):
            p = np.full((len(test_df), 3), 1 / 3)
            return self._finalize_output(p, test_df)

    with pytest.raises(AssertionError, match="NotFittedError"):
        check_classifier_conformance(NoGuard(1, "ok"), *frames)


def test_rejects_fitted_model_and_overlap(frames):
    train, test = frames
    m = _Stub(1, "ok").fit(train)
    with pytest.raises(AssertionError, match="unfitted"):
        check_classifier_conformance(m, train, test)
    with pytest.raises(AssertionError, match="end before"):
        check_classifier_conformance(_Stub(1, "ok"), test, train)
    assert CLASS_COLUMNS == ("p_down", "p_flat", "p_up")
