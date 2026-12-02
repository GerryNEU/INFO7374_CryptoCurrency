"""Direction classifier: labels, flat band and the recurrent classifiers (spec 010; contracts/classifier.md)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src.models.direction import CLASS_COLUMNS, CLASSES, direction_labels, flat_band

# ----------------------------------------------------------------------------- labels and band (T007)


def test_classes_and_columns():
    assert CLASSES == (-1, 0, 1)
    assert CLASS_COLUMNS == ("p_down", "p_flat", "p_up")


def test_labels_edge_is_flat_and_nan_propagates():
    m = np.array([0.02, 0.01, 0.0, -0.01, -0.02, np.nan, 0.0100000001])
    out = direction_labels(m, 0.01)
    np.testing.assert_array_equal(out[:5], [1, 0, 0, 0, -1])
    assert np.isnan(out[5])
    assert out[6] == 1
    assert out.dtype == np.float64


def test_labels_zero_band_only_exact_zero_is_flat():
    out = direction_labels(np.array([1e-12, 0.0, -1e-12]), 0.0)
    np.testing.assert_array_equal(out, [1, 0, -1])


def test_labels_reject_negative_band():
    with pytest.raises(ValueError, match="band"):
        direction_labels(np.array([0.1]), -0.01)


def test_flat_band_scales_with_sqrt_h_and_uses_ddof1():
    r = np.array([np.nan, 0.01, -0.02, 0.005, 0.03, -0.01])
    sd = np.nanstd(r, ddof=1)
    assert flat_band(r, k=0.5, horizon=1) == pytest.approx(0.5 * sd)
    assert flat_band(r, k=0.5, horizon=10) == pytest.approx(0.5 * sd * math.sqrt(10))
    assert flat_band(r, k=0.0, horizon=5) == 0.0


@pytest.mark.parametrize("r", [np.zeros(10), np.array([np.nan, 0.01]), np.full(5, np.nan)])
def test_flat_band_degenerate_window_is_zero_with_warning(r):
    with pytest.warns(UserWarning, match="flat band is 0"):
        assert flat_band(r, k=0.25, horizon=1) == 0.0


@pytest.mark.parametrize("k,h", [(-0.1, 1), (0.25, 0), (0.25, True)])
def test_flat_band_rejects_bad_arguments(k, h):
    with pytest.raises(ValueError):
        flat_band(np.array([0.01, 0.02, 0.0]), k=k, horizon=h)


# ----------------------------------------------------------------------------- classifiers (T010)

from src.data.errors import NotFittedError  # noqa: E402
from src.models import direction as D  # noqa: E402
from src.models.direction import (LSTMDirectionClassifier, RNNDirectionClassifier,  # noqa: E402
                                  TrainingWindowTooShortError, classes_from_proba)
from tests.models._direction_sim import random_walk, regime_drift  # noqa: E402
from tests.models.conftest import TINY_DIR  # noqa: E402

KINDS = [RNNDirectionClassifier, LSTMDirectionClassifier]


def _split(df: pd.DataFrame, n_train: int):
    return df.iloc[:n_train], df.iloc[n_train:]


@pytest.mark.parametrize("cls", KINDS)
def test_fit_predict_schema_and_probabilities(cls):
    df = random_walk(400, seed=1)
    train, test = _split(df, 300)
    m = cls(5, **TINY_DIR).fit(train)
    out = m.predict(test)
    assert list(out.columns) == ["p_down", "p_flat", "p_up", "y_class"]
    assert out.index.equals(test.index)
    p = out[list(CLASS_COLUMNS)].to_numpy()
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    assert ((p >= 0) & (p <= 1)).all()
    assert out["y_class"].dtype == np.int8
    assert set(out["y_class"].unique()) <= {-1, 0, 1}
    assert out.attrs == {"model": cls.name, "target": "direction", "horizon": 5, "band_k": 0.25}


def test_labels_never_use_rows_beyond_training(monkeypatch):
    seen = {}
    real = D.make_samples

    def spy(r, **kw):
        s = real(r, **kw)
        seen["last_target"] = int(s.target_rows()[1].max())
        seen["n"] = len(r)
        return s

    monkeypatch.setattr(D, "make_samples", spy)
    train = random_walk(300, seed=2)
    LSTMDirectionClassifier(10, **TINY_DIR).fit(train)
    assert seen["last_target"] <= seen["n"] - 1 == len(train) - 1


def test_band_from_training_window_only():
    df = random_walk(400, seed=3)
    train, test = _split(df, 300)
    m = RNNDirectionClassifier(5, **TINY_DIR).fit(train)
    assert m.band_ == pytest.approx(flat_band(train["log_return"].to_numpy(), k=0.25, horizon=5))
    assert m.summary.band == m.band_
    assert m.summary.sigma_train == pytest.approx(np.nanstd(train["log_return"], ddof=1))
    m.predict(test * 3.0)   # predicting on anything never moves the band
    assert m.band_ == pytest.approx(flat_band(train["log_return"].to_numpy(), k=0.25, horizon=5))


def test_inverse_frequency_weights_and_counts():
    m = RNNDirectionClassifier(1, **TINY_DIR).fit(random_walk(300, seed=4))
    s = m.summary
    n = sum(s.class_counts_fit)
    assert n == s.n_fit
    expected = tuple(n / (3 * c) if c else 0.0 for c in s.class_counts_fit)
    assert s.class_weights == pytest.approx(expected)
    assert s.missing_classes == ()


def test_absent_class_gets_zero_weight_and_warning():
    # an always-rising series with a large band: never "down"
    r = np.abs(np.random.default_rng(5).normal(0.0, 0.01, 300)) + 0.001
    from tests.models._direction_sim import _frame
    with pytest.warns(UserWarning, match="down"):
        m = RNNDirectionClassifier(1, **TINY_DIR).fit(_frame(r))
    assert m.summary.class_weights[0] == 0.0
    assert -1 in m.summary.missing_classes


def test_class_weighting_none_gives_ones():
    m = RNNDirectionClassifier(1, **{**TINY_DIR, "class_weighting": "none"}).fit(random_walk(300, seed=6))
    assert m.summary.class_weights == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("cls", KINDS)
def test_deterministic_refit(cls):
    df = random_walk(350, seed=7)
    train, test = _split(df, 280)
    a = cls(5, **TINY_DIR).fit(train).predict(test)
    b = cls(5, **TINY_DIR).fit(train).predict(test)
    pd.testing.assert_frame_equal(a, b)


def test_tie_rule_is_flat():
    p = np.array([[0.4, 0.2, 0.4], [0.2, 0.4, 0.4], [0.5, 0.3, 0.2], [0.1, 0.2, 0.7],
                  [0.3, 0.4, 0.3]])
    np.testing.assert_array_equal(classes_from_proba(p), [0, 0, -1, 1, 0])


def test_errors_before_fit_and_short_window():
    m = LSTMDirectionClassifier(1, **TINY_DIR)
    with pytest.raises(NotFittedError):
        m.predict(random_walk(20))
    with pytest.raises(NotFittedError):
        _ = m.band_
    with pytest.raises(NotFittedError):
        _ = m.summary
    with pytest.raises(TrainingWindowTooShortError):
        m.fit(random_walk(10))
    with pytest.raises(ValueError, match="horizon"):
        LSTMDirectionClassifier(0, **TINY_DIR)


def test_log_return_only_and_close_only_frames():
    df = random_walk(400, seed=8)
    train, test = _split(df, 300)
    a = RNNDirectionClassifier(5, **TINY_DIR).fit(train[["log_return"]]).predict(test[["log_return"]])
    b = RNNDirectionClassifier(5, **TINY_DIR).fit(train[["close"]]).predict(test[["close"]])
    pd.testing.assert_frame_equal(a, b, atol=1e-9, check_exact=False)
    with pytest.raises(ValueError, match="log_return"):
        RNNDirectionClassifier(5, **TINY_DIR).fit(train[["log_return"]]).predict(test[["close"]])
    with pytest.raises(ValueError, match="needs"):
        RNNDirectionClassifier(5, **TINY_DIR).fit(train[[]].assign(x=1.0))


def test_from_config_reads_horizon(tmp_config_dir):
    tmp_config_dir.set("experiment.yaml", "horizon", 5)
    assert RNNDirectionClassifier.from_config(**TINY_DIR).horizon == 5


def test_regime_series_beats_majority_smoke():
    """Fast SC-001 smoke test: a persistent regime makes direction learnable even for a tiny net."""
    df = regime_drift(700, mu=0.01, sigma=0.005, persistence=0.99, seed=9)
    train, test = _split(df, 550)
    m = LSTMDirectionClassifier(1, **{**TINY_DIR, "max_epochs": 15, "patience": 5, "hidden_size": 8,
                                      "band_k": 0.0}).fit(train)
    out = m.predict(test)
    move = test["log_return"].to_numpy()
    y = direction_labels(move, m.band_)
    acc = float(np.mean(out["y_class"].to_numpy() == y))
    labels = direction_labels(train["log_return"].to_numpy()[1:], m.band_)
    majority = max(np.mean(labels == c) for c in (-1, 1))
    base = float(np.mean(y == (1 if np.mean(labels == 1) >= np.mean(labels == -1) else -1)))
    assert acc > max(base, majority) - 0.05 and acc > 0.6
