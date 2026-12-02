"""Classification metrics against hand-worked cases (spec 010 FR-012, FR-021a; research R6, R7)."""

import math

import numpy as np
import pytest

from src.validation.classification_metrics import classification_metrics, confusion_matrix
from src.validation.metrics import directional_accuracy

# true:  up up up flat flat down down down
# pred:  up up flat flat up down flat down
Y = np.array([1, 1, 1, 0, 0, -1, -1, -1], dtype=float)
C = np.array([1, 1, 0, 0, 1, -1, 0, -1])


def _proba(c, conf=0.6):
    p = np.full((len(c), 3), (1 - conf) / 2)
    p[np.arange(len(c)), np.asarray(c) + 1] = conf
    return p


def test_confusion_order_rows_true_cols_pred():
    m = confusion_matrix(Y, C)
    np.testing.assert_array_equal(m, [[2, 1, 0], [0, 1, 1], [0, 1, 2]])
    assert m.dtype.kind == "i"


def test_accuracy_balanced_accuracy_macro_f1():
    out = classification_metrics(Y, C, _proba(C))
    assert out["n_scored"] == 8
    assert out["accuracy"] == pytest.approx(5 / 8)
    assert out["bal_acc"] == pytest.approx((2 / 3 + 1 / 2 + 2 / 3) / 3)
    # per class F1: down P=1 R=2/3 -> 0.8; flat P=1/3 R=1/2 -> 0.4; up P=2/3 R=2/3 -> 2/3
    assert out["per_class_f1"] == pytest.approx((0.8, 0.4, 2 / 3))
    assert out["macro_f1"] == pytest.approx((0.8 + 0.4 + 2 / 3) / 3)
    assert out["class_counts_true"] == (3, 2, 3)
    assert out["class_counts_pred"] == (2, 3, 3)


def test_log_loss_and_clipping():
    p = _proba(C, 0.6)
    expected = -np.mean(np.log(p[np.arange(8), Y.astype(int) + 1]))
    assert classification_metrics(Y, C, p)["log_loss"] == pytest.approx(expected)
    hard = np.zeros((8, 3))
    hard[np.arange(8), C + 1] = 1.0
    ll = classification_metrics(Y, C, hard)["log_loss"]
    assert ll == pytest.approx(3 / 8 * -math.log(1e-15))


def test_class_never_true_nor_predicted_is_excluded_from_macro_f1():
    y = np.array([1, 1, -1, -1], dtype=float)
    c = np.array([1, -1, -1, -1])
    out = classification_metrics(y, c, _proba(c))
    assert math.isnan(out["per_class_f1"][1])
    assert out["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert out["bal_acc"] == pytest.approx((1.0 + 0.5) / 2)


def test_predicted_but_never_true_class_has_f1_zero():
    y = np.array([1, 1, -1], dtype=float)
    c = np.array([1, 0, -1])
    out = classification_metrics(y, c, _proba(c))
    assert out["per_class_f1"][1] == 0.0


def test_only_finite_truth_is_scored_and_empty_is_nan():
    y = np.array([1, np.nan, -1], dtype=float)
    c = np.array([1, 1, 1])
    out = classification_metrics(y, c, _proba(c))
    assert out["n_scored"] == 2
    assert out["accuracy"] == pytest.approx(0.5)
    empty = classification_metrics(np.array([np.nan]), np.array([1]), _proba([1]))
    assert empty["n_scored"] == 0
    for key in ("accuracy", "bal_acc", "macro_f1", "log_loss"):
        assert math.isnan(empty[key])


def test_dir_acc_flat_share_follow_fr021a():
    move = np.array([0.02, -0.01, 0.0, 0.03, -0.02, 0.01, np.nan, 0.005])
    y = np.array([1, -1, 0, 1, -1, 0, np.nan, 0], dtype=float)
    c = np.array([1, 1, -1, 0, -1, 0, 1, 1])
    out = classification_metrics(y, c, _proba(c), move=move)
    # scored rows: all but index 6 -> 7; flat calls among them: idx 3, 5 -> 2/7
    assert out["flat_share"] == pytest.approx(2 / 7)
    # non-flat scored calls: idx 0 (+,+ hit), 1 (+,- miss), 2 (move 0 -> excluded), 4 (hit), 7 (hit)
    assert out["dir_acc"] == pytest.approx(3 / 4)
    assert out["n_dir_excluded"] == 1
    mask = np.isfinite(y) & (c != 0)
    ref, n_ex = directional_accuracy(move[mask], c[mask].astype(float))
    assert out["dir_acc"] == pytest.approx(ref) and out["n_dir_excluded"] == n_ex


def test_no_move_means_no_direction_keys():
    out = classification_metrics(Y, C, _proba(C))
    assert "dir_acc" not in out and "flat_share" not in out
