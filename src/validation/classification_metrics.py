"""Classification scores for the direction classifier (spec 010 FR-012, FR-021a; research R6, R7).

NumPy only (no new dependency). Classes are always ordered (−1 down, 0 flat, +1 up). Only rows
whose true class is finite are scored.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.validation.metrics import directional_accuracy

__all__ = ["classification_metrics", "confusion_matrix", "CLASS_ORDER", "LOG_LOSS_EPS"]

CLASS_ORDER = (-1, 0, 1)
LOG_LOSS_EPS = 1e-15


def confusion_matrix(y_true: Any, y_class: Any) -> np.ndarray:
    """3×3 counts: rows = true class, columns = predicted class, order (−1, 0, +1)."""
    y = np.asarray(y_true, dtype="float64")
    c = np.asarray(y_class, dtype="float64")
    ok = np.isfinite(y) & np.isfinite(c)
    out = np.zeros((3, 3), dtype=np.int64)
    np.add.at(out, ((y[ok] + 1).astype(int), (c[ok] + 1).astype(int)), 1)
    return out


def _safe_div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def classification_metrics(y_true: Any, y_class: Any, proba: Any, *, move: Any = None) -> dict[str, Any]:
    """Scores on rows with a finite ``y_true``; see contracts/classification_validation.md."""
    y = np.asarray(y_true, dtype="float64")
    c = np.asarray(y_class, dtype="float64")
    p = np.asarray(proba, dtype="float64").reshape(-1, 3)
    scored = np.isfinite(y)
    n = int(scored.sum())
    cm = confusion_matrix(y[scored], c[scored])
    true_counts = cm.sum(axis=1)
    pred_counts = cm.sum(axis=0)
    nan = float("nan")
    out: dict[str, Any] = {"n_scored": n, "confusion": cm,
                           "class_counts_true": tuple(int(v) for v in true_counts),
                           "class_counts_pred": tuple(int(v) for v in pred_counts)}
    if n == 0:
        out.update(accuracy=nan, bal_acc=nan, macro_f1=nan, log_loss=nan, per_class_f1=(nan, nan, nan))
    else:
        tp = np.diag(cm).astype("float64")
        out["accuracy"] = float(tp.sum() / n)
        present = true_counts > 0
        out["bal_acc"] = float(np.mean(tp[present] / true_counts[present]))
        f1 = []
        for k in range(3):
            if true_counts[k] == 0 and pred_counts[k] == 0:
                f1.append(nan)
                continue
            prec = _safe_div(tp[k], pred_counts[k])
            rec = _safe_div(tp[k], true_counts[k])
            prec, rec = (0.0 if np.isnan(prec) else prec), (0.0 if np.isnan(rec) else rec)
            f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
        out["per_class_f1"] = tuple(float(v) for v in f1)
        defined = [v for v in f1 if not np.isnan(v)]
        out["macro_f1"] = float(np.mean(defined)) if defined else nan
        idx = (y[scored] + 1).astype(int)
        p_true = p[scored][np.arange(n), idx]
        out["log_loss"] = float(np.mean(-np.log(np.maximum(p_true, LOG_LOSS_EPS))))

    if move is not None:
        m = np.asarray(move, dtype="float64")
        calls = scored & (c != 0)
        out["flat_share"] = float(_safe_div(float((scored & (c == 0)).sum()), float(n)))
        if calls.any():
            out["dir_acc"], out["n_dir_excluded"] = directional_accuracy(m[calls], c[calls])
        else:
            out["dir_acc"], out["n_dir_excluded"] = nan, 0
    return out
