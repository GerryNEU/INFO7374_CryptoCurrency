"""Softmax direction classifiers: down / flat / up over the next ``h`` bars (spec 010; research R1–R4).

This is the direction-classification extension of constitution 2.1.0 §III: a separately declared
contract, ``DirectionClassifier``, whose ``predict`` returns exactly ``p_down``, ``p_flat``, ``p_up``
(probabilities summing to 1) and ``y_class`` (−1, 0, +1). It obeys the same information-set rule as
``BaseForecaster`` (row *i* uses only training data and test rows ``<= i − h``), checked by
``check_classifier_conformance``.

* Labels (research R2): the move of a sample decided at row ``t`` is ``Σ r[t+1..t+h]`` (from
  ``make_samples(target="price")``, which never builds a target beyond the training window). It is
  "up" above the flat band ``b = k · σ_train · √h``, "down" below ``−b`` and "flat" otherwise (the
  edge counts as flat). ``σ_train`` comes from the training window only.
* Model (research R3): an ``nn.RNN`` / ``nn.LSTM`` stack with a linear head giving three logits;
  softmax at predict time, weighted cross-entropy for training. The 005 regressors are untouched
  (FR-007); their windowing, scaling, seeding and early-stopping conventions are reused.
* Hyperparameters: ``configs/models/{rnn_dir,lstm_dir}.yaml``; the seed comes from ``experiment.yaml``.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import ExperimentCfg, _read, load_config, resolve_config_dir
from src.data.errors import ConfigError, NotFittedError
from src.data.transforms import StandardScaler
from src.models.recurrent import (DEVICE, DTYPE, TrainingDivergedError, _deterministic,
                                  _log_returns)
from src.models.recurrent import _validate as _validate_recurrent
from src.models.sequence import (TrainingWindowTooShortError, make_samples, prediction_windows,
                                 split_samples)
from src.seed import set_seed

__all__ = [
    "CLASSES", "CLASS_COLUMNS", "OUTPUT_COLUMNS", "DIRECTION_FIELDS", "DirectionConfig",
    "load_direction_config", "flat_band", "direction_labels", "ClassifierSummary",
    "DirectionClassifier", "RecurrentDirectionClassifier", "RNNDirectionClassifier",
    "LSTMDirectionClassifier", "SequenceClassifier", "check_classifier_conformance",
    "classes_from_proba", "TrainingDivergedError", "TrainingWindowTooShortError",
]

CLASSES: tuple[int, int, int] = (-1, 0, 1)
CLASS_COLUMNS: tuple[str, str, str] = ("p_down", "p_flat", "p_up")
OUTPUT_COLUMNS: tuple[str, ...] = (*CLASS_COLUMNS, "y_class")
TIE_TOL = 1e-12          # top two probabilities closer than this -> flat (research R4)
SUM_TOL = 1e-9           # probabilities must sum to 1 within this (contracts/classifier.md)
WEIGHTINGS = ("inverse_frequency", "none")

# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class DirectionConfig:
    """Validated ``configs/models/<name>.yaml`` + overrides (data-model.md DirectionConfig)."""

    n_layers: int
    hidden_size: int
    dropout: float
    window: int
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int
    min_delta: float
    grad_clip: float | None
    val_fraction: float
    min_fit_samples: int
    class_weighting: str
    band_k: float
    collapse_share: float
    seed: int


_SECTIONS: dict[str, tuple[str, ...]] = {
    "architecture": ("n_layers", "hidden_size", "dropout"),
    "inputs": ("window",),
    "training": ("learning_rate", "batch_size", "max_epochs", "patience", "min_delta", "grad_clip",
                 "val_fraction", "min_fit_samples", "class_weighting"),
    "labels": ("band_k",),
    "diagnostics": ("collapse_share",),
}
DIRECTION_FIELDS = tuple(f.name for f in dataclasses.fields(DirectionConfig))


def _number(value: Any) -> bool:
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _validate(field: str, value: Any) -> Any:
    """Normalized value or ``ValueError`` naming the field and its allowed range."""
    if field == "class_weighting":
        if value not in WEIGHTINGS:
            raise ValueError(f"class_weighting must be one of {WEIGHTINGS}, got {value!r}")
        return str(value)
    if field == "band_k":
        if not _number(value) or not 0.0 <= float(value) <= 5.0:
            raise ValueError(f"band_k must be a number in [0, 5], got {value!r}")
        return float(value)
    if field == "collapse_share":
        if not _number(value) or not 1.0 / 3.0 < float(value) <= 1.0:
            raise ValueError(f"collapse_share must be a number in (1/3, 1], got {value!r}")
        return float(value)
    return _validate_recurrent(field, value)   # the 005 rules (int/float ranges, grad_clip null)


def load_direction_config(name: str, overrides: dict[str, Any] | None = None,
                          config_dir: str | Path | None = None) -> DirectionConfig:
    """Read ``configs/models/<name>.yaml``, apply flat ``overrides`` and validate.

    YAML problems raise ``ConfigError`` naming the file and key; a bad override raises
    ``ValueError`` naming the field; an unknown override raises ``TypeError``.
    """
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(DIRECTION_FIELDS))
    if unknown:
        raise TypeError(f"unknown {name} hyperparameter(s) {unknown}; allowed: {list(DIRECTION_FIELDS)}")
    cdir = resolve_config_dir(config_dir)
    file = f"models/{name}.yaml"
    content = _read(cdir, file)

    extra_sections = sorted(set(content) - set(_SECTIONS))
    if extra_sections:
        raise ConfigError(f"{file}: {extra_sections[0]}: unknown key")
    values: dict[str, Any] = {}
    for section, keys in _SECTIONS.items():
        node = content.get(section)
        if not isinstance(node, dict):
            raise ConfigError(f"{file}: {section}: missing or not a mapping")
        extra = sorted(set(node) - set(keys))
        if extra:
            raise ConfigError(f"{file}: {section}.{extra[0]}: unknown key")
        for key in keys:
            if key not in node:
                raise ConfigError(f"{file}: {section}.{key}: missing")
            try:
                values[key] = _validate(key, node[key])
            except ValueError as exc:
                raise ConfigError(f"{file}: {section}.{key}: {exc}") from exc

    values["seed"] = load_config(cdir).experiment.seed
    for key, value in overrides.items():
        values[key] = _validate(key, value)
    return DirectionConfig(**values)


# --------------------------------------------------------------------------- labels


def flat_band(train_returns: np.ndarray, *, k: float, horizon: int) -> float:
    """``k · nanstd(r, ddof=1) · √h``; 0 with a warning when σ is 0 or not finite (research R2)."""
    if not _number(k) or k < 0:
        raise ValueError(f"band_k must be a number >= 0, got {k!r}")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
    r = np.asarray(train_returns, dtype="float64")
    finite = r[np.isfinite(r)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sigma = float(np.std(finite, ddof=1)) if finite.size >= 2 else float("nan")
    if not math.isfinite(sigma) or sigma == 0.0:
        warnings.warn("zero-variance training window: flat band is 0, so every non-zero move is "
                      "up or down", UserWarning, stacklevel=2)
        return 0.0
    return float(k) * sigma * math.sqrt(int(horizon))


def direction_labels(move: np.ndarray, band: float) -> np.ndarray:
    """+1 above ``band``, −1 below ``−band``, 0 otherwise (the edge is flat); NaN stays NaN."""
    if not _number(band) or band < 0:
        raise ValueError(f"band must be a number >= 0, got {band!r}")
    m = np.asarray(move, dtype="float64")
    out = np.where(m > band, 1.0, np.where(m < -band, -1.0, 0.0))
    return np.where(np.isnan(m), np.nan, out)


def classes_from_proba(p: np.ndarray) -> np.ndarray:
    """Argmax class in {−1, 0, +1} for ``p`` [N, 3]; 0 when the top two differ by < ``TIE_TOL``."""
    p = np.asarray(p, dtype="float64")
    if p.shape[0] == 0:
        return np.empty(0, dtype=np.int8)
    order = np.sort(p, axis=1)
    tie = (order[:, -1] - order[:, -2]) < TIE_TOL
    cls = np.asarray(CLASSES)[np.argmax(p, axis=1)]
    return np.where(tie, 0, cls).astype(np.int8)


# --------------------------------------------------------------------------- summary & contract


@dataclass(frozen=True)
class ClassifierSummary:
    """Diagnostics of one ``fit`` (data-model.md ClassifierSummary)."""

    epochs_run: int
    best_epoch: int
    fit_loss: float
    val_loss: float
    stopped_early: bool
    n_fit: int
    n_val: int
    n_purged: int
    dropped_samples: int
    band: float
    sigma_train: float
    class_counts_fit: tuple[int, int, int]
    class_weights: tuple[float, float, float]
    missing_classes: tuple[int, ...]


class DirectionClassifier(ABC):
    """The declared direction-classifier contract (constitution 2.1.0 §III, contracts/classifier.md)."""

    name: ClassVar[str] = "direction"
    target: ClassVar[str] = "direction"

    def __init__(self, horizon: int, **hyperparams: Any):
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
        self.horizon: int = int(horizon)
        self.hyperparams: dict[str, Any] = dict(hyperparams)
        self._fitted = False
        self._band: float | None = None
        self._summary: ClassifierSummary | None = None

    @classmethod
    def from_config(cls, exp_cfg: ExperimentCfg | None = None, **hyperparams: Any):
        """Build the classifier with ``horizon`` from ``configs/experiment.yaml``."""
        exp_cfg = exp_cfg or load_config().experiment
        return cls(exp_cfg.horizon, **hyperparams)

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def band_(self) -> float:
        if not self._fitted or self._band is None:
            raise NotFittedError(f"{type(self).__name__}.band_ is available after fit()")
        return self._band

    @property
    def summary(self) -> ClassifierSummary:
        if not self._fitted or self._summary is None:
            raise NotFittedError(f"{type(self).__name__}.summary is available after fit()")
        return self._summary

    @property
    def band_k(self) -> float:
        return float(getattr(self, "config").band_k)

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "DirectionClassifier": ...

    @abstractmethod
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__}.predict() called before fit()")

    def _finalize_output(self, proba: np.ndarray, test_df: pd.DataFrame) -> pd.DataFrame:
        """The direction prediction frame (data-model.md): probabilities, class and attrs."""
        p = np.asarray(proba, dtype="float64").reshape(-1, 3)
        if p.shape[0] != len(test_df):
            raise ValueError("one probability row per test row is required")
        out = pd.DataFrame(p, index=test_df.index, columns=list(CLASS_COLUMNS))
        out["y_class"] = classes_from_proba(p)
        out.attrs = {"model": self.name, "target": "direction", "horizon": self.horizon,
                     "band_k": self.band_k}
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}(horizon={self.horizon})"


# --------------------------------------------------------------------------- recurrent classifiers


class SequenceClassifier(nn.Module):
    """A recurrent stack followed by a linear head on the last step: ``[B, L, 1] -> [B, 3]`` logits.

    ``o = c + V h(L)`` as in the guideline; the softmax over the three logits is applied at predict
    time and inside ``CrossEntropyLoss`` during training.
    """

    def __init__(self, recurrent: nn.Module, hidden_size: int):
        super().__init__()
        self.recurrent = recurrent
        self.head = nn.Linear(hidden_size, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.recurrent(x)
        return self.head(out[:, -1, :])


class RecurrentDirectionClassifier(DirectionClassifier):
    """Shared RNN/LSTM classifier; subclasses implement ``_build_net`` only."""

    name: ClassVar[str] = "recurrent_dir"

    def __init__(self, horizon: int, **overrides: Any):
        super().__init__(horizon, **overrides)
        self.config: DirectionConfig = load_direction_config(self.name, overrides)

    def _build_net(self, cfg: DirectionConfig) -> nn.Module:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- public -------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "RecurrentDirectionClassifier":
        self._fitted = False
        self._summary = None
        self._band = None
        cfg, h = self.config, self.horizon
        self._check_columns(train_df, "train_df")
        r = self._returns(train_df)

        band = flat_band(r, k=cfg.band_k, horizon=h)
        samples = make_samples(r, window=cfg.window, horizon=h, target="price")  # y = Σ r[t+1..t+h]
        split = split_samples(samples, val_fraction=cfg.val_fraction,
                              min_fit_samples=cfg.min_fit_samples, n_rows=len(train_df))
        labels = direction_labels(samples.y, band)
        idx = (labels + 1).astype(np.int64)   # class index 0, 1, 2 for −1, 0, +1

        x_scaler = StandardScaler(["r"]).fit(pd.DataFrame({"r": r[: split.last_fit_row + 1]}))
        self._x_mu = float(x_scaler.params_["mean"]["r"])
        self._x_sd = float(x_scaler.params_["std"]["r"])

        counts = tuple(int((idx[split.fit] == c).sum()) for c in range(3))
        missing = tuple(CLASSES[c] for c in range(3) if counts[c] == 0)
        if cfg.class_weighting == "inverse_frequency":
            n_fit = int(split.fit.size)
            weights = tuple(n_fit / (3.0 * n) if n > 0 else 0.0 for n in counts)
        else:
            weights = (1.0, 1.0, 1.0)
        if missing:
            names = {-1: "down", 0: "flat", 1: "up"}
            warnings.warn(f"{self.name}: class(es) {', '.join(names[c] for c in missing)} never occur "
                          f"in the training labels (band {band:.6g}); they can only be predicted "
                          f"through the probabilities", UserWarning, stacklevel=2)

        with _deterministic(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            net = self._build_net(cfg).to(device=DEVICE, dtype=DTYPE)
            loop = self._train(net, samples.X, idx, split, weights)

        self._net = net.eval()
        self._tail_r = r[-(cfg.window + h):].copy()
        self._band = band
        finite = r[np.isfinite(r)]
        sigma = float(np.std(finite, ddof=1)) if finite.size >= 2 else float("nan")
        self._summary = ClassifierSummary(
            **loop, n_fit=int(split.fit.size), n_val=int(split.val.size),
            n_purged=int(split.purged.size), dropped_samples=samples.dropped, band=band,
            sigma_train=sigma, class_counts_fit=counts, class_weights=weights, missing_classes=missing,
        )
        self._fitted = True
        return self

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        self._check_columns(test_df, "test_df")
        cfg, h = self.config, self.horizon
        n, T = len(test_df), len(self._tail_r)
        if self._uses_log_return_column:
            test_r = test_df["log_return"].to_numpy(dtype="float64")
        else:
            close = test_df["close"].to_numpy(dtype="float64")
            # first test return needs the last training close; it is in the tail via log returns
            test_r = _log_returns(pd.Series(np.concatenate([[self._last_close], close])))[1:]
        r = np.concatenate([self._tail_r, test_r])
        d = T + np.arange(n) - h   # decision row of each test position (research R4)
        proba = self._proba(prediction_windows(r, d, window=cfg.window))
        return self._finalize_output(proba, test_df)

    # -- internals ----------------------------------------------------------
    def _check_columns(self, df: pd.DataFrame, name: str) -> None:
        if "log_return" not in df.columns and "close" not in df.columns:
            raise ValueError(f"{name} needs a 'log_return' or 'close' column")
        if name == "test_df" and self._uses_log_return_column and "log_return" not in df.columns:
            raise ValueError("test_df lacks 'log_return' (the model was fitted on that column)")
        if name == "test_df" and not self._uses_log_return_column and "close" not in df.columns:
            raise ValueError("test_df lacks 'close' (the model was fitted on that column)")

    def _returns(self, train_df: pd.DataFrame) -> np.ndarray:
        self._uses_log_return_column = "log_return" in train_df.columns
        if self._uses_log_return_column:
            return train_df["log_return"].to_numpy(dtype="float64")
        close = train_df["close"].to_numpy(dtype="float64")
        self._last_close = float(close[-1])
        return _log_returns(train_df["close"])

    def _scale_x(self, X: np.ndarray) -> torch.Tensor:
        Xs = (X - self._x_mu) / self._x_sd
        Xs = np.where(np.isfinite(Xs), Xs, 0.0)   # missing input -> training mean (as in 005)
        return torch.as_tensor(Xs[:, :, None], dtype=DTYPE, device=DEVICE)

    def _proba(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.empty((0, 3))
        with _deterministic(), torch.no_grad():
            logits = self._net(self._scale_x(X))
            p = torch.softmax(logits, dim=1).cpu().numpy()
        return p / p.sum(axis=1, keepdims=True)

    def _train(self, net: nn.Module, X: np.ndarray, idx: np.ndarray, split,
               weights: tuple[float, float, float]) -> dict[str, Any]:
        cfg = self.config
        Xf, Xv = self._scale_x(X[split.fit]), self._scale_x(X[split.val])
        yf = torch.as_tensor(idx[split.fit], dtype=torch.long)
        yv = torch.as_tensor(idx[split.val], dtype=torch.long)
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=DTYPE))
        opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
        n_fit = Xf.shape[0]

        def loss_of(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            # a batch whose classes all have weight 0 has an undefined weighted mean: count it as 0
            w = loss_fn.weight[yb]
            if float(w.sum()) == 0.0:
                return (net(xb) * 0.0).sum()
            return loss_fn(net(xb), yb)

        best = (math.inf, 0, math.nan, None)   # val_loss, epoch, fit_loss, state
        wait, stopped_early, epoch = 0, False, 0
        for epoch in range(1, cfg.max_epochs + 1):
            net.train()
            for start in range(0, n_fit, cfg.batch_size):   # chronological, never shuffled
                xb, yb = Xf[start:start + cfg.batch_size], yf[start:start + cfg.batch_size]
                opt.zero_grad()
                loss = loss_of(xb, yb)
                if not torch.isfinite(loss):
                    raise TrainingDivergedError(epoch, float(loss.detach()))
                loss.backward()
                if cfg.grad_clip is not None:
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                opt.step()
            net.eval()
            with torch.no_grad():
                fit_loss = float(loss_of(Xf, yf))
                val_loss = float(loss_of(Xv, yv))
            if not (math.isfinite(fit_loss) and math.isfinite(val_loss)):
                raise TrainingDivergedError(epoch, fit_loss if not math.isfinite(fit_loss) else val_loss)
            if best[3] is None or val_loss < best[0] - cfg.min_delta:
                best = (val_loss, epoch, fit_loss, copy.deepcopy(net.state_dict()))
                wait = 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    stopped_early = epoch < cfg.max_epochs
                    break
        net.load_state_dict(best[3])
        net.eval()
        return {"epochs_run": epoch, "best_epoch": best[1], "fit_loss": best[2], "val_loss": best[0],
                "stopped_early": stopped_early}


class RNNDirectionClassifier(RecurrentDirectionClassifier):
    """Elman RNN (``nn.RNN``, tanh) direction classifier; ``configs/models/rnn_dir.yaml``."""

    name = "rnn_dir"

    def _build_net(self, cfg: DirectionConfig) -> nn.Module:
        cell = nn.RNN(input_size=1, hidden_size=cfg.hidden_size, num_layers=cfg.n_layers,
                      nonlinearity="tanh", dropout=cfg.dropout if cfg.n_layers > 1 else 0.0,
                      batch_first=True)
        return SequenceClassifier(cell, cfg.hidden_size)


class LSTMDirectionClassifier(RecurrentDirectionClassifier):
    """LSTM direction classifier; ``configs/models/lstm_dir.yaml``."""

    name = "lstm_dir"

    def _build_net(self, cfg: DirectionConfig) -> nn.Module:
        cell = nn.LSTM(input_size=1, hidden_size=cfg.hidden_size, num_layers=cfg.n_layers,
                       dropout=cfg.dropout if cfg.n_layers > 1 else 0.0, batch_first=True)
        return SequenceClassifier(cell, cfg.hidden_size)


# --------------------------------------------------------------------------- conformance


def _check_classifier_output(out: Any, model: DirectionClassifier, test_df: pd.DataFrame) -> None:
    if not isinstance(out, pd.DataFrame):
        raise AssertionError(f"{model!r}: predict must return a DataFrame, got {type(out).__name__}")
    if not out.index.equals(test_df.index):
        raise AssertionError(f"{model!r}: output index must equal test_df.index")
    if list(out.columns) != list(OUTPUT_COLUMNS):
        raise AssertionError(f"{model!r}: columns must be exactly {list(OUTPUT_COLUMNS)}, "
                             f"got {list(out.columns)}")
    expected = {"model": model.name, "target": "direction", "horizon": model.horizon,
                "band_k": model.band_k}
    if out.attrs != expected:
        raise AssertionError(f"{model!r}: attrs must be {expected}, got {out.attrs}")
    p = out[list(CLASS_COLUMNS)].to_numpy(dtype="float64")
    if not np.all(np.isfinite(p)) or (p < 0).any() or (p > 1).any():
        raise AssertionError(f"{model!r}: probabilities must be finite and in [0, 1]")
    if np.max(np.abs(p.sum(axis=1) - 1.0), initial=0.0) > SUM_TOL:
        raise AssertionError(f"{model!r}: probabilities must sum to 1 within {SUM_TOL}")
    if not np.array_equal(out["y_class"].to_numpy(), classes_from_proba(p)):
        raise AssertionError(f"{model!r}: y_class must be the argmax class (flat on a tie)")


def check_classifier_conformance(model: DirectionClassifier, train_df: pd.DataFrame,
                                 test_df: pd.DataFrame, *, n_probe: int = 5,
                                 seed: int | None = None) -> None:
    """Raise ``AssertionError`` naming the first contract violation. ``model`` must be unfitted."""
    if not isinstance(model, DirectionClassifier):
        raise AssertionError(f"{model!r} does not subclass DirectionClassifier")
    if model.is_fitted:
        raise AssertionError(f"{model!r}: pass an unfitted model to check_classifier_conformance")
    if not (train_df.index.max() < test_df.index.min()):
        raise AssertionError("train_df must end before test_df starts")

    # 1. predict before fit
    try:
        model.predict(test_df.copy(deep=True))
    except NotFittedError:
        pass
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"{model!r}: predict before fit must raise NotFittedError, "
                             f"raised {type(exc).__name__}: {exc}") from exc
    else:
        raise AssertionError(f"{model!r}: predict before fit must raise NotFittedError")

    # 2-4. schema, attrs, probabilities, class, no mutation
    model.fit(train_df.copy(deep=True))
    snapshot = test_df.copy(deep=True)
    out = model.predict(test_df)
    if not test_df.equals(snapshot):
        raise AssertionError(f"{model!r}: predict must not mutate test_df")
    _check_classifier_output(out, model, test_df)

    # 5. perturbation leakage: output at position i may only use test rows <= i - h
    seed = load_config().experiment.seed if seed is None else seed
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n, h = len(test_df), model.horizon
    probes = set(rng.choice(n, size=min(n_probe, n), replace=False).tolist())
    probes |= {p for p in (0, h - 1, h, n - 1) if 0 <= p < n}
    numeric = [c for c in test_df.columns if pd.api.types.is_numeric_dtype(test_df[c])]
    col_pos = [test_df.columns.get_loc(c) for c in numeric]
    ref = out.to_numpy(dtype="float64")
    for i in sorted(probes):
        cut = max(i - h + 1, 0)
        perturbed = test_df.copy(deep=True)
        block = perturbed.iloc[cut:, col_pos].to_numpy(dtype="float64")
        noise = rng.normal(0.0, 1.0, block.shape) * (np.nan_to_num(np.abs(block)) + 1.0) * 5.0
        perturbed.iloc[cut:, col_pos] = block + noise
        got = model.predict(perturbed).to_numpy(dtype="float64")[i]
        if not np.allclose(got, ref[i], atol=1e-12, rtol=0.0, equal_nan=True):
            raise AssertionError(
                f"{model!r}: information leak - the output at {test_df.index[i].date()} (position {i}) "
                f"changed when test rows from position {cut} on were perturbed; it may only use test "
                f"rows up to position {i - h}"
            )
