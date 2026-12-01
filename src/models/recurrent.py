"""Shared machinery for the RNN and LSTM forecasters (spec 005; research R1-R11).

``RecurrentForecaster`` implements the unified contract once; ``RNNForecaster`` and
``LSTMForecaster`` only supply the recurrent cell through ``_build_net``.

* Inputs: windows of the asset's own past log returns (FR-010). Other columns are ignored.
* Targets: ``r[t+h]`` for ``log_return``; ``sum(r[t+1..t+h])`` for ``price``, which is rebuilt as
  ``anchor * exp(r_hat)`` (FR-011, FR-012).
* Scalers are fit on the fit portion only and reused for validation and test (FR-014).
* Training: Adam + MSE, chronological unshuffled batches, gradient clipping, early stopping on a
  chronological validation tail with a target gap >= h, best weights restored (FR-016-FR-018).
* Uncertainty: ``sigma_r`` = validation RMSE in original units; normal intervals (FR-026-FR-028).
* Diagnostics: ``summary`` (TrainingSummary), including the collapse flag (FR-019, FR-029).
* CPU and float64 throughout; seeded from ``experiment.yaml`` (FR-020, FR-023).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, ClassVar, Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import _read, load_config, resolve_config_dir
from src.data.errors import ConfigError, NotFittedError
from src.data.transforms import StandardScaler
from src.models.base import BaseForecaster, Target
from src.models.sequence import (SequenceSamples, TrainingWindowTooShortError, make_samples,
                                 prediction_windows, split_samples)

__all__ = ["RecurrentConfig", "TrainingSummary", "RecurrentForecaster", "SequenceRegressor",
           "TrainingDivergedError", "TrainingWindowTooShortError", "load_recurrent_config"]

DTYPE = torch.float64
DEVICE = torch.device("cpu")


class TrainingDivergedError(RuntimeError):
    """The training loss became non-finite."""

    def __init__(self, epoch: int, loss: float):
        self.epoch = int(epoch)
        super().__init__(f"training diverged at epoch {epoch}: loss = {loss!r}")


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class RecurrentConfig:
    """Validated ``configs/models/<name>.yaml`` + overrides (data-model.md RecurrentConfig)."""

    n_layers: int
    hidden_size: int
    window: int
    dropout: float
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int
    min_delta: float
    grad_clip: float | None
    val_fraction: float
    min_fit_samples: int
    interval_level: float
    collapse_threshold: float
    seed: int


# YAML section of every field; ``seed`` is not in the model files (it comes from experiment.yaml).
_SECTIONS: dict[str, tuple[str, ...]] = {
    "architecture": ("n_layers", "hidden_size", "dropout"),
    "inputs": ("window",),
    "training": ("learning_rate", "batch_size", "max_epochs", "patience", "min_delta", "grad_clip",
                 "val_fraction", "min_fit_samples"),
    "uncertainty": ("interval_level",),
    "diagnostics": ("collapse_threshold",),
}

_INT_RULES: dict[str, tuple[int, int | None]] = {  # (min, max) inclusive
    "n_layers": (1, 3), "hidden_size": (1, None), "window": (1, None), "batch_size": (1, None),
    "max_epochs": (1, None), "patience": (1, None), "min_fit_samples": (1, None), "seed": (0, None),
}
# (low, high, low_inclusive, high_inclusive); None = unbounded
_FLOAT_RULES: dict[str, tuple[float | None, float | None, bool, bool]] = {
    "dropout": (0.0, 1.0, True, False),
    "learning_rate": (0.0, None, False, False),
    "min_delta": (0.0, None, True, False),
    "grad_clip": (0.0, None, False, False),
    "val_fraction": (0.0, 0.5, False, False),
    "interval_level": (0.0, 1.0, False, False),
    "collapse_threshold": (0.0, 1.0, True, False),
}
FIELDS = tuple(f.name for f in dataclasses.fields(RecurrentConfig))


def _range_text(field: str) -> str:
    if field in _INT_RULES:
        lo, hi = _INT_RULES[field]
        return f"an integer in [{lo}, {hi}]" if hi is not None else f"an integer >= {lo}"
    lo, hi, lo_inc, hi_inc = _FLOAT_RULES[field]
    left = ("[" if lo_inc else "(") + (str(lo) if lo is not None else "-inf")
    right = (str(hi) if hi is not None else "inf") + ("]" if hi_inc else ")")
    extra = " or null" if field == "grad_clip" else ""
    return f"a number in {left}, {right}{extra}"


def _validate(field: str, value: Any) -> Any:
    """Return the normalized value or raise ``ValueError`` describing the allowed range."""
    bad = ValueError(f"{field} must be {_range_text(field)}, got {value!r}")
    if field in _INT_RULES:
        lo, hi = _INT_RULES[field]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise bad
        if value < lo or (hi is not None and value > hi):
            raise bad
        return int(value)
    if field == "grad_clip" and value is None:
        return None
    lo, hi, lo_inc, hi_inc = _FLOAT_RULES[field]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise bad
    v = float(value)
    if not math.isfinite(v):
        raise bad
    if lo is not None and (v < lo or (v == lo and not lo_inc)):
        raise bad
    if hi is not None and (v > hi or (v == hi and not hi_inc)):
        raise bad
    return v


def load_recurrent_config(name: str, overrides: dict[str, Any] | None = None,
                          config_dir: str | Path | None = None) -> RecurrentConfig:
    """Read ``configs/models/<name>.yaml``, apply flat ``overrides`` and validate (FR-021, FR-022).

    YAML problems raise ``ConfigError`` naming the file and key; a bad override raises ``ValueError``
    naming the field; an unknown override raises ``TypeError``.
    """
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(FIELDS))
    if unknown:
        raise TypeError(f"unknown {name} hyperparameter(s) {unknown}; allowed: {list(FIELDS)}")
    cdir = resolve_config_dir(config_dir)
    file = f"models/{name}.yaml"
    content = _read(cdir, file)

    values: dict[str, Any] = {}
    extra_sections = sorted(set(content) - set(_SECTIONS))
    if extra_sections:
        raise ConfigError(f"{file}: {extra_sections[0]}: unknown key")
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
    return RecurrentConfig(**values)


# --------------------------------------------------------------------------- summary & network


@dataclass(frozen=True)
class TrainingSummary:
    """Diagnostics of one ``fit`` (data-model.md TrainingSummary)."""

    epochs_run: int
    best_epoch: int
    fit_loss: float
    val_loss: float
    stopped_early: bool
    n_fit: int
    n_val: int
    n_purged: int
    dropped_samples: int
    anchor_fallbacks: int
    sigma_r: float
    spread_ratio: float
    collapsed: bool


class SequenceRegressor(nn.Module):
    """A recurrent stack followed by a linear head on the last step's top hidden state.

    ``[B, L, 1] -> [B]``: ``o = c + V h(L)`` (guideline; FR-007/FR-008/FR-009, linear output).
    """

    def __init__(self, recurrent: nn.Module, hidden_size: int):
        super().__init__()
        self.recurrent = recurrent
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.recurrent(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@contextlib.contextmanager
def _deterministic() -> Iterator[None]:
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def _log_returns(close: pd.Series) -> np.ndarray:
    c = close.to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.where(c > 0, np.log(np.where(c > 0, c, 1.0)), np.nan)
    out = np.empty_like(lc)
    out[0] = np.nan
    out[1:] = lc[1:] - lc[:-1]
    return out


# --------------------------------------------------------------------------- forecaster


class RecurrentForecaster(BaseForecaster):
    """Abstract recurrent regressor; subclasses implement ``_build_net`` only."""

    name: ClassVar[str] = "recurrent"

    def __init__(self, target: Target, horizon: int, **overrides: Any):
        super().__init__(target, horizon, **overrides)
        self.config: RecurrentConfig = load_recurrent_config(self.name, overrides)
        self._summary: TrainingSummary | None = None

    # -- to implement -------------------------------------------------------
    def _build_net(self, cfg: RecurrentConfig) -> nn.Module:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- public -------------------------------------------------------------
    @property
    def summary(self) -> TrainingSummary:
        if not self._fitted or self._summary is None:
            raise NotFittedError(f"{type(self).__name__}.summary is available after fit()")
        return self._summary

    def fit(self, train_df: pd.DataFrame) -> "RecurrentForecaster":
        self._fitted = False
        self._summary = None
        cfg, h = self.config, self.horizon
        self._check_columns(train_df, "train_df")
        r = self._returns(train_df)

        samples = make_samples(r, window=cfg.window, horizon=h, target=self.target)
        split = split_samples(samples, val_fraction=cfg.val_fraction,
                              min_fit_samples=cfg.min_fit_samples, n_rows=len(train_df))

        x_scaler = StandardScaler(["r"]).fit(pd.DataFrame({"r": r[: split.last_fit_row + 1]}))
        y_scaler = StandardScaler(["y"]).fit(pd.DataFrame({"y": samples.y[split.fit]}))
        self._x_mu, self._x_sd = (float(x_scaler.params_["mean"]["r"]), float(x_scaler.params_["std"]["r"]))
        self._y_mu, self._y_sd = (float(y_scaler.params_["mean"]["y"]), float(y_scaler.params_["std"]["y"]))
        self._x_scaler, self._y_scaler = x_scaler, y_scaler

        with _deterministic(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            net = self._build_net(cfg).to(device=DEVICE, dtype=DTYPE)
            summary = self._train(net, samples, split)

        self._net = net.eval()
        self._z = NormalDist().inv_cdf(0.5 + cfg.interval_level / 2.0)
        keep = cfg.window + h
        self._tail_r = r[-keep:].copy()
        self._tail_close = (train_df["close"].to_numpy(dtype="float64")[-keep:].copy()
                            if "close" in train_df.columns else None)
        self._summary = summary
        self._fitted = True
        return self

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        self._check_columns(test_df, "test_df")
        cfg, h = self.config, self.horizon
        n, T = len(test_df), len(self._tail_r)

        if self._uses_log_return_column:
            r = np.concatenate([self._tail_r, test_df["log_return"].to_numpy(dtype="float64")])
        else:
            close = np.concatenate([self._tail_close, test_df["close"].to_numpy(dtype="float64")])
            r = _log_returns(pd.Series(close))
        d = T + np.arange(n) - h  # decision row of each test position (research R4)
        r_hat = self._forward(prediction_windows(r, d, window=cfg.window))
        sr, z = self._summary.sigma_r, self._z

        if self.target == "log_return":
            y_pred = r_hat
            sigma = np.full(n, sr)
            lower, upper = r_hat - z * sr, r_hat + z * sr
            fallbacks = 0
        else:
            close = np.concatenate([self._tail_close, test_df["close"].to_numpy(dtype="float64")])
            valid = np.isfinite(close) & (close > 0)
            last_valid = np.maximum.accumulate(np.where(valid, np.arange(close.size), -1))
            anchor_idx = last_valid[d]
            if np.any(anchor_idx < 0):
                raise ValueError("no positive close at or before the decision row; cannot rebuild the price")
            anchor = close[anchor_idx]
            fallbacks = int(np.sum(anchor_idx != d))
            y_pred = anchor * np.exp(r_hat)
            lower, upper = anchor * np.exp(r_hat - z * sr), anchor * np.exp(r_hat + z * sr)
            sigma = y_pred * sr
        self._summary = dataclasses.replace(self._summary, anchor_fallbacks=fallbacks)

        out = pd.DataFrame({"y_pred": y_pred, "sigma": sigma, "lower": lower, "upper": upper},
                           index=test_df.index)
        return self._finalize_output(out, test_df)

    # -- internals ----------------------------------------------------------
    def _check_columns(self, df: pd.DataFrame, name: str) -> None:
        if self.target_column not in df.columns:
            raise ValueError(f"{name} lacks the target column {self.target_column!r}")
        if "log_return" not in df.columns and "close" not in df.columns:
            raise ValueError(f"{name} needs a 'log_return' or 'close' column")
        if self.target == "price" and "close" not in df.columns:
            raise ValueError(f"{name} lacks the 'close' column needed to rebuild the price")
        if name == "test_df" and self._uses_log_return_column and "log_return" not in df.columns:
            raise ValueError("test_df lacks 'log_return' (the model was fitted on that column)")
        if name == "test_df" and not self._uses_log_return_column and "close" not in df.columns:
            raise ValueError("test_df lacks 'close' (the model was fitted on that column)")

    def _returns(self, train_df: pd.DataFrame) -> np.ndarray:
        self._uses_log_return_column = "log_return" in train_df.columns
        if self._uses_log_return_column:
            return train_df["log_return"].to_numpy(dtype="float64")
        return _log_returns(train_df["close"])

    def _scale_x(self, X: np.ndarray) -> torch.Tensor:
        Xs = (X - self._x_mu) / self._x_sd
        Xs = np.where(np.isfinite(Xs), Xs, 0.0)  # missing input -> training mean (research R5)
        return torch.as_tensor(Xs[:, :, None], dtype=DTYPE, device=DEVICE)

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """Network output for raw windows ``X`` [M, L], in original target units."""
        if X.shape[0] == 0:
            return np.empty(0)
        with _deterministic(), torch.no_grad():
            out = self._net(self._scale_x(X)).cpu().numpy()
        return self._y_mu + self._y_sd * out

    def _train(self, net: nn.Module, samples: SequenceSamples, split) -> TrainingSummary:
        cfg = self.config
        Xf, Xv = self._scale_x(samples.X[split.fit]), self._scale_x(samples.X[split.val])
        yf = torch.as_tensor((samples.y[split.fit] - self._y_mu) / self._y_sd, dtype=DTYPE)
        yv = torch.as_tensor((samples.y[split.val] - self._y_mu) / self._y_sd, dtype=DTYPE)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
        loss_fn = nn.MSELoss()
        n_fit = Xf.shape[0]

        best = (math.inf, 0, math.nan, None)  # val_loss, epoch, fit_loss, state
        wait, stopped_early, epoch = 0, False, 0
        for epoch in range(1, cfg.max_epochs + 1):
            net.train()
            for start in range(0, n_fit, cfg.batch_size):  # chronological, never shuffled
                xb, yb = Xf[start:start + cfg.batch_size], yf[start:start + cfg.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                if not torch.isfinite(loss):
                    raise TrainingDivergedError(epoch, float(loss.detach()))
                loss.backward()
                if cfg.grad_clip is not None:
                    nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                opt.step()
            net.eval()
            with torch.no_grad():
                fit_loss = float(loss_fn(net(Xf), yf))
                val_loss = float(loss_fn(net(Xv), yv))
            if not (math.isfinite(fit_loss) and math.isfinite(val_loss)):
                raise TrainingDivergedError(epoch, fit_loss if not math.isfinite(fit_loss) else val_loss)
            if val_loss < best[0] - cfg.min_delta:
                best = (val_loss, epoch, fit_loss, copy.deepcopy(net.state_dict()))
                wait = 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    stopped_early = epoch < cfg.max_epochs
                    break
        net.load_state_dict(best[3])
        net.eval()

        with torch.no_grad():
            yhat_val = self._y_mu + self._y_sd * net(Xv).cpu().numpy()
        y_val = samples.y[split.val]
        sigma_r = float(np.sqrt(np.mean((yhat_val - y_val) ** 2)))
        sd_y = float(np.std(y_val))
        ratio = float(np.std(yhat_val) / sd_y) if sd_y > 0 else 0.0
        return TrainingSummary(
            epochs_run=epoch, best_epoch=best[1], fit_loss=best[2], val_loss=best[0],
            stopped_early=stopped_early, n_fit=int(split.fit.size), n_val=int(split.val.size),
            n_purged=int(split.purged.size), dropped_samples=samples.dropped, anchor_fallbacks=0,
            sigma_r=sigma_r, spread_ratio=ratio, collapsed=ratio < cfg.collapse_threshold,
        )
