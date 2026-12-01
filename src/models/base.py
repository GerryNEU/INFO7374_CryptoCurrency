"""Unified forecaster contract shared by GARCH, Kalman, RNN and LSTM (contracts/forecaster.md).

Every model:

* is built with ``target`` ("price" -> column ``close``, "log_return" -> column ``log_return``) and
  ``horizon`` (>= 1, normally from ``configs/experiment.yaml`` via ``from_config``);
* implements ``fit(train_df) -> self`` and ``predict(test_df) -> DataFrame``;
* returns a frame indexed by ``test_df.index`` with ``y_pred`` (+ optional ``sigma``, ``lower``,
  ``upper``) and ``attrs = {"model", "target", "horizon"}``;
* obeys the information-set rule: ``y_pred`` at test position *i* may use ``train_df`` and only the
  test rows at positions ``<= i - horizon``.

``check_conformance`` verifies all of this, including a perturbation leakage test.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd

from src.config import ExperimentCfg, load_config
from src.data.errors import NotFittedError
from src.seed import set_seed

__all__ = ["Target", "TARGET_COLUMN", "OPTIONAL_COLUMNS", "BaseForecaster", "NotFittedError",
           "check_conformance"]

Target = Literal["price", "log_return"]
TARGET_COLUMN: dict[str, str] = {"price": "close", "log_return": "log_return"}
OPTIONAL_COLUMNS: tuple[str, ...] = ("sigma", "lower", "upper")
ALLOWED_COLUMNS = frozenset(("y_pred", *OPTIONAL_COLUMNS))


class BaseForecaster(ABC):
    name: ClassVar[str] = "base"

    def __init__(self, target: Target, horizon: int, **hyperparams: Any):
        if target not in TARGET_COLUMN:
            raise ValueError(f"target must be one of {tuple(TARGET_COLUMN)}, got {target!r}")
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
        self.target: Target = target
        self.horizon: int = int(horizon)
        self.hyperparams: dict[str, Any] = dict(hyperparams)
        self._fitted = False

    @classmethod
    def from_config(cls, target: Target, exp_cfg: ExperimentCfg | None = None, **hyperparams: Any):
        """Build the model with ``horizon`` from ``configs/experiment.yaml`` (FR-024)."""
        exp_cfg = exp_cfg or load_config().experiment
        return cls(target, exp_cfg.horizon, **hyperparams)

    @property
    def target_column(self) -> str:
        return TARGET_COLUMN[self.target]

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseForecaster": ...

    @abstractmethod
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__}.predict() called before fit()")

    def _finalize_output(self, out: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        """Validate the forecast-table schema and stamp ``attrs``."""
        out = out.copy()
        if not out.index.equals(test_df.index):
            raise ValueError("forecast index must equal test_df.index")
        extra = set(out.columns) - ALLOWED_COLUMNS
        if "y_pred" not in out.columns or extra:
            raise ValueError(f"forecast columns must be y_pred plus {OPTIONAL_COLUMNS}; got {list(out.columns)}")
        out = out.astype("float64")
        out.attrs = {"model": self.name, "target": self.target, "horizon": self.horizon}
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}(target={self.target!r}, horizon={self.horizon})"


def _check_output(out: Any, model: BaseForecaster, test_df: pd.DataFrame) -> None:
    if not isinstance(out, pd.DataFrame):
        raise AssertionError(f"{model!r}: predict must return a DataFrame, got {type(out).__name__}")
    if not out.index.equals(test_df.index):
        raise AssertionError(f"{model!r}: forecast index must equal test_df.index")
    if "y_pred" not in out.columns:
        raise AssertionError(f"{model!r}: required column 'y_pred' is missing")
    extra = sorted(set(out.columns) - ALLOWED_COLUMNS)
    if extra:
        raise AssertionError(f"{model!r}: unexpected column(s) {extra}; allowed: y_pred, {OPTIONAL_COLUMNS}")
    expected = {"model": model.name, "target": model.target, "horizon": model.horizon}
    if out.attrs != expected:
        raise AssertionError(f"{model!r}: attrs must be {expected}, got {out.attrs}")


def _same(a: float, b: float) -> bool:
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(abs(a - b) <= 1e-12)


def check_conformance(model: BaseForecaster, train_df: pd.DataFrame, test_df: pd.DataFrame, *,
                      n_probe: int = 5, seed: int | None = None) -> None:
    """Raise ``AssertionError`` describing the first contract violation. ``model`` must be unfitted."""
    if not isinstance(model, BaseForecaster):
        raise AssertionError(f"{model!r} does not subclass BaseForecaster")
    if model.is_fitted:
        raise AssertionError(f"{model!r}: pass an unfitted model to check_conformance")
    if not (train_df.index.max() < test_df.index.min()):
        raise AssertionError("train_df must end before test_df starts")
    for name, frame in (("train_df", train_df), ("test_df", test_df)):
        if model.target_column not in frame.columns:
            raise AssertionError(f"{name} lacks target column {model.target_column!r}")

    # 1. predict before fit
    try:
        model.predict(test_df.copy(deep=True))
    except NotFittedError:
        pass
    except Exception as exc:  # noqa: BLE001 - report what was raised instead
        raise AssertionError(f"{model!r}: predict before fit must raise NotFittedError, "
                             f"raised {type(exc).__name__}: {exc}") from exc
    else:
        raise AssertionError(f"{model!r}: predict before fit must raise NotFittedError")

    # 2. schema, attrs, no mutation
    model.fit(train_df.copy(deep=True))
    snapshot = test_df.copy(deep=True)
    out = model.predict(test_df)
    if not test_df.equals(snapshot):
        raise AssertionError(f"{model!r}: predict must not mutate test_df")
    _check_output(out, model, test_df)

    # 3. perturbation leakage test
    seed = load_config().experiment.seed if seed is None else seed
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n, h = len(test_df), model.horizon
    probes = set(rng.choice(n, size=min(n_probe, n), replace=False).tolist())
    probes |= {p for p in (0, h - 1, h, n - 1) if 0 <= p < n}
    numeric = [c for c in test_df.columns if pd.api.types.is_numeric_dtype(test_df[c])]
    col_pos = [test_df.columns.get_loc(c) for c in numeric]
    for i in sorted(probes):
        cut = max(i - h + 1, 0)
        perturbed = test_df.copy(deep=True)
        block = perturbed.iloc[cut:, col_pos].to_numpy(dtype="float64")
        noise = rng.normal(0.0, 1.0, block.shape) * (np.nan_to_num(np.abs(block)) + 1.0) * 5.0
        perturbed.iloc[cut:, col_pos] = block + noise
        got = float(model.predict(perturbed)["y_pred"].iloc[i])
        ref = float(out["y_pred"].iloc[i])
        if not _same(got, ref):
            raise AssertionError(
                f"{model!r}: information leak - y_pred at {test_df.index[i].date()} (position {i}) "
                f"changed from {ref!r} to {got!r} when test rows from position {cut} on were perturbed; "
                f"it may only use test rows up to position {i - h}"
            )
