"""Volatility baselines for scoring GARCH's ``sigma`` (spec 011, issue #17).

Two causal, zero-mean variance forecasts. Each predicts the variance of the log return of day
``t + 1`` from returns up to day ``t``:

* **rolling**: ``v_{t+1} = mean(r_{t-w+1}^2, ..., r_t^2)`` over the last ``w`` rows
  (missing returns are skipped);
* **EWMA** (RiskMetrics): ``v_{t+1} = lambda * v_t + (1 - lambda) * r_t^2``, seeded with the mean
  squared return of the first ``ewma_init_obs`` training returns; a missing return leaves ``v``
  unchanged.

Both have a flat term structure, so the forecast for row ``i`` made at origin ``i - h`` is the
one-step forecast at the origin. That matches GARCH's ``sigma`` for the log-return target, which is
the one-day volatility of row ``i`` given information up to ``i - h`` (``src/models/garch.py``).

They follow the unified forecaster contract (constitution III): ``predict`` returns ``y_pred``
(the zero mean) and ``sigma`` (the square root of the variance forecast), so they run through
``walk_forward`` on the same folds as GARCH. They only support the ``log_return`` target. Like the
naive baseline in ``src/validation/compare.py`` they are built directly, not through the registry,
so they never appear in the UI or in the 009 grid.

Settings come from ``configs/volatility.yaml`` (constitution V).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import yaml

from src.config import resolve_config_dir
from src.data.errors import ConfigError
from src.models.base import BaseForecaster, Target

__all__ = ["BaselineConfig", "EvaluationConfig", "VolatilityConfig", "load_volatility_config",
           "VarianceFitError", "RollingVarianceForecaster", "EwmaVarianceForecaster",
           "rolling_variance", "ewma_variance", "BASELINE_CLASSES"]

CONFIG_FILE = "volatility.yaml"


class VarianceFitError(ValueError):
    """The training window is too short to fit a variance baseline."""


# ------------------------------------------------------------------------------------------ config

@dataclass(frozen=True)
class BaselineConfig:
    rolling_window: int = 20
    ewma_lambda: float = 0.94
    ewma_init_obs: int = 20
    min_train_obs: int = 20


@dataclass(frozen=True)
class EvaluationConfig:
    assets: tuple[str, ...]
    horizons: tuple[int, ...]
    models: tuple[str, ...]
    reference: str
    price_source: str = "raw"


PRICE_SOURCES = ("raw", "corrected")


@dataclass(frozen=True)
class VolatilityConfig:
    baselines: BaselineConfig
    evaluation: EvaluationConfig


def _fail(key: str, msg: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key}: {msg}")


def _int(key: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise _fail(key, f"must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _mapping(key: str, value: Any, allowed: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(key, "expected a mapping")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise _fail(f"{key}.{unknown[0]}", f"unknown key; allowed keys are {allowed}")
    missing = [k for k in allowed if k not in value]
    if missing:
        raise _fail(f"{key}.{missing[0]}", "missing required key")
    return value


def _baselines(raw: Any, overrides: dict[str, Any]) -> BaselineConfig:
    keys = ("rolling_window", "ewma_lambda", "ewma_init_obs", "min_train_obs")
    unknown = sorted(set(overrides) - set(keys))
    if unknown:
        raise _fail(f"baselines.{unknown[0]}", f"unknown override; allowed keys are {keys}")
    b = {**_mapping("baselines", raw, keys), **overrides}
    lam = b["ewma_lambda"]
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(lam) or not 0 < lam < 1:
        raise _fail("baselines.ewma_lambda", f"must be a number strictly between 0 and 1, got {lam!r}")
    return BaselineConfig(rolling_window=_int("baselines.rolling_window", b["rolling_window"], 1),
                          ewma_lambda=float(lam),
                          ewma_init_obs=_int("baselines.ewma_init_obs", b["ewma_init_obs"], 1),
                          min_train_obs=_int("baselines.min_train_obs", b["min_train_obs"], 1))


def _str_list(key: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise _fail(key, f"must be a non-empty list of names, got {value!r}")
    if len(set(value)) != len(value):
        raise _fail(key, f"has duplicates: {value!r}")
    return tuple(value)


def _evaluation(raw: Any) -> EvaluationConfig:
    e = _mapping("evaluation", raw, ("assets", "horizons", "models", "reference", "price_source"))
    if e["price_source"] not in PRICE_SOURCES:
        raise _fail("evaluation.price_source", f"must be one of {PRICE_SOURCES}, got {e['price_source']!r}")
    horizons = e["horizons"]
    if not isinstance(horizons, list) or not horizons:
        raise _fail("evaluation.horizons", f"must be a non-empty list, got {horizons!r}")
    hs = tuple(_int("evaluation.horizons", h, 1) for h in horizons)
    if len(set(hs)) != len(hs):
        raise _fail("evaluation.horizons", f"has duplicates: {horizons!r}")
    reference = e["reference"]
    if reference not in BASELINE_KEYS:
        raise _fail("evaluation.reference", f"must be one of {BASELINE_KEYS}, got {reference!r}")
    return EvaluationConfig(assets=_str_list("evaluation.assets", e["assets"]), horizons=hs,
                            models=_str_list("evaluation.models", e["models"]), reference=reference,
                            price_source=e["price_source"])


def load_volatility_config(config_dir: str | Path | None = None, **baseline_overrides: Any) -> VolatilityConfig:
    """Load and validate ``configs/volatility.yaml``. ``baseline_overrides`` replace ``baselines`` keys."""
    path = resolve_config_dir(config_dir) / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{CONFIG_FILE}: invalid YAML: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{CONFIG_FILE}: expected a mapping with 'baselines' and 'evaluation'")
    unknown = sorted(set(content) - {"baselines", "evaluation"})
    if unknown:
        raise _fail(unknown[0], "unknown key; allowed keys are ('baselines', 'evaluation')")
    for key in ("baselines", "evaluation"):
        if key not in content:
            raise _fail(key, "missing required key")
    return VolatilityConfig(baselines=_baselines(content["baselines"], baseline_overrides),
                            evaluation=_evaluation(content["evaluation"]))


# ------------------------------------------------------------------------------------- recursions

def rolling_variance(r: np.ndarray, window: int) -> np.ndarray:
    """``out[t]`` = mean of the non-missing ``r^2`` in rows ``t - window + 1 .. t`` (NaN if none)."""
    sq = pd.Series(np.asarray(r, dtype="float64") ** 2)
    return sq.rolling(window, min_periods=1).mean().to_numpy(dtype="float64")


def ewma_variance(r: np.ndarray, lam: float, v0: float) -> np.ndarray:
    """``out[t] = lam * out[t-1] + (1 - lam) * r[t]^2`` with ``out[-1] = v0``; NaN returns are skipped."""
    r = np.asarray(r, dtype="float64")
    out = np.empty(r.size, dtype="float64")
    v = float(v0)
    for t, x in enumerate(r):
        if np.isfinite(x):
            v = lam * v + (1.0 - lam) * x * x
        out[t] = v
    return out


# ------------------------------------------------------------------------------------ forecasters

class _VarianceBaseline(BaseForecaster):
    """Shared fit/predict: keep the training returns, run the recursion over train + visible test."""

    name: ClassVar[str] = "variance_baseline"

    def __init__(self, target: Target, horizon: int, *, config_dir: str | Path | None = None,
                 **hyperparams: Any):
        if target != "log_return":
            raise ValueError(f"{type(self).__name__} only supports target 'log_return', got {target!r}")
        super().__init__(target, horizon, **hyperparams)
        self._config = load_volatility_config(config_dir, **hyperparams).baselines
        self._train_r: np.ndarray | None = None

    @property
    def config(self) -> BaselineConfig:
        return self._config

    @staticmethod
    def _returns(df: pd.DataFrame) -> np.ndarray:
        if "log_return" not in df.columns:
            raise ValueError("frame needs a 'log_return' column")
        r = df["log_return"].to_numpy(dtype="float64").copy()
        r[~np.isfinite(r)] = np.nan
        return r

    def _one_step(self, r: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, train_df: pd.DataFrame) -> "_VarianceBaseline":
        r = self._returns(train_df)
        n_obs = int(np.isfinite(r).sum())
        need = max(self._config.min_train_obs, self.horizon)
        if n_obs < need or len(r) < self.horizon:
            raise VarianceFitError(f"{type(self).__name__} needs at least {need} non-missing training "
                                   f"returns (min_train_obs={self._config.min_train_obs}, "
                                   f"horizon={self.horizon}); got {n_obs}")
        self._prepare(r)
        self._train_r = r
        self._fitted = True
        return self

    def _prepare(self, r: np.ndarray) -> None:
        """Hook for state estimated on the training window only."""

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Row ``i`` gets the one-step variance forecast at origin ``i - horizon``."""
        self._check_fitted()
        assert self._train_r is not None
        n_train, n, h = len(self._train_r), len(test_df), self.horizon
        v = self._one_step(np.concatenate([self._train_r, self._returns(test_df)]))
        origin = n_train + np.arange(n) - h          # >= 0 because fit requires n_train >= h
        out = pd.DataFrame({"y_pred": np.zeros(n), "sigma": np.sqrt(v[origin])}, index=test_df.index)
        return self._finalize_output(out, test_df)


class RollingVarianceForecaster(_VarianceBaseline):
    """Rolling mean of squared log returns over ``rolling_window`` rows (zero mean)."""

    name: ClassVar[str] = "rolling_var"

    def _one_step(self, r: np.ndarray) -> np.ndarray:
        return rolling_variance(r, self._config.rolling_window)


class EwmaVarianceForecaster(_VarianceBaseline):
    """RiskMetrics EWMA variance with decay ``ewma_lambda`` (zero mean)."""

    name: ClassVar[str] = "ewma"

    def _prepare(self, r: np.ndarray) -> None:
        valid = r[np.isfinite(r)]
        self._v0 = float(np.mean(valid[:self._config.ewma_init_obs] ** 2))

    def _one_step(self, r: np.ndarray) -> np.ndarray:
        return ewma_variance(r, self._config.ewma_lambda, self._v0)


BASELINE_CLASSES: dict[str, type[_VarianceBaseline]] = {
    RollingVarianceForecaster.name: RollingVarianceForecaster,
    EwmaVarianceForecaster.name: EwmaVarianceForecaster,
}
BASELINE_KEYS: tuple[str, ...] = tuple(BASELINE_CLASSES)
