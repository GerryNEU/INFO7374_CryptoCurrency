"""Kalman filter forecaster: a linear Gaussian state space fitted by maximum likelihood (spec 004).

The guideline's model is

    measurement  y_t = Z a_t + e_t,      e_t ~ N(0, H)
    transition   a_t = T a_{t-1} + n_t,  n_t ~ N(0, Q)

with two state structures from ``statsmodels`` ``UnobservedComponents``: a *local level* (random
walk plus noise) and a *local linear trend* (level plus slope). See
``specs/004-kalman-forecaster/contracts/kalman_forecaster.md``.

Leakage rules (constitution Principle II, spec FR-011 to FR-013):

* the variances are estimated on the training window only and never re-estimated in ``predict``;
* forecasts, intervals and innovations come from the forward filter only. Two-sided (backward
  pass) state estimates use future rows and are never computed or read here; a test checks that
  this module never calls them;
* the forecast for test row ``i`` with horizon ``h`` is the ``h``-step prediction from the
  filtered state at row ``i - h`` of one continuous filter over training + test rows.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.config import resolve_config_dir
from src.data.errors import ConfigError
from src.models.base import BaseForecaster, NotFittedError, Target

__all__ = ["KalmanConfig", "FittedKalman", "KalmanConvergenceWarning", "KalmanForecaster",
           "load_kalman_config", "STATE_MODELS", "PRICE_SPACES"]

CONFIG_FILE = "models/kalman.yaml"
STATE_MODELS: dict[str, str] = {"local_level": "local level", "local_linear_trend": "local linear trend"}
PRICE_SPACES = ("log", "level")
N_DIFFUSE = {"local_level": 1, "local_linear_trend": 2}
_PARAM_NAMES = {"sigma2.irregular": "sigma2_irregular", "sigma2.level": "sigma2_level",
                "sigma2.trend": "sigma2_trend"}
# L-BFGS often stops early when a variance sits on its zero boundary, or on a line-search failure
# next to the optimum; statsmodels then reports "failed to converge". Such a fit is polished with
# the gradient-free Powell method from the L-BFGS point, and convergence is decided by the
# first-order (KKT) conditions on the scaled series, per observation:
#   * interior variances: |d loglike / d log(variance)| = |variance * d loglike / d variance|
#     < _SCORE_TOL (scale-free, so a tiny but non-zero variance is judged fairly);
#   * variances at the boundary (< _BOUNDARY_REL x the largest): d loglike / d variance <= _SCORE_TOL,
#     i.e. the likelihood does not improve by moving away from zero.
# A genuinely unfinished fit has gradients of order 1 or larger.
_SCORE_TOL = 5e-3
_BOUNDARY_REL = 1e-6
_KEYS = ("state_model", "price_space", "interval_level", "min_train_size", "maxiter")


class KalmanConvergenceWarning(UserWarning):
    """Maximum likelihood did not converge; the best estimate found is kept (spec FR-010)."""


@dataclass(frozen=True)
class KalmanConfig:
    """Settings from ``configs/models/kalman.yaml`` (data-model.md, KalmanConfig)."""

    state_model: str = "local_level"
    price_space: str = "log"
    interval_level: float = 0.95
    min_train_size: int = 30
    maxiter: int = 200


@dataclass(frozen=True)
class FittedKalman:
    """Read-only fit summary (data-model.md, FittedKalman). Variances are in original units."""

    state_model: str
    observed: str
    params: dict[str, float]
    loglike: float
    converged: bool
    n_obs: int
    scale: float
    train_end: pd.Timestamp


# --------------------------------------------------------------------------------------- config

def _check(key: str, value: Any) -> str | None:
    """Return a reason string if ``value`` is invalid for ``key``, else None."""
    if key == "state_model":
        if value not in STATE_MODELS:
            return f"must be one of {tuple(STATE_MODELS)}, got {value!r}"
    elif key == "price_space":
        if value not in PRICE_SPACES:
            return f"must be one of {PRICE_SPACES}, got {value!r}"
    elif key == "interval_level":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) < 1:
            return f"must be a number strictly between 0 and 1, got {value!r}"
    elif key in ("min_train_size", "maxiter"):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            return f"must be an integer >= 1, got {value!r}"
    return None


def _normalise(key: str, value: Any) -> Any:
    return float(value) if key == "interval_level" else int(value) if key in ("min_train_size", "maxiter") else value


def load_kalman_config(config_dir: str | Path | None = None) -> KalmanConfig:
    """Load and validate ``models/kalman.yaml`` (contracts/config_schema.md)."""
    path = resolve_config_dir(config_dir) / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{CONFIG_FILE}: invalid YAML: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{CONFIG_FILE}: expected a mapping of settings")
    unknown = sorted(set(content) - set(_KEYS))
    if unknown:
        raise ConfigError(f"{CONFIG_FILE}: {unknown[0]}: unknown key; allowed keys are {_KEYS}")
    values: dict[str, Any] = {}
    for key in _KEYS:
        if key not in content:
            raise ConfigError(f"{CONFIG_FILE}: {key}: missing required key")
        reason = _check(key, content[key])
        if reason:
            raise ConfigError(f"{CONFIG_FILE}: {key}: {reason}")
        values[key] = _normalise(key, content[key])
    return KalmanConfig(**values)


# ------------------------------------------------------------------------------------ forecaster

class KalmanForecaster(BaseForecaster):
    """Local-level or local-linear-trend Kalman filter for ``price`` or ``log_return``."""

    name = "kalman"

    def __init__(self, target: Target, horizon: int, *, state_model: str | None = None,
                 price_space: str | None = None, interval_level: float | None = None,
                 min_train_size: int | None = None, maxiter: int | None = None,
                 config_dir: str | Path | None = None):
        overrides = {"state_model": state_model, "price_space": price_space,
                     "interval_level": interval_level, "min_train_size": min_train_size,
                     "maxiter": maxiter}
        given = {k: v for k, v in overrides.items() if v is not None}
        super().__init__(target, horizon, **given)
        for key, value in given.items():
            reason = _check(key, value)
            if reason:
                raise ValueError(f"KalmanForecaster({key}=...): {reason}")
        base = KalmanConfig() if len(given) == len(_KEYS) else load_kalman_config(config_dir)
        merged = {key: _normalise(key, given.get(key, getattr(base, key))) for key in _KEYS}
        self.config = KalmanConfig(**merged)
        self.hyperparams = asdict(self.config)  # full resolved settings, logged by final_evaluation
        self.fitted_: FittedKalman | None = None
        # private fit state (scaled units)
        self._params: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._train_index: pd.Index | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def summary(self) -> FittedKalman:
        if self.fitted_ is None:
            raise NotFittedError(f"{type(self).__name__}.summary requested before fit()")
        return self.fitted_

    @property
    def _observed(self) -> str:
        if self.target == "log_return":
            return "log_return"
        return "log_price" if self.config.price_space == "log" else "price"

    @property
    def _n_diffuse(self) -> int:
        return N_DIFFUSE[self.config.state_model]

    def _observe(self, df: pd.DataFrame, *, window: str) -> np.ndarray:
        """The series the filter sees, in original units (log taken for ``log_price``)."""
        col = self.target_column
        if col not in df.columns:
            raise ValueError(f"{window} frame lacks the target column {col!r}")
        y = df[col].to_numpy(dtype="float64", copy=True)
        if self._observed != "log_price":
            return y
        bad = ~np.isnan(y) & (y <= 0)
        if bad.any():
            first = df.index[np.argmax(bad)]
            msg = (f"non-positive price {y[bad][0]!r} on {pd.Timestamp(first).date()} cannot be "
                   f"filtered in log space; set price_space: level in {CONFIG_FILE}")
            if window == "training":
                raise ValueError(msg)
            warnings.warn(f"{msg}. Treated as a missing observation.", UserWarning, stacklevel=3)
            y[bad] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(y)

    def _model(self, y_scaled: np.ndarray) -> UnobservedComponents:
        return UnobservedComponents(y_scaled, level=STATE_MODELS[self.config.state_model],
                                    use_exact_diffuse=True)

    def _filter(self, y_scaled: np.ndarray):
        """Forward filter only, with the fitted (scaled) parameters."""
        return self._model(y_scaled).filter(self._params)

    def _continue(self, df: pd.DataFrame, *, window: str):
        """Filter training + ``df`` continuously; return (results, y_window_scaled)."""
        self._check_fitted()
        if df.index.min() <= self.fitted_.train_end:
            raise ValueError(f"{window} window must start after the training window "
                             f"(ends {self.fitted_.train_end.date()}), starts {df.index.min().date()}")
        if len(df) == 0:
            raise ValueError(f"{window} window is empty")
        y = self._observe(df, window=window) / self.fitted_.scale
        return self._filter(np.r_[self._y_train, y]), y

    # ------------------------------------------------------------------ contract
    def fit(self, train_df: pd.DataFrame) -> "KalmanForecaster":
        y = self._observe(train_df, window="training")
        n_obs = int(np.sum(~np.isnan(y)))
        needed = max(self.config.min_train_size, self._n_diffuse + 2)
        if n_obs < needed:
            raise ValueError(f"training window needs at least {needed} non-missing "
                             f"{self.target_column!r} values, found {n_obs}")
        if np.nanmax(y) == np.nanmin(y):
            raise ValueError(f"training series {self.target_column!r} is constant; "
                             "the noise variances cannot be estimated")
        spread = pd.Series(y).diff().std() if self._observed != "log_return" else np.nanstd(y)
        scale = float(spread) if np.isfinite(spread) and spread > 0 else 1.0
        y_scaled = y / scale

        model = self._model(y_scaled)
        params, flagged = self._optimise(model, "lbfgs")
        converged = not flagged
        if flagged and np.all(np.isfinite(params)):
            polished, _ = self._optimise(model, "powell", start=params)
            if np.all(np.isfinite(polished)) and model.loglike(polished) >= model.loglike(params):
                params = polished
            converged = self._kkt_ok(model, params)
        if not np.all(np.isfinite(params)) or np.any(params < 0):
            raise ValueError(f"maximum likelihood returned invalid variances {params.tolist()}")
        if not converged:
            warnings.warn(f"Kalman MLE did not converge within maxiter={self.config.maxiter}; "
                          "keeping the best estimate found", KalmanConvergenceWarning, stacklevel=2)

        self._params = params
        self._y_train = y_scaled
        self._train_index = train_df.index.copy()
        loglike = float(model.filter(params).llf)
        self.fitted_ = FittedKalman(
            state_model=self.config.state_model,
            observed=self._observed,
            params={_PARAM_NAMES[n]: float(p) * scale ** 2 for n, p in zip(model.param_names, params)},
            loglike=loglike, converged=converged, n_obs=n_obs, scale=scale,
            train_end=pd.Timestamp(train_df.index.max()),
        )
        self._fitted = True
        return self

    def _optimise(self, model: UnobservedComponents, method: str,
                  start: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
        """Run statsmodels MLE (parameters only, no post-fit pass); return (params, flagged)."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            params = model.fit(start_params=start, method=method, maxiter=self.config.maxiter,
                               disp=False, return_params=True)
        for w in caught:  # re-emit anything that is not the convergence warning
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        flagged = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return np.asarray(params, dtype="float64"), flagged

    @staticmethod
    def _kkt_ok(model: UnobservedComponents, params: np.ndarray) -> bool:
        """First-order optimality with variances bounded below by zero (see _SCORE_TOL)."""
        if not np.all(np.isfinite(params)) or np.any(params < 0):
            return False
        grad = model.score(params) / model.nobs  # d loglike / d variance, per observation
        if not np.all(np.isfinite(grad)):
            return False
        boundary = params < _BOUNDARY_REL * params.max()
        elasticity = params * grad  # d loglike / d log(variance)
        interior_ok = bool(np.all(np.abs(elasticity[~boundary]) < _SCORE_TOL))
        boundary_ok = bool(np.all(grad[boundary] <= _SCORE_TOL))
        return interior_ok and boundary_ok

    def _moments(self, res, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """h-step mean and variance (scaled units) of y from the filtered states at ``origins``."""
        h = self.horizon
        Z = np.asarray(res.model["design"]).reshape(1, -1)  # time-invariant system matrices
        T = np.asarray(res.model["transition"]).reshape(Z.shape[1], Z.shape[1])
        R = np.asarray(res.model["selection"]).reshape(Z.shape[1], -1)
        Q = np.asarray(res.model["state_cov"]).reshape(R.shape[1], R.shape[1])
        H = float(np.asarray(res.model["obs_cov"]).ravel()[0])
        Th = np.linalg.matrix_power(T, h)
        RQR = R @ Q @ R.T
        acc = np.zeros_like(T)
        Tj = np.eye(T.shape[0])
        for _ in range(h):
            acc += Tj @ RQR @ Tj.T
            Tj = Tj @ T
        z = (Z @ Th)[0]
        a = res.filtered_state[:, origins]
        P = res.filtered_state_cov[:, :, origins]
        mean = z @ a
        var = np.einsum("k,kln,l->n", z, P, z) + float(Z[0] @ acc @ Z[0]) + H
        return mean, var

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        if len(test_df) == 0:  # schema-valid empty forecast
            if self.target_column not in test_df.columns:
                raise ValueError(f"forecast frame lacks the target column {self.target_column!r}")
            empty = pd.DataFrame({c: np.empty(0) for c in ("y_pred", "sigma", "lower", "upper")},
                                 index=test_df.index)
            return self._finalize_output(empty, test_df)
        res, _ = self._continue(test_df, window="forecast")
        n_train, h = len(self._y_train), self.horizon
        origins = n_train + np.arange(len(test_df)) - h
        first_ok = max(int(res.nobs_diffuse), self._n_diffuse) - 1
        if origins.min() < first_ok:
            raise ValueError(f"training window too short for horizon {h}: the first forecast origin "
                             f"(row {origins.min()}) is inside the diffuse start (first proper row {first_ok})")
        mean, var = self._moments(res, origins)
        c = self.fitted_.scale
        mu, s = mean * c, np.sqrt(var) * c
        q = float(norm.ppf((1.0 + self.config.interval_level) / 2.0))
        if self._observed == "log_price":
            y_pred, lower, upper = np.exp(mu), np.exp(mu - q * s), np.exp(mu + q * s)
            sigma = np.sqrt(np.expm1(s ** 2) * np.exp(2 * mu + s ** 2))
        else:
            y_pred, lower, upper, sigma = mu, mu - q * s, mu + q * s, s
        out = pd.DataFrame({"y_pred": y_pred, "sigma": sigma, "lower": lower, "upper": upper},
                           index=test_df.index)
        return self._finalize_output(out, test_df)

    # ------------------------------------------------------------------ innovations
    def standardized_innovations(self, df: pd.DataFrame | None = None) -> pd.Series:
        """One-step standardized innovations ``v_t / sqrt(F_t)`` (spec FR-019, FR-020).

        ``df=None`` gives the training window; otherwise ``df`` must start after the training
        window, and the training filter is continued through it. NaN marks missing observations
        and the diffuse start.
        """
        self._check_fitted()
        if df is not None and len(df) == 0:
            return pd.Series(np.empty(0), index=df.index, name="innovation", dtype="float64")
        if df is None:
            res = self._filter(self._y_train)
            y, rows, index = self._y_train, slice(None), self._train_index
        else:
            res, y = self._continue(df, window="innovation")
            rows, index = slice(len(self._y_train), None), df.index
        z = np.array(res.standardized_forecasts_error[0], dtype="float64")
        z[: max(int(res.nobs_diffuse), self._n_diffuse)] = np.nan
        z = z[rows]
        z[np.isnan(y)] = np.nan
        return pd.Series(z, index=index, name="innovation")
