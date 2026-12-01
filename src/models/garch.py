"""GARCH(1,1) forecaster (spec 003, contracts/garch_api.md).

Model (course guideline)::

    r_t   = mu + sigma_t * eps_t
    s2_t  = omega + alpha * (r_{t-1} - mu)**2 + beta * s2_{t-1}

estimated by maximum likelihood with ``arch`` on the training window only, subject to
``omega > 0``, ``alpha, beta >= 0`` and ``alpha + beta <= 1`` (``arch``'s stationarity constraint).

Initial variance ``sigma_1**2`` (``configs/models/garch.yaml -> init_variance``)
---------------------------------------------------------------------------------
* ``unconditional`` (default): ``omega / (1 - alpha - beta)``, the long-run variance of GARCH(1,1).
* ``guideline``: ``omega / (1 - alpha)``, the formula written in the course guideline. That is the
  long-run variance of **ARCH(1)**; it ignores ``beta``. With BTC's typical ``beta ~ 0.8-0.9`` it is
  several times smaller than the GARCH(1,1) long-run variance, so the first in-sample volatilities
  start too low. ``unconditional`` is therefore the default; ``guideline`` is kept so the
  guideline's formula can be reproduced exactly.

Either formula is evaluated at the trial parameters *inside the likelihood* (research R1), so the
first in-sample conditional variance equals the selected formula at the estimates. If the formula is
numerically degenerate (denominator below ``init_denominator_tol``, non-finite or non-positive) it
falls back to the sample variance of the training returns and the fit records ``init_fallback``.

Units and scaling
-----------------
Returns are multiplied by ``scale`` (default 100, i.e. percent) for estimation only. All reported
parameters, ``sigma``, intervals and diagnostics are in raw units: decimal log returns and prices in
the series' currency.

Forecasts
---------
``predict`` never re-estimates parameters. It runs the GARCH filter forward at the fitted
parameters over the visible test returns; a missing return takes its expected value, so the step is
``omega + (alpha + beta) * s2``. For test row ``i`` the forecast origin is row ``i - h``:

* ``log_return``: ``y_pred = mu``, ``sigma = sqrt(E[s2_i | F_{i-h}])`` (the one-day volatility of
  that date), interval ``mu -/+ q * sigma``.
* ``price``: the return forecast is rebuilt into a price from the last observed positive close at
  the origin ``P_o``: ``y_pred = P_o * exp(h * mu)`` (the median of the log-normal forecast),
  ``lower/upper = P_o * exp(h * mu -/+ q * sqrt(S_h))`` where ``S_h`` is the summed variance of the
  ``h`` daily returns, and ``sigma`` is the log-normal standard deviation in price units.

Why the price forecast is a drift line: the mean equation is the constant ``mu``, so the rebuilt
price path is the last price grown at a constant rate. It lags the realised price by ``h`` bars.
That is expected behaviour, not a bug. GARCH's value lies in ``sigma`` and the prediction
intervals, which widen and narrow with forecast volatility.

``q`` is the two-sided quantile for ``interval_level``: normal, or a unit-variance Student-t with
the estimated ``nu`` (``dist: t``). For the price target with ``h > 1`` the Student-t quantile is
applied to the cumulative variance as an approximation (sums of t shocks are closer to normal), so
those intervals are slightly conservative.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import yaml
from arch.univariate import GARCH, ConstantMean, Normal, StudentsT
from scipy import stats

from src.config import resolve_config_dir
from src.data.errors import ConfigError, NotFittedError
from src.models.base import BaseForecaster, Target

__all__ = ["InitVarianceMode", "Distribution", "GarchFitError", "GarchForecastError", "GarchConfig",
           "FittedGarchState", "GarchForecaster", "load_garch_config", "initial_variance",
           "garch_filter", "multi_step_variance"]

InitVarianceMode = Literal["unconditional", "guideline"]
Distribution = Literal["normal", "t"]
INIT_VARIANCE_MODES: tuple[str, ...] = ("unconditional", "guideline")
DISTRIBUTIONS: tuple[str, ...] = ("normal", "t")
CONFIG_FILE = "models/garch.yaml"


class GarchFitError(ValueError):
    """Fitting failed: too few observations, constant returns or optimizer failure."""


class GarchForecastError(ValueError):
    """A forecast cannot be formed, e.g. no positive close at a price-target origin."""


# --- configuration ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GarchConfig:
    """Validated ``configs/models/garch.yaml`` (data-model.md ``GarchConfig``)."""

    init_variance: InitVarianceMode = "unconditional"
    dist: Distribution = "normal"
    interval_level: float = 0.95
    min_train_obs: int = 250
    scale: float = 100.0
    init_denominator_tol: float = 1e-6
    min_return_std: float = 1e-10


_KEYS = tuple(f.name for f in fields(GarchConfig))


def _bad(key: str, msg: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key} {msg}")


def _number(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _bad(key, f"must be a finite number, got {value!r}")
    return float(value)


def _validate(key: str, value: Any) -> Any:
    if key == "init_variance":
        if value not in INIT_VARIANCE_MODES:
            raise _bad(key, f"must be one of {INIT_VARIANCE_MODES}, got {value!r}")
        return value
    if key == "dist":
        if value not in DISTRIBUTIONS:
            raise _bad(key, f"must be one of {DISTRIBUTIONS}, got {value!r}")
        return value
    if key == "interval_level":
        level = _number(key, value)
        if not 0.0 < level < 1.0:
            raise _bad(key, f"must satisfy 0 < level < 1, got {value!r}")
        return level
    if key == "min_train_obs":
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 10:
            raise _bad(key, f"must be an integer >= 10, got {value!r}")
        return int(value)
    # scale, init_denominator_tol, min_return_std
    number = _number(key, value)
    if number <= 0.0:
        raise _bad(key, f"must be > 0, got {value!r}")
    return number


def load_garch_config(config_dir: str | Path | None = None, **overrides: Any) -> GarchConfig:
    """Read ``<config dir>/models/garch.yaml`` and apply keyword ``overrides`` (research R8)."""
    root = resolve_config_dir(config_dir)
    path = root / "models" / "garch.yaml"
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found in {root}")
    content = yaml.safe_load(path.read_text()) or {}
    if not isinstance(content, dict):
        raise ConfigError(f"{CONFIG_FILE}: expected a mapping at the top level")
    unknown = sorted(set(content) - set(_KEYS))
    if unknown:
        raise ConfigError(f"{CONFIG_FILE}: unknown key(s) {unknown}; allowed: {list(_KEYS)}")
    unknown = sorted(set(overrides) - set(_KEYS))
    if unknown:
        raise ConfigError(f"{CONFIG_FILE}: unknown hyperparameter(s) {unknown}; allowed: {list(_KEYS)}")
    merged = {**content, **overrides}
    return GarchConfig(**{k: _validate(k, v) for k, v in merged.items()})


# --- numeric core ----------------------------------------------------------------------------

def initial_variance(omega: float, alpha: float, beta: float, *, mode: str, tol: float,
                     fallback: float) -> tuple[float, bool]:
    """``sigma_1**2`` under ``mode`` with the degenerate-denominator guard (research R2).

    Returns ``(value, used_fallback)``.
    """
    denom = 1.0 - alpha - beta if mode == "unconditional" else 1.0 - alpha
    if not denom >= tol:
        return float(fallback), True
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = float(np.float64(omega) / np.float64(denom))
    if not math.isfinite(value) or value <= 0.0:
        return float(fallback), True
    return value, False


def garch_filter(returns: np.ndarray, mu: float, omega: float, alpha: float, beta: float,
                 sigma2_start: float, resid_start: float | None) -> np.ndarray:
    """One-step variances ``s1[t] = Var(r_{t+1} | F_t)`` for each row of ``returns`` (research R4).

    ``sigma2_start`` and ``resid_start`` are the variance and residual of the row *before* the first
    one. A missing residual (``None`` or NaN) and a missing return take the expected-value step
    ``omega + (alpha + beta) * s2``.
    """
    r = np.asarray(returns, dtype="float64")
    phi = alpha + beta
    if resid_start is None or not math.isfinite(resid_start):
        s2 = omega + phi * sigma2_start
    else:
        s2 = omega + alpha * resid_start ** 2 + beta * sigma2_start
    out = np.empty(len(r))
    for t, x in enumerate(r):
        s2 = omega + phi * s2 if math.isnan(x) else omega + alpha * (x - mu) ** 2 + beta * s2
        out[t] = s2
    return out


def multi_step_variance(s1: np.ndarray, omega: float, phi: float, h: int) -> tuple[np.ndarray, np.ndarray]:
    """``(v_h, S_h)`` from one-step variances ``s1`` at each origin (research R4).

    ``v_k = omega + phi * v_{k-1}`` with ``v_1 = s1``, i.e. ``omega * sum(phi**j, j<k-1) +
    phi**(k-1) * s1``; valid for any ``phi`` including 1. ``S_h = v_1 + ... + v_h``.
    """
    v = np.asarray(s1, dtype="float64").copy()
    total = v.copy()
    for _ in range(2, h + 1):
        v = omega + phi * v
        total = total + v
    return v, total


class _InitVarianceGARCH(GARCH):
    """GARCH(1,1) whose first conditional variance equals ``initial_variance`` at the trial
    parameters (research R1).

    ``arch``'s recursion sets ``sigma2[0] = omega + (alpha + beta) * backcast``; the override passes
    ``backcast = (V0 - omega) / (alpha + beta)`` so that ``sigma2[0] = V0(theta)`` exactly, inside
    the likelihood.
    """

    def __init__(self, mode: str, tol: float, fallback_variance: float):
        super().__init__(p=1, o=0, q=1)
        self.mode = mode
        self.tol = tol
        self.fallback_variance = fallback_variance

    def init_backcast(self, parameters: np.ndarray) -> float:
        omega, alpha, beta = (float(v) for v in parameters[:3])
        v0, _ = initial_variance(omega, alpha, beta, mode=self.mode, tol=self.tol,
                                 fallback=self.fallback_variance)
        phi = alpha + beta
        return (v0 - omega) / phi if phi > 0.0 else v0

    def compute_variance(self, parameters, resids, sigma2, backcast, var_bounds):  # noqa: D102
        return super().compute_variance(parameters, resids, sigma2, self.init_backcast(parameters),
                                        var_bounds)


# --- fitted state ----------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FittedGarchState:
    """Read-only result of ``GarchForecaster.fit`` in raw units (data-model.md ``FittedGarchState``)."""

    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float | None
    persistence: float
    long_run_variance: float | None
    init_variance_mode: str
    init_variance: float
    init_fallback: bool
    warnings: tuple[str, ...]
    conditional_volatility: pd.Series
    n_obs: int
    tail_s1: np.ndarray
    last_sigma2: float
    last_resid: float
    tail_close: np.ndarray


def _positive_close(close: pd.Series | np.ndarray) -> np.ndarray:
    """Close as float with non-finite / non-positive values set to NaN."""
    c = np.asarray(close, dtype="float64").copy()
    c[~(np.isfinite(c) & (c > 0))] = np.nan
    return c


def _ffill(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).ffill().to_numpy(dtype="float64")


# --- forecaster ------------------------------------------------------------------------------

class GarchForecaster(BaseForecaster):
    """Constant-mean GARCH(1,1) for the ``log_return`` and ``price`` targets.

    Hyperparameters come from ``configs/models/garch.yaml``; keyword arguments override the file
    key by key and are validated here, so an invalid value fails when the model is built.
    """

    name: ClassVar[str] = "garch"

    def __init__(self, target: Target, horizon: int, *, config_dir: str | Path | None = None,
                 **hyperparams: Any):
        super().__init__(target, horizon, **hyperparams)
        self._config = load_garch_config(config_dir, **hyperparams)
        self._state: FittedGarchState | None = None

    @property
    def config(self) -> GarchConfig:
        return self._config

    @property
    def fitted_(self) -> FittedGarchState:
        """Estimated parameters and diagnostics. Raises ``NotFittedError`` before ``fit``."""
        if self._state is None:
            raise NotFittedError(f"{type(self).__name__}.fitted_ accessed before fit()")
        return self._state

    # -- data helpers --------------------------------------------------------------------------

    @staticmethod
    def _returns(df: pd.DataFrame, prev_close: float = np.nan) -> np.ndarray:
        """Log returns: the ``log_return`` column if present, else ``diff(log(close))`` (R5)."""
        if "log_return" in df.columns:
            r = df["log_return"].to_numpy(dtype="float64").copy()
        else:
            if "close" not in df.columns:
                raise ValueError("frame needs a 'log_return' or a 'close' column")
            c = np.concatenate([[prev_close], _positive_close(df["close"])])
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.diff(np.log(c))
        r[~np.isfinite(r)] = np.nan
        return r

    def _quantile(self, nu: float | None) -> float:
        p = (1.0 + self._config.interval_level) / 2.0
        if self._config.dist == "t":
            return float(stats.t.ppf(p, nu) * math.sqrt((nu - 2.0) / nu))
        return float(stats.norm.ppf(p))

    # -- fit -----------------------------------------------------------------------------------

    def fit(self, train_df: pd.DataFrame) -> "GarchForecaster":
        """Estimate ``mu, omega, alpha, beta`` (and ``nu``) by MLE on ``train_df`` only."""
        cfg, h = self._config, self.horizon
        r_all = self._returns(train_df)
        valid = ~np.isnan(r_all)
        n_obs = int(valid.sum())
        need = max(cfg.min_train_obs, h)
        if n_obs < need:
            raise GarchFitError(f"GARCH needs at least {need} non-missing training returns "
                                f"(min_train_obs={cfg.min_train_obs}, horizon={h}); got {n_obs}")
        r = r_all[valid]
        if float(np.std(r)) < cfg.min_return_std:
            raise GarchFitError(f"training returns are constant (std={float(np.std(r)):.3g} < "
                                f"min_return_std={cfg.min_return_std:g}); GARCH cannot be estimated")

        s = cfg.scale
        x = s * r
        fallback_s = float(np.var(x))
        vol = _InitVarianceGARCH(cfg.init_variance, cfg.init_denominator_tol, fallback_s)
        dist = StudentsT() if cfg.dist == "t" else Normal()
        model = ConstantMean(x, volatility=vol, distribution=dist)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = model.fit(disp="off")
        if res.convergence_flag != 0:
            opt = getattr(res, "optimization_result", None)
            msg = getattr(opt, "message", "unknown reason")
            raise GarchFitError(f"GARCH optimizer did not converge (flag {res.convergence_flag}): {msg}")

        p = res.params
        mu_s, omega_s = float(p["mu"]), float(p["omega"])
        alpha, beta = float(p["alpha[1]"]), float(p["beta[1]"])
        nu = float(p["nu"]) if cfg.dist == "t" else None
        mu, omega = mu_s / s, omega_s / s ** 2
        phi = alpha + beta
        v0_s, init_fallback = initial_variance(omega_s, alpha, beta, mode=cfg.init_variance,
                                               tol=cfg.init_denominator_tol, fallback=fallback_s)
        init_var = v0_s / s ** 2
        lrv = omega / (1.0 - phi) if 1.0 - phi >= cfg.init_denominator_tol else None

        # Filter state over the training frame (raw units). Rows before the first valid return are
        # skipped; interior missing returns take the expected-value step (FR-013).
        first = int(np.argmax(valid))
        bc = (init_var - omega) / phi if phi > 0.0 else init_var
        s1_train = garch_filter(r_all[first:], mu, omega, alpha, beta, bc, None)
        sigma2_train = np.concatenate([[omega + phi * bc], s1_train[:-1]])
        last_resid = float(r_all[-1] - mu) if valid[-1] else float("nan")

        if "close" in train_df.columns:
            close = _ffill(_positive_close(train_df["close"]))
        else:
            close = np.full(len(train_df), np.nan)

        self._state = FittedGarchState(
            mu=mu, omega=omega, alpha=alpha, beta=beta, nu=nu, persistence=phi,
            long_run_variance=lrv, init_variance_mode=cfg.init_variance, init_variance=init_var,
            init_fallback=bool(init_fallback),
            warnings=tuple(f"{w.category.__name__}: {w.message}" for w in caught),
            conditional_volatility=pd.Series(np.asarray(res.conditional_volatility) / s,
                                             index=train_df.index[valid], name="sigma"),
            n_obs=n_obs, tail_s1=s1_train[-h:].copy(), last_sigma2=float(sigma2_train[-1]),
            last_resid=last_resid, tail_close=close[-h:].copy(),
        )
        self._arch_result = res          # test hook (research R4 cross-check); not part of the API
        self._fitted = True
        return self

    # -- predict -------------------------------------------------------------------------------

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Forecast every test row from origin ``i - horizon`` at the fitted parameters.

        Parameters are never re-estimated; the variance filter runs forward over the visible test
        returns. Row ``i`` uses only the fitted state and test rows at positions ``<= i - horizon``.

        Under ``dist: t`` with the price target and ``horizon > 1`` the unit-variance Student-t
        quantile is applied to the cumulative ``h``-day variance. This is an approximation (sums of
        t shocks are closer to normal), so those intervals are slightly conservative (research R6).
        """
        self._check_fitted()
        st, h, n = self.fitted_, self.horizon, len(test_df)
        phi = st.alpha + st.beta
        prev_close = float(st.tail_close[-1]) if len(st.tail_close) else np.nan
        r = self._returns(test_df, prev_close=prev_close)
        s1_test = garch_filter(r, st.mu, st.omega, st.alpha, st.beta, st.last_sigma2, st.last_resid)
        # Position o = i - h maps to index i of [tail (h values) | test]; o < 0 is a training origin.
        s1_origin = np.concatenate([st.tail_s1, s1_test])[:n]
        v_h, s_h = multi_step_variance(s1_origin, st.omega, phi, h)
        q = self._quantile(st.nu)

        if self.target == "log_return":
            sigma = np.sqrt(v_h)
            mu = np.full(n, st.mu)
            out = pd.DataFrame({"y_pred": mu, "sigma": sigma, "lower": mu - q * sigma,
                                "upper": mu + q * sigma}, index=test_df.index)
        else:
            out = self._price_output(test_df, st, s_h, q)
        return self._finalize_output(out, test_df)

    def _price_output(self, test_df: pd.DataFrame, st: FittedGarchState, s_h: np.ndarray,
                      q: float) -> pd.DataFrame:
        """Rebuild the price from the cumulative return forecast (research R5)."""
        h, n = self.horizon, len(test_df)
        # Last finite, positive close at or before each origin: [tail (h) | test], forward-filled.
        closes = _ffill(np.concatenate([st.tail_close, _positive_close(test_df["close"])]))
        p_o = closes[:n]
        missing = ~np.isfinite(p_o)
        if missing.any():
            when = test_df.index[int(np.argmax(missing))]
            raise GarchForecastError(f"no positive close at or before the origin of the {h}-step "
                                     f"price forecast for {when.date()}")
        drift = h * st.mu
        sd = np.sqrt(s_h)
        m = np.log(p_o) + drift
        return pd.DataFrame({
            "y_pred": p_o * np.exp(drift),
            "sigma": np.exp(m + s_h / 2.0) * np.sqrt(np.expm1(s_h)),
            "lower": p_o * np.exp(drift - q * sd),
            "upper": p_o * np.exp(drift + q * sd),
        }, index=test_df.index)
