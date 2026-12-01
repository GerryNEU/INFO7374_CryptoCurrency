# Data Model: GARCH(1,1) Forecaster

**Feature**: `003-garch-forecaster` | **Date**: 2026-12-01 | **Research**: [research.md](./research.md)

All entities live in `src/models/garch.py`. Units are **raw** unless stated otherwise: log returns
as decimals, variances in squared decimal returns, prices in the series' currency.

---

## GarchConfig (frozen dataclass)

This is the validated contents of `configs/models/garch.yaml`, after constructor overrides are
applied. The file schema is in [contracts/config_schema.md](./contracts/config_schema.md).

| Field | Type | Default | Validation |
|---|---|---|---|
| `init_variance` | `"unconditional" \| "guideline"` | `unconditional` | One of the two values. Otherwise `ConfigError` lists both (US3-3). |
| `dist` | `"normal" \| "t"` | `normal` | One of the two values. |
| `interval_level` | float | `0.95` | `0 < level < 1`. |
| `min_train_obs` | int | `250` | `≥ 10`. |
| `scale` | float | `100.0` | `> 0`. |
| `init_denominator_tol` | float | `1.0e-6` | `> 0`. |
| `min_return_std` | float | `1.0e-10` | `> 0`. |

## GarchForecaster (subclass of `BaseForecaster`)

| Attribute | Type | Notes |
|---|---|---|
| `name` | `ClassVar[str] = "garch"` | Goes into the output `attrs["model"]`. |
| `target` | `"price" \| "log_return"` | Inherited. |
| `horizon` | int ≥ 1 | Inherited. Defaults from `experiment.yaml` through `from_config`. |
| `config` | `GarchConfig` | Built at construction: the file, overridden by keyword arguments. |
| `hyperparams` | dict | Inherited. Holds the explicit overrides only, which matters for `deepcopy` and reproducibility. |
| `fitted_` | `FittedGarchState \| None` | Set by `fit`. Accessing it before `fit` raises `NotFittedError`. |

**Lifecycle**: `constructed` → `fit(train_df)` → `fitted`. `predict` may be called any number
of times and never changes the state. Calling `fit` again replaces `fitted_`. The walk-forward
runner always works on a fresh `deepcopy` of an unfitted template.

## FittedGarchState (frozen dataclass)

This is the read-only result of `fit`, exposed as the `fitted_` property. It covers FR-014 and
gives no extra forecast columns.

| Field | Type | Meaning |
|---|---|---|
| `mu`, `omega`, `alpha`, `beta` | float | Raw-unit estimates (R3). |
| `nu` | float \| None | Student-t degrees of freedom. `None` under `normal`. |
| `persistence` | float | `alpha + beta`. |
| `long_run_variance` | float \| None | `omega / (1 − persistence)` when `1 − persistence ≥ init_denominator_tol`, otherwise `None`. |
| `init_variance_mode` | str | The convention used. |
| `init_variance` | float | `σ_1²` actually used, in raw units. |
| `init_fallback` | bool | `True` if the R2 guard replaced the formula at `θ̂`. |
| `warnings` | `tuple[str, ...]` | Optimizer and data warnings captured during `fit`. |
| `conditional_volatility` | `pd.Series` | In-sample `σ_t`, indexed by the non-missing training dates. |
| `n_obs` | int | Non-missing training returns used. |
| `tail_s1` | `np.ndarray` (len `horizon`) | One-step variances `s1[t]` for the last `horizon` training rows. These are the origins for test positions `i < h` (R4). |
| `last_sigma2`, `last_resid` | float | Filter state at the last training row. This is where the test-window recursion starts. |
| `tail_close` | `np.ndarray` (len `horizon`) | The last `horizon` training closes, forward-filled to finite and positive. Used for price origins. Recorded for both targets. |

**Invariants**:
- `alpha ≥ 0`, `beta ≥ 0`, `omega > 0` and `persistence ≤ 1`.
- `init_variance > 0`.
- `conditional_volatility.iloc[0]**2 == init_variance` to a relative error below 1e-6 (SC-004).

## Forecast table (output of `predict`)

This is the standard contract frame (feature 001, `contracts/forecaster.md`):

- **Index**: `test_df.index`.
- **Columns**: `y_pred`, `sigma`, `lower` and `upper`, all float64.
- **`attrs`**: `{"model": "garch", "target": <target>, "horizon": <h>}`.

The formulas for each target are in R5.

**Row `i` depends only on**:
- `fitted_`;
- test rows at positions `≤ i − h`. These supply `log_return` (or `close`, to derive returns)
  and, for the price target, `close`.

**Invariants**:
- No values are missing, because missing returns take the expected-value step (FR-013).
- `lower < y_pred < upper` and `sigma > 0`.

## Internal: `_InitVarianceGARCH` (subclass of `arch.univariate.GARCH`)

This is a GARCH(1,1) whose `compute_variance` replaces the backcast with
`(V0(θ) − ω)/(α + β)`, so that `σ²[0] = V0(θ)` (R1). It carries `mode`, `tol` and
`fallback_variance`, the sample variance of the scaled training returns. It is private and is not
part of the contract.

## Pure helpers (unit-tested directly)

- `initial_variance(omega, alpha, beta, *, mode, tol, fallback) -> tuple[float, bool]`
  returns `(V0, used_fallback)`.
- `garch_filter(returns, mu, omega, alpha, beta, sigma2_start, resid_start) -> np.ndarray`
  returns `s1` for each row. A missing return takes the expected-value step.
- `multi_step_variance(s1, omega, phi, h) -> (v_h, S_h)` gives the `h`-step and cumulative
  variances for each origin, using the general formula in R4.
