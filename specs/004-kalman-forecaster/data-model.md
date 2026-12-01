# Data Model: Kalman Filter Forecaster (004)

All entities live in memory. Nothing is persisted except the committed config file.

## KalmanConfig (from `configs/models/kalman.yaml`)

| Field | Type | Default | Validation |
|-------|------|---------|------------|
| `state_model` | str | `local_level` | one of `local_level`, `local_linear_trend` |
| `price_space` | str | `log` | one of `log`, `level`; used only for target `price` |
| `interval_level` | float | `0.95` | strictly between 0 and 1 |
| `min_train_size` | int | `30` | ≥ number of diffuse states + 2 (that is ≥ 3 for local level, ≥ 4 for local linear trend), and ≥ 1 in any case |
| `maxiter` | int | `200` | ≥ 1 |

The config is frozen once loaded. Keyword arguments to `KalmanForecaster(...)` override fields
one by one, and are validated the same way. The full schema is in `contracts/config_schema.md`.

## KalmanForecaster (subclass of `BaseForecaster`, `name = "kalman"`)

| Attribute | Set in | Meaning |
|-----------|--------|---------|
| `target`, `horizon` | `__init__` | as in the base contract; `horizon ∈ {1, 5, 10}` is required to work, and any `h ≥ 1` is accepted |
| `config` | `__init__` | the resolved `KalmanConfig` |
| `fitted_` | `fit` | `FittedKalman`, or `None` before fit |

**Lifecycle**: `unfitted → fitted`. `fit` may be called again, which replaces `fitted_`
completely. `predict` and `standardized_innovations` never change the state (FR-007).

## FittedKalman (exposed as the read-only property `summary`)

| Field | Type | Meaning |
|-------|------|---------|
| `state_model` | str | as configured |
| `observed` | str | `log_price`, `price` or `log_return`: what the filter actually saw |
| `params` | dict[str, float] | MLE variances in **original units**: `sigma2_irregular` (`H`), `sigma2_level`, and `sigma2_trend` (local linear trend only) |
| `loglike` | float | log-likelihood at the optimum, on the scaled series, excluding diffuse periods |
| `converged` | bool | optimiser convergence flag (R7) |
| `n_obs` | int | non-missing training observations used |
| `scale` | float | internal scale `c` (R5), fit on training only |
| `train_end` | Timestamp | last training index, used to check forecast windows start after it |

Internal and not part of the contract: the scaled training series, the parameter vector in
statsmodels order and the system matrices `Z`, `T`, `R`, `Q`, `H`.

**Validation at fit**:
- the training frame has the target column;
- non-missing count ≥ `min_train_size`;
- the series is not constant;
- in log space, every price is > 0;
- every parameter is finite and every variance is ≥ 0.

## Forecast table (output of `predict`)

Indexed by `test_df.index`, `float64`, columns exactly `y_pred`, `sigma`, `lower`, `upper`, and
`attrs = {"model": "kalman", "target", "horizon"}`.

**Invariants**:
- `sigma > 0`;
- `lower ≤ y_pred ≤ upper`;
- every value is finite;
- for the same fitted model, `sigma` does not decrease with `h` (FR-016).

The per-target formulas are in research R6.

## Standardized innovations (output of `standardized_innovations`)

A `pd.Series` named `innovation`, indexed like the requested window (the training window when
`df=None`). The values are `v_t / √F_t`, with `NaN` for missing observations and diffuse periods.
The series is unitless.

## Relationships

```
kalman.yaml ──► KalmanConfig ──► KalmanForecaster ──fit(train)──► FittedKalman
                                       │                              │
                                       └──predict(test)──► Forecast table (uses FittedKalman only)
                                       └──standardized_innovations(df)──► Series
```
