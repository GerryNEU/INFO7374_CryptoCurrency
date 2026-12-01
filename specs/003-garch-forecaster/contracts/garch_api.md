# Contract: GARCH(1,1) Forecaster (`src/models/garch.py`)

This contract extends the unified forecaster contract
(`specs/001-data-layer-model-interface/contracts/forecaster.md`). Everything stated there
applies unchanged. This file adds only what is specific to GARCH.

```python
InitVarianceMode = Literal["unconditional", "guideline"]
Distribution = Literal["normal", "t"]

class GarchFitError(ValueError): ...        # too few obs, constant returns, optimizer failure
class GarchForecastError(ValueError): ...   # no positive origin price (price target)

@dataclass(frozen=True)
class GarchConfig:
    init_variance: InitVarianceMode = "unconditional"
    dist: Distribution = "normal"
    interval_level: float = 0.95
    min_train_obs: int = 250
    scale: float = 100.0
    init_denominator_tol: float = 1e-6
    min_return_std: float = 1e-10

def load_garch_config(config_dir: str | Path | None = None, **overrides) -> GarchConfig:
    """Read <config dir>/models/garch.yaml (config dir from resolve_config_dir) and apply the
    overrides. An unknown key or an invalid value raises ConfigError, listing the valid
    choices."""

class GarchForecaster(BaseForecaster):
    name = "garch"

    def __init__(self, target: Target, horizon: int, *, config_dir=None, **hyperparams):
        """hyperparams may be any GarchConfig field and override the YAML file.
        Validation runs here, so a bad value fails when the model is built."""

    def fit(self, train_df: pd.DataFrame) -> "GarchForecaster": ...
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...

    @property
    def config(self) -> GarchConfig: ...
    @property
    def fitted_(self) -> FittedGarchState:   # raises NotFittedError before fit
        ...
```

Construction through the shared path also works:
`GarchForecaster.from_config("log_return", init_variance="guideline")`, which takes the horizon
from `experiment.yaml`.

## Input

- Frames as in the base contract.
- **Returns used.** The `log_return` column if present, otherwise `diff(log(close))`. This applies
  to both targets.
- **Price target.** It also needs `close`, as required by `TARGET_COLUMN`.
- **Fit rows.** Training rows with a missing return are dropped before fitting.
- **Predict rows.** In `predict`, a missing return is never dropped. It takes the expected-value
  variance step (FR-013).

## Output

| Column | `log_return` target | `price` target |
|---|---|---|
| `y_pred` | `μ̂` | `P_o · exp(h·μ̂)` (median) |
| `sigma` | `√E[σ²_i \| F_{i−h}]` (one-day) | standard deviation of the log-normal forecast price |
| `lower`, `upper` | `μ̂ ∓ q·sigma` | `P_o · exp(h·μ̂ ∓ q·√S_h)` |

Here `P_o` is the last finite, positive close at or before origin `o = i − h`. `S_h` is the summed
variance of the `h` daily returns from the origin. `q` is the two-sided quantile for
`interval_level`, under a normal or standardized-t distribution (research R5 and R6).

## Information set

Row `i` uses `fitted_` and test rows at positions `≤ i − h` only. Parameters are never
re-estimated in `predict`. The variance filter runs forward over the visible test returns at the
fixed `θ̂`.

## Errors

| Condition | Raised | Where |
|---|---|---|
| Invalid config value or unknown key | `ConfigError` | constructor |
| `predict` before `fit` | `NotFittedError` | `predict`, `fitted_` |
| Fewer than `min_train_obs` valid training returns | `GarchFitError` (states the counts required and available) | `fit` |
| Training return standard deviation `< min_return_std` | `GarchFitError` | `fit` |
| `arch` convergence flag ≠ 0 | `GarchFitError` (includes the optimizer message) | `fit` |
| Price target and no positive close at or before an origin | `GarchForecastError` (names the date) | `predict` |

## Guarantees tested

- `check_conformance` passes for `target ∈ {price, log_return}` × `h ∈ {1, 5, 10}`, under both
  `dist` values.
- `fitted_.conditional_volatility.iloc[0]**2 / fitted_.init_variance − 1 < 1e-6` under both
  `init_variance` modes, and `init_variance` matches the mode's formula at `θ̂`.
- The NumPy filter reproduces `arch`'s in-sample conditional variance. The k-step variances at the
  end of training match `arch`'s analytic forecast.
- `walk_forward` and `compare_models` (feature 002) run unchanged on the BTC and EUR/USD fixtures
  for both targets.
