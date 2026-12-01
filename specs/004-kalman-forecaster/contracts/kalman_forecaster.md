# Contract: `src/models/kalman.py`

This module extends the unified contract in
`specs/001-data-layer-model-interface/contracts/forecaster.md`. Everything in that contract
applies, and this file lists only what is specific to the Kalman forecaster.

## Public names

```python
class KalmanForecaster(BaseForecaster):
    name = "kalman"

    def __init__(self, target: Target, horizon: int, *,
                 state_model: str | None = None, price_space: str | None = None,
                 interval_level: float | None = None, min_train_size: int | None = None,
                 maxiter: int | None = None, config_dir: str | Path | None = None): ...
    # None → value from models/kalman.yaml. If every override is given, the file is not read.

    @classmethod
    def from_config(cls, target, exp_cfg=None, **overrides) -> "KalmanForecaster": ...
    # horizon from experiment.yaml (base class), hyperparameters from kalman.yaml

    def fit(self, train_df: pd.DataFrame) -> "KalmanForecaster": ...
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...
    def standardized_innovations(self, df: pd.DataFrame | None = None) -> pd.Series: ...

    @property
    def summary(self) -> FittedKalman: ...          # raises NotFittedError before fit

@dataclass(frozen=True)
class KalmanConfig: ...      # see data-model.md
@dataclass(frozen=True)
class FittedKalman: ...      # see data-model.md
class KalmanConvergenceWarning(UserWarning): ...
def load_kalman_config(config_dir: str | Path | None = None) -> KalmanConfig: ...
```

## Behaviour

| Call | Guarantees | Errors |
|------|------------|--------|
| `fit(train_df)` | Variances estimated by MLE on `train_df[target_column]` only (FR-006). Missing values are allowed (FR-017). Returns `self`. Does not mutate `train_df`. | `ValueError` if the column is missing, there are fewer than `min_train_size` non-missing values, the series is constant, a non-positive price is found in log space (message names the date and `price_space: level`), or a parameter is non-finite or negative. Emits `KalmanConvergenceWarning` when the optimiser did not converge, and still returns. |
| `predict(test_df)` | Rows follow the training window in order. The output schema is the base one with all four columns (FR-004). Row `i` depends only on the training window and `test_df` rows `≤ i − h` (FR-012). Parameters are unchanged (FR-007). Never smooths (FR-011). | `NotFittedError` before fit. `ValueError` if `test_df.index.min() <= summary.train_end` or the target column is missing. A non-positive price in log space becomes `NaN` with a `UserWarning` (FR-018). |
| `standardized_innovations(df=None)` | `df=None` gives the training window. Otherwise `df` must start after `train_end` and the training filter is continued through it. Value at row `t` uses data `≤ t` only (FR-020). | `NotFittedError` before fit. `ValueError` for an overlapping or earlier `df`. |
| `summary` | A `FittedKalman`, with variances in original units. | `NotFittedError` before fit. |

## Output formulas

The filtered origin state is `(a_o, P_o)` with `o = n_train + i − h`. Then
`μ = Z Tʰ a_o`, `s² = Z (Tʰ P_o Tʰ′ + Σ_{j<h} Tʲ RQR′ Tʲ′) Z′ + H` (in original units), and
`q = Φ⁻¹((1 + interval_level) / 2)`.

| Observed series | `y_pred` | `sigma` | `lower` / `upper` |
|-----------------|----------|---------|-------------------|
| `log_price` (target price, `price_space: log`) | `exp(μ)` | `sqrt((exp(s²) − 1) · exp(2μ + s²))` | `exp(μ ∓ q s)` |
| `price` (target price, `price_space: level`) | `μ` | `s` | `μ ∓ q s` |
| `log_return` | `μ` | `s` | `μ ∓ q s` |

## Not part of this contract

- Registration in a model registry (feature 006).
- Exogenous regressors.
- Smoothed estimates. These are deliberately unavailable from this class.
