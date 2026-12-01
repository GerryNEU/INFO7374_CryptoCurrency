# Contract: Unified Forecaster (`src/models/base.py`)

```python
Target = Literal["price", "log_return"]
TARGET_COLUMN = {"price": "close", "log_return": "log_return"}
OPTIONAL_COLUMNS = ("sigma", "lower", "upper")

class BaseForecaster(ABC):
    name: ClassVar[str]

    def __init__(self, target: Target, horizon: int, **hyperparams): ...
    # hyperparams come from configs/models/*.yaml (in future features)

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> Self: ...

    @abstractmethod
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...

    @property
    def is_fitted(self) -> bool: ...

    @classmethod
    def from_config(cls, target: Target, exp_cfg: ExperimentCfg | None = None, **hyperparams) -> Self:
        """Build the model with horizon = exp_cfg.horizon. When exp_cfg is None, load_config()
        is used (FR-024)."""

def check_conformance(model: BaseForecaster, train_df, test_df, *, n_probe: int = 5) -> None:
    """Raise AssertionError describing the first violation."""

class NaiveForecaster(BaseForecaster):   # src/models/naive.py — reference implementation
    name = "naive"                       # y_pred[t] = last target value at or before t − horizon
```

## Input

`train_df` and `test_df` must meet these conditions:

- Each is a panel-shaped frame, as returned by `build_panel` or `load_series`.
- Each contains `TARGET_COLUMN[target]`.
- `train_df.index.max() < test_df.index.min()`.

Purge gaps between the two frames are the splitter's job, which belongs to a future feature.

## Output

- `out.index.equals(test_df.index)`.
- `set(out.columns)` is `{"y_pred"}` plus any subset of `OPTIONAL_COLUMNS`.
- `out.attrs` is `{"model": name, "target": target, "horizon": horizon}`.

## Information-set rule

`y_pred[t]` may use only `train_df` and the rows of `test_df` dated at or before
`test_df.index[i − horizon]`, where `t = test_df.index[i]`. For the first `horizon` test rows,
that means train data only.

## The conformance check enforces the following

1. `predict` before `fit` raises `NotFittedError`.
2. The output index, columns and attrs follow the rules above.
3. **Perturbation leakage test.** For `n_probe` sampled positions *i*, every `test_df` row at
   position `i − horizon + 1` or later is replaced with random noise, seeded with
   `ExperimentCfg.seed`. After that, `predict(...)["y_pred"].iloc[i]` must stay unchanged, within
   a tolerance of 1e-12.
4. `predict` does not mutate `test_df`.
