# Contract: Recurrent forecasters (`src/models/sequence.py`, `recurrent.py`, `rnn.py`, `lstm.py`)

## Public API

```python
# src/models/sequence.py  (NumPy only)
def make_samples(r: np.ndarray, *, window: int, horizon: int,
                 target: Literal["price", "log_return"]) -> SequenceSamples: ...
def split_samples(samples: SequenceSamples, *, horizon: int, val_fraction: float,
                  min_fit_samples: int) -> SampleSplit: ...
def prediction_windows(r: np.ndarray, decision_rows: np.ndarray, *, window: int) -> np.ndarray: ...
class TrainingWindowTooShortError(ValueError): needed: int; given: int

# src/models/recurrent.py
class TrainingDivergedError(RuntimeError): epoch: int
@dataclass(frozen=True) class RecurrentConfig: ...          # data-model.md
@dataclass(frozen=True) class TrainingSummary: ...           # data-model.md
def load_recurrent_config(name: str, overrides: dict | None = None,
                          config_dir: str | Path | None = None) -> RecurrentConfig: ...

class RecurrentForecaster(BaseForecaster):                   # abstract
    def __init__(self, target: Target, horizon: int, **overrides): ...
    def fit(self, train_df: pd.DataFrame) -> "RecurrentForecaster": ...
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...
    @property
    def summary(self) -> TrainingSummary: ...                # NotFittedError before fit
    def _build_net(self, cfg: RecurrentConfig) -> torch.nn.Module: ...   # abstract

# src/models/rnn.py / lstm.py
class RNNForecaster(RecurrentForecaster):  name = "rnn"
class LSTMForecaster(RecurrentForecaster): name = "lstm"
```

`BaseForecaster.from_config(target)` works unchanged. The horizon comes from `experiment.yaml`,
and the hyperparameters come from `configs/models/<name>.yaml`.

## Behaviour

| # | Rule | Spec |
|---|---|---|
| B1 | `__init__` validates the merged config and raises on invalid values. Network weights are not created until `fit`. | FR-021, FR-022 |
| B2 | `fit` needs `train_df[target_column]`. It also needs `log_return` or `close` (for `r`), and `close` for the price target. A missing column raises `ValueError` naming it. | FR-010 |
| B3 | `fit` seeds from `config.seed`, then builds samples, splits them, fits the scalers on the fit portion, trains, restores the best epoch, and computes `σ_r` and the collapse flag. | FR-014–019, 023, 026, 029 |
| B4 | `fit` raises `TrainingWindowTooShortError` when the window is too short, and `TrainingDivergedError` on a non-finite loss. No partially fitted state is left behind: `is_fitted` stays False. | Edge cases |
| B5 | `predict` raises `NotFittedError` before `fit`, does not modify `test_df`, and uses only the stored tail plus test rows `≤ i − h` for position `i`. | FR-005, FR-006 |
| B6 | Output: `y_pred`, `sigma`, `lower` and `upper`, all finite, indexed by `test_df.index`, through `_finalize_output`. | FR-004, FR-027, FR-028 |
| B7 | Same data, config and seed give bit-identical output. | FR-023, SC-004 |
| B8 | Columns other than `close`/`log_return` (factors, `close_raw`, volume, …) have no effect on the output. | FR-010 |
| B9 | Training and inference run only on CPU, in float64. | FR-020 |

## Test obligations (Constitution VII)

| Test | Kind | Proves |
|---|---|---|
| `make_samples` index invariants on an arange series | fast, leakage | inputs `≤ t < target` (FR-013) |
| `split_samples` gap `≥ h` for h ∈ {1, 5, 10}; too-short window error | fast, leakage | US3-3, FR-016 |
| Scaler unchanged when validation-slice and test rows are perturbed | fast, leakage | FR-015 |
| `check_conformance` × {rnn, lstm} × {price, log_return} × {1, 5, 10} with a tiny config | fast | SC-001 |
| Reproducibility: two fits give identical output; a different seed gives different output | fast | SC-004 |
| Factor columns ignored (output equal with and without extra columns) | fast | B8 |
| Price rebuild formula; anchor fallback on a non-positive close; bounds ordered and positive | fast | FR-012, FR-028 |
| Collapse flag set for constant validation forecasts and unset otherwise | fast | FR-029 |
| Config validation errors (layers = 4, hidden = 0, …) | fast | FR-022 |
| Guideline equations: one `nn.RNN` step equals the hand-computed `tanh(b + W h + U x)`; same for the LSTM cell update | fast | FR-007, FR-008 |
| AR(1) φ = 0.5, n = 1,500: RMSE ≥ 10% below always-zero, within 15% of the oracle | **slow** | SC-002 |
| 95% interval coverage in [88%, 99%] on AR(1) | **slow** | SC-008 |
| `compare_models([rnn, lstm])` on a price series reports naive ratios; all forecasts finite and > 0 | **slow** | FR-025, SC-007 |
