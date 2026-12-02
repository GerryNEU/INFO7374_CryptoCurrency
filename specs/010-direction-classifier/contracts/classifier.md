# Contract: Direction classifier (`src/models/direction.py`)

Requirements: FR-001 to FR-010. Design: research R1–R4.

## Public API

```python
class DirectionClassifier(ABC):
    name: ClassVar[str]
    target: ClassVar[str] = "direction"
    def __init__(self, horizon: int, **overrides): ...
    @classmethod
    def from_config(cls, exp_cfg=None, **overrides) -> "DirectionClassifier": ...  # horizon from experiment.yaml
    def fit(self, train_df: pd.DataFrame) -> "DirectionClassifier": ...
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame: ...
    @property
    def band_(self) -> float: ...            # NotFittedError before fit
    @property
    def summary(self) -> ClassifierSummary: ...
    @property
    def is_fitted(self) -> bool: ...

class RNNDirectionClassifier(RecurrentDirectionClassifier):  name = "rnn_dir"
class LSTMDirectionClassifier(RecurrentDirectionClassifier): name = "lstm_dir"

def load_direction_config(name: str, overrides: dict | None = None, config_dir=None) -> DirectionConfig: ...
def direction_labels(move: np.ndarray, band: float) -> np.ndarray: ...   # float: −1/0/+1, NaN where move is NaN
def flat_band(train_returns: np.ndarray, *, k: float, horizon: int) -> float: ...
def check_classifier_conformance(model, train_df, test_df, *, n_probe=5, seed=None) -> None: ...
CLASS_COLUMNS = ("p_down", "p_flat", "p_up"); CLASSES = (-1, 0, 1)
```

## Behaviour

| Call | Guarantees |
|------|------------|
| `fit(train_df)` | Accepts a `log_return` or a `close` column. Labels come only from training rows, and samples whose label reaches past the last row are dropped (FR-003). The band and σ come from the training window only (FR-002). Raises `TrainingWindowTooShortError` when there are too few samples, and `TrainingDivergedError` on a non-finite loss. Warns (`UserWarning`) when a class is missing from the fit portion or the band is 0. Deterministic for a fixed seed (FR-010). |
| `predict(test_df)` | Before `fit`, raises `NotFittedError`. Does not mutate `test_df`. Returns the frame described in [data-model.md](../data-model.md#direction-prediction-frame-the-output-of-predict). Row *i* depends only on the training data and test rows ≤ *i − h* (FR-009). |
| `direction_labels(m, b)` | +1 if m > b, −1 if m < −b, otherwise 0. A move on the edge is 0. A NaN move gives NaN. |
| `flat_band(r, k, h)` | `k · nanstd(r, ddof=1) · √h`. 0 (with a warning) if σ is not finite or is 0. Raises `ValueError` if k < 0 or h < 1. |

## Conformance check (`check_classifier_conformance`)

It raises `AssertionError` naming the first violation:

1. `predict` before `fit` must raise `NotFittedError`.
2. The output index must equal `test_df.index`, the columns must be exactly `p_down`, `p_flat`,
   `p_up` and `y_class`, and the attrs must be as specified.
3. Rows must sum to 1 within 1e-9, every probability must be in [0, 1], and `y_class` must equal
   the argmax under the tie rule.
4. `test_df` must not be mutated.
5. **Perturbation leakage.** For each probe position *p* (random positions plus 0, h−1, h and
   n−1), perturb every numeric test value at positions ≥ *p − h + 1* and refit from the same
   seed. The outputs at positions ≤ *p* must not change, to within 1e-12.

## Tests (`tests/models/test_direction.py`, `test_direction_config.py`, `test_direction_conformance.py`)

- Config: defaults load; every bad key or value is rejected with the file and key named; an
  unknown override raises `TypeError`.
- Labels: the edge-is-flat rule, NaN propagation, √h scaling, a zero-variance window.
- `fit` never builds a label from a row beyond the training window. A spy test on `make_samples`
  checks that no target row exceeds `len(train) − 1`.
- Class weights: inverse frequency, 0 for an absent class plus a warning, and `none` gives all 1s.
- Both network types pass `check_classifier_conformance` for h ∈ {1, 5, 10}.
- Determinism: two fits give identical probabilities.
- The 005 regressors' outputs are unchanged. The existing `tests/models/test_rnn.py`,
  `test_lstm.py` and `test_recurrent*.py` pass without edits (FR-007).
- `@pytest.mark.slow`: SC-001 on the synthetic regime and random-walk processes.
