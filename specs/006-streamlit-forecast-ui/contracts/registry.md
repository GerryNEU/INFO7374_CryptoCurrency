# Contract: Model Registry (`src/models/registry.py`)

Consumers: the UI (006), the backtester (007), the leaderboard (008). They depend only on this
module and on `BaseForecaster`; none imports a concrete model class directly.

```python
@dataclass(frozen=True)
class ModelSpec:
    key: str                       # == cls.name
    label: str
    cls: type[BaseForecaster]
    targets: tuple[str, ...] = ("price", "log_return")
    user_selectable: bool = True

REGISTRY: Mapping[str, ModelSpec]  # ordered: garch, kalman, rnn, lstm, naive (read-only view)
BASELINE_KEY: str = "naive"

def selectable() -> list[ModelSpec]: ...
    # the four guideline models, in display order (excludes naive)

def get(key: str) -> ModelSpec: ...
    # KeyError("unknown model 'x'; known: garch, kalman, rnn, lstm, naive")

def build(key: str, target: str, horizon: int, **overrides) -> BaseForecaster: ...
    # fresh, unfitted instance; overrides go to the constructor (tests pass tiny RNN/LSTM settings)
    # ValueError if target not in spec.targets

def model_config(key: str) -> dict[str, Any]: ...
    # resolved hyperparameters for the report (FR-020, SC-005); {} for naive
```

Guarantees:

- `REGISTRY[k].cls.name == k` for every entry.
- `build` never fits and never reads data.
- Adding a model = one new `ModelSpec` line; no UI change (FR-010).
- `REGISTRY` cannot be mutated by callers (`MappingProxyType`).
