# Data Model: RNN and LSTM Forecasters

Every object lives in memory. Nothing is persisted. Model checkpoints are out of scope, and
`models/checkpoints/` stays unused.

## RecurrentConfig (frozen dataclass, `src/models/recurrent.py`)

This is the validated contents of `configs/models/<name>.yaml`, merged with constructor overrides
(research R11).

| Field | Type | Rule | Default (YAML) |
|---|---|---|---|
| `n_layers` | int | 1 ≤ v ≤ 3 | 2 |
| `hidden_size` | int | ≥ 1 | 16 |
| `window` | int | ≥ 1 (`L`) | 20 |
| `dropout` | float | 0 ≤ v < 1 | 0.0 |
| `learning_rate` | float | > 0 | 0.001 |
| `batch_size` | int | ≥ 1 | 32 |
| `max_epochs` | int | ≥ 1 | 200 |
| `patience` | int | ≥ 1 | 10 |
| `min_delta` | float | ≥ 0 | 0.0 |
| `grad_clip` | float or null | > 0 or null (off) | 1.0 |
| `val_fraction` | float | 0 < v < 0.5 | 0.15 |
| `min_fit_samples` | int | ≥ 1 | 32 |
| `interval_level` | float | 0 < v < 1 | 0.95 |
| `collapse_threshold` | float | 0 ≤ v < 1 | 0.10 |
| `seed` | int | ≥ 0 | `experiment.yaml → seed` |

An invalid value raises `ConfigError("<file>: <key>: must be …, got …")`, or `ValueError` naming
the argument when it came from a constructor override (FR-022).

## SequenceSamples (`src/models/sequence.py`, NumPy only)

This is built from one return array `r` (length `n`), `L`, `h` and the target kind.

| Field | Shape / type | Meaning |
|---|---|---|
| `decision_rows` | int[N] | the row `t` of each valid sample, strictly increasing |
| `X` | float64[N, L] | `r[t−L+1 .. t]` (may contain NaN; filled after scaling) |
| `y` | float64[N] | `Σ r[t+1..t+h]` (price) or `r[t+h]` (log return) |
| `dropped` | int | candidate samples dropped for a NaN target |

**Invariants** (leakage tests, FR-013):

- every input index is `≤ t`;
- every target index is `> t` and `≤ n − 1`.

## SampleSplit (`src/models/sequence.py`)

| Field | Meaning |
|---|---|
| `fit` | indices of fit samples: decision row `≤ t_v − 2h` |
| `purged` | indices dropped between the two slices (`2h − 1` at most) |
| `val` | the last `max(2, ceil(val_fraction·N))` samples |
| `last_fit_row` | the largest decision row in `fit`; the scalers are fit on rows `≤` this |

**Invariant** (US3 scenario 3): `min(val target row) − max(fit target row) − 1 ≥ h`.

**Failure**: `TrainingWindowTooShortError(needed=…, given=…)` when `len(fit) < min_fit_samples`
or `len(val) < 2`.

## TrainingSummary (frozen dataclass)

| Field | Type | Meaning |
|---|---|---|
| `epochs_run` | int | epochs completed |
| `best_epoch` | int | 1-based epoch whose weights were kept |
| `fit_loss` | float | fit-portion MSE (scaled units) at `best_epoch` |
| `val_loss` | float | validation MSE (scaled units) at `best_epoch` |
| `stopped_early` | bool | patience triggered before `max_epochs` |
| `n_fit`, `n_val`, `n_purged` | int | sample counts |
| `dropped_samples` | int | `SequenceSamples.dropped` |
| `anchor_fallbacks` | int | price target: count from the most recent `predict` where the anchor close was missing or ≤ 0 and an earlier positive close was used (0 for the log-return target) |
| `sigma_r` | float | validation RMSE in original target units (R9) |
| `spread_ratio` | float | `std(ŷ_val)/std(y_val)` |
| `collapsed` | bool | `spread_ratio < collapse_threshold` |

`anchor_fallbacks` is the only field that `predict` updates. It is diagnostic and has no effect on
forecasts, so FR-006 still holds.

## RecurrentForecaster (abstract, subclass of `BaseForecaster`)

**State**

| Attribute | Set by | Meaning |
|---|---|---|
| `target`, `horizon` | `__init__` | from the contract |
| `config` | `__init__` | `RecurrentConfig` |
| `_net` | `fit` | `torch.nn.Module` (float64, CPU, `eval()` after fit) |
| `_x_scaler`, `_y_scaler` | `fit` | `StandardScaler` from `src.data.transforms` |
| `_tail` | `fit` | the last `L + h` rows of `close` and `log_return` from `train_df` |
| `_z` | `fit` | the normal quantile for `interval_level` |
| `summary` | `fit` | `TrainingSummary` (`AttributeError`/`NotFittedError` before fit) |

**Lifecycle**

```
built (unfitted) --fit(train_df)--> fitted --predict(test_df)--> fitted (unchanged; same output)
      ^                                 |
      +---- copy.deepcopy (002 runner) -+   fit() again on a fitted model: refits from scratch
```

Subclasses: `RNNForecaster(name="rnn")` and `LSTMForecaster(name="lstm")`. They only implement
`_build_net(cfg) -> nn.Module`.

## Forecast table (unchanged contract; feature 001)

Index = `test_df.index`. The columns are `y_pred`, `sigma`, `lower` and `upper`, all float64 and
finite. `attrs = {"model", "target", "horizon"}`. The formulas are in research R9. Invariant:
`lower ≤ y_pred ≤ upper`. For the price target, all four columns are `> 0`.
