# Data Model: Direction Classifier (010)

Entities introduced or changed by this feature. Formulas and the reasons behind them are in
[research.md](./research.md). Class codes are always **−1 = down, 0 = flat, +1 = up**, and arrays
are ordered (down, flat, up).

## New entities

### DirectionConfig (`src/models/direction.py`)

Validated `configs/models/{rnn_dir,lstm_dir}.yaml` plus constructor overrides. Frozen dataclass.

| Field | Type | Rule | Source |
|-------|------|------|--------|
| n_layers | int | 1–3 | architecture |
| hidden_size | int | ≥ 1 | architecture |
| dropout | float | [0, 1) | architecture |
| window | int | ≥ 1 | inputs |
| learning_rate | float | > 0 | training |
| batch_size | int | ≥ 1 | training |
| max_epochs | int | ≥ 1 | training |
| patience | int | ≥ 1 | training |
| min_delta | float | ≥ 0 | training |
| grad_clip | float or null | > 0 or null | training |
| val_fraction | float | (0, 0.5) | training |
| min_fit_samples | int | ≥ 1 | training |
| class_weighting | str | `inverse_frequency` or `none` | training |
| band_k | float | [0, 5] | labels |
| collapse_share | float | (1/3, 1] | diagnostics |
| seed | int | ≥ 0 | `experiment.yaml` |

An unknown override raises `TypeError`, a bad value raises `ValueError`, and a YAML problem raises
`ConfigError` naming the file and key. This matches `load_recurrent_config`.

### ClassifierSummary

Diagnostics of one `fit`. Frozen dataclass.

| Field | Type | Meaning |
|-------|------|---------|
| epochs_run, best_epoch | int | early stopping |
| fit_loss, val_loss | float | weighted cross-entropy at `best_epoch` |
| stopped_early | bool | |
| n_fit, n_val, n_purged, dropped_samples | int | as in 005 |
| band | float | `k · σ_train · √h` |
| sigma_train | float | nanstd(ddof=1) of the training window's daily log returns |
| class_counts_fit | tuple[int, int, int] | fit-portion labels (down, flat, up) |
| class_weights | tuple[float, float, float] | 0 for an absent class |
| missing_classes | tuple[int, ...] | classes absent from the fit portion (warning issued) |

### DirectionClassifier (abstract) → RecurrentDirectionClassifier → RNNDirectionClassifier and LSTMDirectionClassifier

| Attribute | Type | Notes |
|-----------|------|-------|
| name | ClassVar[str] | `"rnn_dir"` or `"lstm_dir"` (the registry key and config file name) |
| horizon | int | ≥ 1 |
| target | `"direction"` | constant |
| config | DirectionConfig | |
| band_ | float | after `fit`; otherwise raises `NotFittedError` |
| summary | ClassifierSummary | after `fit` |
| is_fitted | bool | |

Constructor: `(horizon, **overrides)`. `from_config()` reads the horizon from `experiment.yaml`.

### Direction prediction frame (the output of `predict`)

| Column | dtype | Rule |
|--------|-------|------|
| p_down, p_flat, p_up | float64 | each in [0, 1]; the row sums to 1 within 1e-9 |
| y_class | int8 | argmax in {−1, 0, +1}; 0 when the top two probabilities differ by < 1e-12 |

- Index: `test_df.index`.
- `attrs = {"model": name, "target": "direction", "horizon": h, "band_k": k}`.
- Information set: row *i* uses only the training data and test rows ≤ *i − h*.

### ClassificationResult (`src/validation/classification.py`)

The counterpart of `WalkForwardResult`, compatible with it wherever the comparison code needs
that. Frozen, `eq=False`.

| Field | Type | Notes |
|-------|------|-------|
| description | RunDescription | the 002 type, with `target="direction"` and `evaluation` set to `walk_forward` or `final_holdout` |
| plan | FoldPlan | the shared plan |
| records | DataFrame | see the next table |
| fold_metrics | DataFrame | one row per fold: test_start, test_end, n_test, n_scored, accuracy, bal_acc, macro_f1, log_loss, dir_acc, n_dir_excluded, flat_share, band, collapsed, n_train_down, n_train_flat, n_train_up (from the fold model's `summary.class_counts_fit`), n_test_down, n_test_flat, n_test_up (from scored `y_true`) |
| aggregate | Series | pooled over all folds: n_test, n_scored, n_unscored, accuracy, bal_acc, macro_f1, log_loss, dir_acc, n_dir_excluded, flat_share, collapsed, n_test_down, n_test_flat, n_test_up. `comparison_table` reads it |
| mean_of_folds | Series | mean of the fold metrics |
| confusion | DataFrame | 3×3 pooled counts; index = true class, columns = predicted class |
| baselines | DataFrame | rows `majority` and `persistence`; the same metric columns as `aggregate` |
| bands | Series | band per fold (index = fold number) |
| band_k | float | |

**records**, indexed by target date (named `date`):

| Column | Meaning |
|--------|---------|
| fold | fold number |
| move | `log(C_d / C_{d−h})`, the realised h-step move (NaN if undefined) |
| band | that fold's band |
| y_true | the true class from `move` and `band` (NaN if `move` is NaN) |
| p_down, p_flat, p_up | the classifier's probabilities |
| y_class | the predicted class |
| base_majority | the training window's majority class |
| base_persistence | the class of `log(C_{d−h} / C_{d−2h})` under the fold's band |
| scored | `y_true` is finite |

### ScoredClassification (`src/app/service.py`)

The classifier counterpart of `ScoredForecast` in `RunResult.scored`.

| Field | Type |
|-------|------|
| result | ClassificationResult |
| plan | FoldPlan |
| description | RunDescription |
| metrics | DataFrame (rows `model`, `majority`, `persistence`; columns accuracy, bal_acc, macro_f1, log_loss, dir_acc, flat_share, n_scored) |

## Changed entities

| Entity | Change |
|--------|--------|
| `ModelSpec` (registry) | Adds `kind: "forecaster" \| "classifier"` (default `"forecaster"`). The classifier entries set `targets=("direction",)` and `kind="classifier"`. |
| `RunRequest` (service) | `__post_init__` sets `target = "direction"` for classifier models (FR-019b). |
| `RunResult` (service) | `scored: ScoredForecast \| ScoredClassification`. `forward: ForwardForecast \| None` (None for classifiers). Adds a `kind` property. |
| `BacktestSettings` (strategy) | Adds `min_confidence: float` in [0, 1), default 0.0 from `backtest.yaml`. |
| `BacktestDescription` (strategy) | Adds `signal_source: "forecast" \| "class"` (default `"forecast"`), `min_confidence: float` (default 0.0), `dead_band_used: bool` (default True) and `band_k: float \| None` (None for forecaster runs; the classifier's k for class runs). For class runs, `target = "direction"`. |
| Backtest ledger | Same columns. For class runs, `forecast` = the class code, `implied_move` = NaN, and `p_down`, `p_flat`, `p_up` are appended. |
| `BacktestKnobs` (app) | Adds `min_confidence`. |
| Leaderboard table | Adds `bal_acc`, `log_loss` and `flat_share` (NaN for forecasters). For classifiers, `rmse`, `mae`, `mape` and `rmse_ratio` are NaN and `dir_acc` follows FR-021a. |
| `ComparisonResult.results` | Values may be `WalkForwardResult` or `ClassificationResult`. |

## Lifecycle

```text
DirectionClassifier: unfitted ──fit(train)──► fitted (band_, summary) ──predict(test)──► prediction frame
  walk_forward_classifier: one deep copy of the template per fold → ClassificationResult (stored in RunResult)
  backtest knobs change ──► run_class_backtest(stored probabilities) → BacktestResult   (no refit)
```
