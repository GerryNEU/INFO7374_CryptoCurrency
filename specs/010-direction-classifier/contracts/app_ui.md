# Contract: App integration (`src/models/registry.py`, `src/app/`)

Requirements: FR-019 to FR-022 and User Story 4. Design: research R9.

## Registry

| Key | Label | Class | targets | kind |
|-----|-------|-------|---------|------|
| `rnn_dir` | RNN direction classifier | `RNNDirectionClassifier` | `("direction",)` | classifier |
| `lstm_dir` | LSTM direction classifier | `LSTMDirectionClassifier` | `("direction",)` | classifier |

- `build(key, target, horizon, **overrides)` ignores `target` for classifiers.
- `selectable(kind=None)` returns selectable specs, optionally filtered by kind; the order is
  forecasters first, then classifiers.
- `model_config(key)` returns the resolved `DirectionConfig` as a dict.

## Service (`service.py`)

| Item | Contract |
|------|----------|
| `RunRequest` | For a classifier `model`, `target` is set to `"direction"` on construction. So `RunRequest(..., model="lstm_dir", target="price")` equals the same request with `target="log_return"` (FR-019b). |
| `validate_request` | Accepts `target="direction"` only with a classifier model. All other checks are unchanged. |
| `run(req, ...)` | For a classifier: validate, load, then `run_classified` with no forward forecast. Returns `RunResult(kind="classifier", scored=ScoredClassification, forward=None)`. Forecaster runs are unchanged. |
| `run_classified(req, df, *, on_fold, settings, model_overrides)` | `walk_forward_classifier` on the same plan `run_scored` would build (`fold_overrides`). Errors are mapped with `to_user_error` as in `run_scored`. |
| `report.build_report` | For classifiers: `target: "direction"`, `band_k`, `bands` per fold, the `classification` metrics for the model and both baselines, the confusion matrix, `collapsed`, and no `forward` block. |
| `report.forecasts_csv` | For classifiers, the columns are date, fold, move, band, y_true, p_down, p_flat, p_up, y_class, base_majority, base_persistence. |

## Backtesting (`backtesting.py`)

| Item | Contract |
|------|----------|
| `BacktestKnobs` | Adds `min_confidence: float`. `default_knobs()` reads it from `backtest.yaml`. |
| `validate_knobs` | Requires `0 ≤ min_confidence ≤ app.yaml backtest_ui.max_min_confidence`. |
| `backtest_run(result, prices, knobs)` | Classifier runs use `run_class_backtest(result.scored.result.records[CLASS_COLUMNS], ...)`; forecaster runs are unchanged. There is never a refit. |
| `run_comparison` | Each model goes to `walk_forward` or `walk_forward_classifier` on the one shared plan. A failure is caught per model. A stored classifier run is reused when `matching_run` (normalised) finds it and its plan is identical. |
| `leaderboard` / `measure_view` / `leaderboard_csv` / `comparison_json` | Add the columns `bal_acc` ("Balanced accuracy"), `log_loss` ("Log loss") and `flat_share` ("Flat calls"). For classifier rows, `rmse`, `mae`, `mape` and `rmse_ratio` are NaN and are shown as "n/a", and `dir_acc` follows FR-021a. The classifier note is `direction classifier (band k=<k>, min confidence <c>)`. Sorting is still by `sharpe_net`. |

## Page (`streamlit_app.py`)

| Element | Contract |
|---------|----------|
| Sidebar "Model" | Lists the forecasters, then the two classifiers, by label. |
| Sidebar "Target" | Stays enabled. With a classifier selected, it shows the caption "Ignored for direction classifiers (target: direction)". |
| Forecast tab, classifier run | Header `ticker · label · Direction · h · scheme`. Shows a metrics table (model, majority, persistence), the confusion matrix, the band k with the per-fold band range, a collapse warning when it applies, the report expander, the CSV and JSON downloads, and `st.info("Trading results for this classifier are in the Backtest tab.")`. **No** forecast chart, error-metrics table or forward-forecast box (FR-019a). |
| Backtest tab | Same layout. The settings line shows `band=not used (class signal)` and `min_conf=…`. The `(request, knobs)` cache is unchanged. |
| Backtest settings panel | Adds "Minimum confidence (classifiers)" as a number input in [0, max] with the configured step. Reset restores it. Changing it re-runs only the backtest (FR-020). |
| Compare tab | The multiselect offers every selectable model. The default selection is forecasters only. Classifier rows appear in the table and in the equity overlay. |
| Holdout | Unchanged: the app refuses to run unless `holdout.mode: dev` (FR-022). |

## Tests (`tests/app/test_service.py`, `test_backtesting.py`, `test_report.py`, `test_streamlit_app.py`, `tests/models/test_registry.py`)

- Request normalisation and equality, and reuse in `state.results` when only the target
  changes.
- A classifier run produces `forward=None`, the report has no forward block, and the CSV has the
  classification columns.
- AppTest page tests:
  - a classifier run shows the classification table and the info note and no `scored_chart`;
  - the Backtest tab shows "not used (class signal)";
  - changing min confidence does not call fit (a spy on `fit`);
  - forecaster pages are unchanged (the existing tests pass).
- Leaderboard with a forecaster, a classifier and naive: shared span and n/a cells, `dir_acc`
  follows FR-021a, CSV/JSON hold the new columns, and a failing classifier lands in `failed`.
