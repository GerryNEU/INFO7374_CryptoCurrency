# Research: Direction Classifier (010)

Phase 0 of [plan.md](./plan.md). Each entry records a decision, why it was made and what else was
considered. Requirement ids (FR-xxx, SC-xxx) refer to [spec.md](./spec.md).

## R1. Contract: a separate `DirectionClassifier` base, not a `BaseForecaster`

**Decision**: Add a new abstract base class, `DirectionClassifier`, in
`src/models/direction.py`:

- `fit(train_df) -> self`.
- `predict(test_df) -> DataFrame` indexed by `test_df.index`, with exactly these columns:
  `p_down`, `p_flat`, `p_up` (float64, each row sums to 1) and `y_class` (int8 in {−1, 0, +1}).
- `attrs = {model, target: "direction", horizon, band_k}`.
- `band_` (the fitted flat band) and `summary` (a `ClassifierSummary`) are properties set by `fit`.
- `check_classifier_conformance(model, train, test)` mirrors `check_conformance`. It checks that
  `predict` before `fit` raises `NotFittedError`, the output schema and attrs, that `test_df` is
  not mutated, that probabilities sum to 1 within 1e-9, that `y_class` equals the argmax (or 0 on
  a tie), and runs the same perturbation leakage probe, which compares every output column.

**Rationale**:
- Constitution III allows only `y_pred`, `sigma`, `lower` and `upper` in the forecaster schema
  and forbids model-specific columns.
- Squeezing the probabilities into `y_pred` doesn't work. Encoding `P(up) − P(down)` would
  disagree with the argmax class (for example p = (0.2, 0.5, 0.3): the argmax is flat but the
  sign is up). Encoding the class code would make RMSE/MAE meaningless and lose the
  probabilities, which the log-loss metric (FR-012) and the confidence threshold (FR-015) need.
- Constitution III expects this extension: "a softmax output is reserved for an explicit
  direction-classification extension".

**Alternatives considered**:
- *A `BaseForecaster` subclass with `y_pred = class code`, with probabilities exposed through a
  side method (the Kalman-innovations pattern).* Rejected. `walk_forward` deep-copies the model
  for each fold and throws it away, so the per-fold probabilities would be lost unless the runner
  changed anyway. The forecast-error metrics would also be nonsense.
- *Widening `ALLOWED_COLUMNS`.* Rejected: it would need a constitution amendment, and it would
  leak classifier semantics into every forecaster consumer.

## R2. Labels and the volatility-scaled flat band

**Decision**:

- **Move.** For a sample whose decision row is `t`, `m_t = Σ r[t+1 .. t+h]`, the cumulative log
  return, which equals `log(C_{t+h} / C_t)`. This is exactly what
  `make_samples(..., target="price")` in `src/models/sequence.py` already produces as `y`.
- **Band.** `b = k · σ_train · √h`, where `σ_train` is the `nanstd(ddof=1)` of the training
  window's daily log returns, over **all** training rows (the fit portion and the
  early-stopping tail together). Both are training data; the spec says "training window".
  `k` is read from `configs/models/<key>.yaml → labels.band_k` (default 0.25, range [0, 5]).
- **Class rule.** up if `m > b`, down if `m < −b`, otherwise flat. A move exactly on the edge
  counts as flat.
- **Degenerate windows.** If `σ_train` is 0 or not finite, then `b = 0` and a `UserWarning` is
  raised ("zero-variance training window: flat band is 0").
- **Test labels.** In the validation layer, the test label of target row `d` uses
  `m = log(C_d / C_{d−h})` and the **fold's** fitted band (`model.band_`). It never uses a band
  recomputed on test data.

**Rationale**:
- Reusing `make_samples` keeps FR-003 automatic. Its sample range `t ≤ n − h − 1` already drops
  every sample whose label reaches past the last training row.
- `split_samples` already purges `2h − 1` samples between the fit portion and the validation
  tail, so early-stopping labels cannot overlap fit labels.
- Scaling by √h keeps the share of flat labels roughly stable across h ∈ {1, 5, 10} under a
  random walk.

**Alternatives considered**:
- *Fitting σ on the fit portion only.* No leakage benefit: the validation tail is training data,
  and its labels are already purged. Rejected for simplicity.
- *σ from an EWMA or GARCH.* That would be a time-varying band. It is more adaptive but harder
  to explain and to test. Deferred.

## R3. Network and training loop: a new module, with the 005 regressors left untouched

**Decision**:

- **Module.** `src/models/direction.py` implements `RecurrentDirectionClassifier`, an abstract
  class that subclasses `DirectionClassifier`, plus two concrete classes:
  `RNNDirectionClassifier` (`nn.RNN`, tanh) and `LSTMDirectionClassifier` (`nn.LSTM`).
- **Head.** `SequenceClassifier` is a recurrent stack followed by
  `nn.Linear(hidden_size, 3)`, which outputs logits. The softmax is applied at predict time,
  and training uses `nn.CrossEntropyLoss`, which includes the log-softmax. This is the
  guideline's `o(t) = c + V h(t)` followed by a softmax.
- **Reused from 005** (FR-004):
  - `make_samples`, `split_samples`, `prediction_windows` and `rows_needed` from
    `src/models/sequence.py`;
  - `StandardScaler` (x only) from `src/data/transforms.py`, fitted on `r[: last_fit_row + 1]`
    exactly as 005 does;
  - `_deterministic` and `_log_returns` from `src/models/recurrent.py`;
  - float64 on CPU, `torch.random.fork_rng`, seeded from `experiment.yaml`.
- **Own training loop** (about 50 lines), kept parallel to `RecurrentForecaster._train`:
  - Adam, chronological unshuffled mini-batches, gradient clipping;
  - early stopping on the **validation weighted cross-entropy**, with the best weights restored;
  - `TrainingDivergedError` on a non-finite loss.
- **Class weights** (FR-005), when `training.class_weighting: inverse_frequency` (the default):
  - `w_c = n_fit / (3 · n_c)` for each class present in the fit portion;
  - weight 0 for an absent class, which also triggers a warning naming it;
  - with `none`, every weight is 1.
- **Config.** `configs/models/rnn_dir.yaml` and `configs/models/lstm_dir.yaml`, validated by
  `load_direction_config(name, overrides)`:
  - the `architecture`, `inputs` and `training` sections use the same keys and ranges as 005,
    plus `training.class_weighting`;
  - there is no `uncertainty` section;
  - a new `labels` section holds `band_k`;
  - `diagnostics` holds `collapse_share` (default 0.95).

**Rationale**:
- FR-007 requires the regressors and their outputs to stay unchanged. Refactoring
  `RecurrentForecaster._train` to take a pluggable loss would touch code whose outputs are pinned
  by the 005 tests.
- The duplicated loop is small, and the config validator is shared: `_validate` and the range
  tables are imported from `recurrent.py`, with the new keys added locally.

**Alternatives considered**:
- *Generalising `RecurrentForecaster` with a `head`/`loss` strategy.* Less code, but it risks
  bit-level changes to the 005 results and their tests. Rejected for this feature; it can be a
  later refactor once both are covered by tests.
- *Using scikit-learn metrics and class weights.* Rejected: it would be a new core dependency
  (constitution, Technology) for about 40 lines of NumPy.

## R4. Prediction and the information set

**Decision**:

- `predict` follows 005's tail mechanism. `fit` keeps the last `window + h` training returns.
- For each test position `i`, the decision row is `d_i = T + i − h`, and the input window is
  `r[d_i − L + 1 .. d_i]`. So the output for test row `i` uses only training rows and test rows
  at positions ≤ `i − h`, which is the same information-set rule as `BaseForecaster` (FR-009).
- **Tie rule.** `y_class` is the argmax; when the top two probabilities differ by less than
  1e-12, it is 0 (flat). Ties are practically unreachable in float64, but the rule is
  deterministic and tested with a stub model.
- **Input column.** Like 005, the classifier reads `log_return` if that column is present and
  rebuilds it from `close` otherwise. It never needs `close` for the output itself. The app
  passes the full `load_series` frame.

## R5. Classification walk-forward: `src/validation/classification.py`

**Decision**:

- **Entry point.** `walk_forward_classifier(template, df, *, asset, label=None, plan=None,
  on_fold=None, **fold_overrides) -> ClassificationResult`.
- **Fold logic** mirrors `runner.walk_forward`:
  - the same `make_fold_spec(template.horizon)` / `make_folds` call;
  - the same check that the plan's purge gap is at least the horizon;
  - `set_seed` and a deep copy of the template for each fold;
  - fit on the train rows, predict on `purge + test`, drop the purge rows;
  - the same `WalkForwardError` wrapping and the same `on_fold` progress callback.
- **Records**, one per test row: `fold`, `move` (the realised `log(C_d / C_{d−h})`, by position
  in the full frame), `band`, `y_true` (the class from `move` and that fold's band; NaN if the
  move is undefined), `p_down`, `p_flat`, `p_up`, `y_class`, `base_majority`,
  `base_persistence` and `scored`.
- **Baselines** (FR-013), both scored on the same rows:
  - *majority*: the most frequent class among the training window's labels, computed by
    the runner with the same band and `make_samples`; a tie goes to flat;
  - *persistence*: the class of the realised move over the last `h` bars before the decision
    row, `log(C_{d−h} / C_{d−2h})`, with the fold's band.
- **Description.** The result reuses the 002 `RunDescription` unchanged, with
  `target="direction"`. `band_k` and the band for each fold live in a separate `bands` field on
  `ClassificationResult`, not in the description.
- **Final holdout.** `final_classification(template, ticker, start, end, ...)` in
  `src/validation/final_eval.py` reuses `final_evaluation`'s gating, data loading, single-fold
  build and JSON-lines log. The shared parts are extracted into `_holdout_frame()` and
  `_log_run()` helpers, which `final_evaluation` itself also calls, so behaviour is unchanged
  and covered by the existing tests.
- **Leakage check.** `check_classifier_walk_forward_leakage(template, df, fold=...)` in
  `src/validation/leakage.py`. It perturbs every row after a fold's test window and asserts that
  the probabilities, classes, bands and baselines of folds ≤ that fold are unchanged
  (SC-003).

**Rationale**: the same plan objects (`FoldPlan`) are used, so a classifier and the forecasters
in a comparison are scored and backtested on identical rows (FR-011, FR-018).

**Alternatives considered**:
- *Generalising `walk_forward` to accept either contract.* The `_run_fold` body (the `y_pred`
  checks, `OPTIONAL_COLUMNS` and the target column) is forecaster-specific, so the branching
  would obscure a NON-NEGOTIABLE code path. Rejected in favour of a parallel 80-line runner that
  reuses the fold plan and the error types.

## R6. Classification metrics: `src/validation/classification_metrics.py` (NumPy)

**Decision**: `classification_metrics(y_true, y_class, proba, *, move=None) -> dict`. It scores
rows where `y_true` is finite and returns:

- `n_scored`;
- `accuracy`;
- `bal_acc`: the mean of per-class recall over classes present in `y_true`;
- `macro_f1`: the mean F1 over classes that appear in `y_true` or `y_class`. A class with
  neither is excluded, and a per-class F1 that is undefined is reported as NaN (spec edge case);
- `log_loss`: the mean of `−log(max(p_true, 1e-15))`;
- `confusion`: a 3×3 integer matrix, rows = true class and columns = predicted class, in the
  order (−1, 0, +1);
- `class_counts` for the true and predicted classes;
- `dir_acc`, `n_dir_excluded` and `flat_share`, computed as in R7.

The baselines get the same dictionary. Their `log_loss` comes from one-hot probabilities clipped
at 1e-15, which is very large by design and is labelled as such in the UI.

**Collapse flag**: `collapsed = max(predicted-class share on the scored test rows) ≥
diagnostics.collapse_share` (default 0.95). It is recorded for each fold and overall, and the app
shows it as a warning, just as 005 does for a collapsed regressor.

## R7. Directional accuracy for classifier rows (FR-021a)

**Decision**:

- `dir_acc` is computed on scored rows where `y_class ≠ 0`.
- It uses the 002 sign rule against `move`. Rows whose `move` is exactly 0 or not finite are
  excluded and counted in `n_dir_excluded`.
- `flat_share` is the number of scored rows with `y_class == 0` divided by the number of
  scored rows.
- The calculation calls `src.validation.metrics.directional_accuracy(move[mask], y_class[mask])`,
  so the rule is literally the same function the forecasters use.
- The argmax class is used, not the confidence-filtered decision: minimum confidence is a
  backtest setting (R8), and accuracy must not change when the user moves a trading knob.

## R8. Trading signal: classes → directions → the existing engine

**Decision**:

- **New setting.** `min_confidence` in `configs/backtest.yaml` (default `0.0`, valid range
  [0, 1)), added to `BacktestSettings`. Forecaster backtests ignore it.
- **`class_directions(proba, settings) -> Series`** in `src/strategy/signals.py`:
  - the result is −1, 0 or +1 by target date;
  - the class is the argmax with the R4 tie rule;
  - it becomes 0 when `max p < min_confidence`;
  - in `long_only` mode, −1 becomes 0.
- **`run_class_backtest(proba, prices, *, asset, horizon, settings=None, meta=None)`** in
  `src/strategy/engine.py`. The body of `run_backtest` is split at the point where directions
  exist:
  - `run_backtest` computes `implied_move` → `directions(...)` → `_run_directions(s, ...)`;
  - `run_class_backtest` builds `s` from `class_directions`, applies the same missing-forecast
    policy and `first` masking, and then calls the same `_run_directions`.
  - Exposure, sleeves, fills, costs, the undefined-return handling, buy-and-hold and the summary
    are shared code, so there is no re-implementation (SC-004).
- **Ledger.** It keeps the same columns. `forecast` holds the class code, `implied_move` is NaN,
  and three columns are added for class runs only: `p_down`, `p_flat` and `p_up`.
- **`BacktestDescription` gains three fields:**
  - `signal_source`: `"forecast"` or `"class"`;
  - `min_confidence`;
  - `dead_band_used`: a bool, False for class runs.
  - Its `__str__` prints `band=not used (class signal)` and `min_conf=…` for class runs. The
    target is reported as `"direction"`.
- **`backtest(result, prices)`** dispatches on the result type: a `ClassificationResult` goes to
  `run_class_backtest`. `backtest_comparison` therefore accepts mixed `ComparisonResult.results`
  unchanged.

**Equivalence (SC-004)**: for any probabilities `P`, `run_class_backtest(P, …)` equals
`run_backtest(Series(class_directions(P)), …, target="log_return", dead_band=0)` on every
ledger column the two share. This is tested directly.

**Rationale**:
- Putting `min_confidence` in `BacktestSettings` makes it a knob: changing it re-runs only the
  backtest, from the stored probabilities, with no refit (FR-020).
- Keeping the dead band out of the class path satisfies FR-016 and clarification Q4.

## R9. App integration

**Decision**:

- **Registry** (`src/models/registry.py`):
  - `ModelSpec` gains `kind: Literal["forecaster", "classifier"] = "forecaster"`.
  - The two new entries are `ModelSpec("rnn_dir", "RNN direction classifier",
    RNNDirectionClassifier, targets=("direction",), kind="classifier")` and the LSTM one.
  - `build(key, target, horizon)` ignores `target` for classifiers.
  - `selectable(kind=None)` can filter by kind.
  - `model_config` gains loaders for both keys.
- **Request normalisation** (FR-019b): `RunRequest.__post_init__` sets `target = "direction"`
  when the model is a classifier, so requests that differ only in target are equal and are
  reused by `state.results`.
  - `validate_request` accepts the `"direction"` target only for classifiers.
  - `ComparisonRequest` keeps the user's forecaster target, and `matching_run` normalises per
    model.
- **Service** (`src/app/service.py`):
  - `run()` branches on `registry.get(req.model).kind`.
  - Classifier runs call `run_classified(req, df, ...) -> ScoredClassification`, which wraps
    `walk_forward_classifier` on the same plan as `run_scored` (`fold_overrides`) and holds
    `result`, `plan`, `description`, the metrics table (classifier and the two baselines) and
    `collapsed`.
  - The forward forecast is skipped (FR-019a): `RunResult.forward` becomes
    `ForwardForecast | None`.
  - `RunResult` gains a `kind` property.
- **Report** (`src/app/report.py`):
  - `build_report` emits `"target": "direction"`, `band_k`, the per-fold bands and the
    classification metrics, and omits the `forward` block.
  - `forecasts_csv` writes the classification records (date, fold, move, band, y_true, p_down,
    p_flat, p_up, y_class, base_majority, base_persistence).
- **Page** (`src/app/streamlit_app.py`):
  - The Forecast tab calls `render_classification(result)` for classifier runs. It shows a
    header with "target: direction", a classification metrics table (model, majority,
    persistence), the confusion matrix, a collapse warning if one applies, the report expander,
    CSV/JSON downloads and an `st.info` note pointing to the Backtest tab. There is no chart.
  - The sidebar target radio shows a caption "ignored for direction classifiers" when a
    classifier is selected.
- **Backtest knobs** (`src/app/backtesting.py`):
  - `BacktestKnobs` gains `min_confidence`.
  - `validate_knobs` checks it against `app.yaml → backtest_ui.max_min_confidence` (default
    0.95) and `min_confidence_step` (0.05).
  - `to_settings` passes it through, and `backtest_run` dispatches to `run_class_backtest` for
    classifier runs.
  - The settings panel gets a "Minimum confidence (classifiers)" number input.
- **Comparison and leaderboard:**
  - `run_comparison` dispatches each model to `walk_forward` or `walk_forward_classifier` on the
    shared plan.
  - `_reusable` accepts a stored classifier run whose `scored.plan == plan`.
  - `comparison_table` gets classifier rows with NaN for rmse, mae and mape. It reads
    `r.aggregate`, so `ClassificationResult.aggregate` is shaped as a Series with `dir_acc`,
    `n_test`, `n_scored`, `bal_acc`, `log_loss` and `flat_share`.
  - `leaderboard` adds `CLASS_COLUMNS = ("bal_acc", "log_loss", "flat_share")`, NaN for
    forecaster rows.
  - The note column reads "direction classifier (band k=…, min confidence …)".
  - `measure_view` and the CSV/JSON exports include the new columns, and NaN shows as "n/a"
    (FR-021).
- **Compare tab default.** The default selection stays the forecasters only
  (`registry.selectable(kind="forecaster")`). Classifiers are opt-in, so the 008 default run time
  doesn't double. This settles the item deferred from `/speckit-clarify`.
- **`app.yaml`.** `slow_models` gains `rnn_dir` and `lstm_dir`, and `backtest_ui` gains
  `max_min_confidence` and `min_confidence_step`.

**Alternatives considered**:
- *A separate RunResult type for classifiers.* It would ripple into `store_run`, the session
  keys and the Backtest-tab code. Rejected for a `kind` property and a union-typed `scored`
  field.

## R10. Test speed (SC-006)

**Decision**:
- Tests use the existing tiny-network pattern: `n_layers=1`, `hidden_size=4`, `window=5`,
  `max_epochs ≤ 5` and `patience=2`, passed as constructor overrides, as
  `tests/app/conftest.py` already does for `rnn` and `lstm`.
- The overrides are registered in `service.MODEL_OVERRIDES` for `rnn_dir` and `lstm_dir` in the
  app tests.
- The SC-001 synthetic-regime accuracy test, which needs real training, is marked
  `@pytest.mark.slow`. A fast version checks only that the classifier beats the majority
  baseline on a strongly persistent regime series with a tiny network.

**Synthetic processes (SC-001)**:
- *Regime drift*: Markov-switching drift ±μ with persistence 0.99 per bar, plus Gaussian noise
  with μ/σ = 1. (Implementation note: the first choice, persistence 0.98 and μ/σ = 0.5, left the
  next-bar direction mostly noise. Even the persistence baseline only reached a balanced accuracy
  of 0.40, so no model could clear the SC-001 margin of +10 points. With the final values both
  classifiers reach about 0.57 against the majority baseline's 1/3.)
- *Random walk*: i.i.d. Gaussian returns.
- Both are generated in a new test helper, `tests/models/_direction_sim.py`.
