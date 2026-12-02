---

description: "Task list for feature 010: direction classifier"
---

# Tasks: Direction Classifier

**Input**: Design documents from `specs/010-direction-classifier/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: Required. Constitution VII (NON-NEGOTIABLE) requires a test module for every `src/`
module, leakage tests for every piece of code that windows or splits data, and recovery of known
structure from simulated processes. SC-001 to SC-006 are test-defined. Write each test task
before its implementation task and confirm that it fails first.

**Organization**: Tasks are grouped by user story (spec.md). US1 and US2 are P1, US3 is P2 and
US4 is P3.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: US1–US4 from spec.md
- Paths are relative to the repository root (a single-project layout, plan.md).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: the config files and test helpers that every later phase reads.

- [X] T001 [P] Create `configs/models/rnn_dir.yaml` and `configs/models/lstm_dir.yaml` with the exact sections, keys, defaults and comments in contracts/config_schema.md (architecture, inputs, training including `class_weighting`, labels.`band_k: 0.25`, diagnostics.`collapse_share: 0.95`). The header comment cites spec 010.
- [X] T002 [P] Add `min_confidence: 0.0` with its comment to `configs/backtest.yaml`, per contracts/config_schema.md.
- [X] T003 [P] Update `configs/app.yaml`: change `slow_models` to `[rnn, lstm, rnn_dir, lstm_dir]` and add `backtest_ui.max_min_confidence: 0.95` and `backtest_ui.min_confidence_step: 0.05`, per contracts/config_schema.md.
- [X] T004 [P] Create `tests/models/_direction_sim.py` with two simulators (research R10). `regime_drift(n, *, mu, sigma, persistence, seed)` returns a Markov-switching ±μ drift plus Gaussian noise. `random_walk(n, *, sigma, seed)` returns i.i.d. Gaussian returns. Both return a frame indexed by a `DatetimeIndex` with `close` and `log_return` columns, shaped like a `load_series` frame.
- [X] T005 [P] Add `"rnn_dir"` and `"lstm_dir"` entries to `TINY` in `tests/app/conftest.py`, using `TINY_NN` (`n_layers=1, hidden_size=4, max_epochs=3, patience=2`). Add a shared `TINY_DIR` dict in `tests/models/conftest.py` equal to the 005 `TINY` (`n_layers=1, hidden_size=4, window=5, max_epochs=3, patience=2, batch_size=32, min_fit_samples=8`; research R10).

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: the classifier config, the labelling primitives and the abstract contract. US1 and
US4 build on them, and US2's tests import `CLASS_COLUMNS` from here.

**⚠️ CRITICAL**: finish this phase before starting any user story phase.

- [X] T006 [P] Write `tests/models/test_direction_config.py`. It checks that the default `rnn_dir`/`lstm_dir` YAML loads into `DirectionConfig` and that the seed comes from `experiment.yaml`. It also checks that each bound in data-model.md DirectionConfig is enforced:
  - DirectionConfig.n_layers, DirectionConfig.hidden_size, DirectionConfig.dropout, DirectionConfig.window, DirectionConfig.learning_rate, DirectionConfig.batch_size, DirectionConfig.max_epochs, DirectionConfig.patience, DirectionConfig.min_delta, DirectionConfig.grad_clip (including null), DirectionConfig.val_fraction and DirectionConfig.min_fit_samples;
  - DirectionConfig.class_weighting (enum `inverse_frequency` or `none`);
  - DirectionConfig.band_k, the range [0, 5];
  - DirectionConfig.collapse_share, the range (1/3, 1].

  A missing, unknown or invalid YAML key raises `ConfigError` with the message `models/<name>.yaml: <section>.<key>`. An unknown override raises `TypeError`, and a bad override raises `ValueError`. Edit the YAML through the temp-config fixture.
- [X] T007 [P] Write the label tests in `tests/models/test_direction.py`, covering `direction_labels` and `flat_band` (contracts/classifier.md):
  - a move exactly on the edge counts as flat (0);
  - a NaN move gives NaN;
  - √h scaling;
  - `flat_band` uses `nanstd(ddof=1)`;
  - a zero-variance window or a non-finite σ gives 0 plus a `UserWarning`;
  - k < 0 or h < 1 raises `ValueError`.
- [X] T008 Implement `DirectionConfig`, `load_direction_config(name, overrides=None, config_dir=None)`, `CLASSES = (-1, 0, 1)`, `CLASS_COLUMNS = ("p_down", "p_flat", "p_up")`, `flat_band` and `direction_labels` in the new module `src/models/direction.py`.
  - DirectionConfig per data-model.md DirectionConfig.n_layers, DirectionConfig.hidden_size, DirectionConfig.dropout, DirectionConfig.window, DirectionConfig.learning_rate, DirectionConfig.batch_size, DirectionConfig.max_epochs, DirectionConfig.patience, DirectionConfig.min_delta, DirectionConfig.grad_clip, DirectionConfig.val_fraction and DirectionConfig.min_fit_samples (validated with the reused 005 rules); DirectionConfig.class_weighting, DirectionConfig.band_k and DirectionConfig.collapse_share (local rules); and DirectionConfig.seed (from `experiment.yaml`, not from the model file).
  - Reuse `_validate`, `_INT_RULES` and `_FLOAT_RULES` from `src/models/recurrent.py`. Add rules locally for DirectionConfig.class_weighting, DirectionConfig.band_k and DirectionConfig.collapse_share.
  - Give the module a docstring citing spec 010 and research R2/R3.
  - This makes T006 and T007 pass.
- [X] T009 Add `ClassifierSummary` and the abstract `DirectionClassifier` to `src/models/direction.py`.
  - ClassifierSummary follows data-model.md ClassifierSummary, all fields.
  - DirectionClassifier follows contracts/classifier.md. Its attributes follow data-model.md DirectionClassifier.name, DirectionClassifier.horizon, DirectionClassifier.target (constant `"direction"`), DirectionClassifier.band_ and DirectionClassifier.summary. Before `fit`, `band_` and `summary` raise `NotFittedError`.
  - `__init__(horizon, **overrides)` validates that horizon ≥ 1. `from_config()` reads the horizon from `experiment.yaml`.
  - Add a `_finalize_output(out, test_df)` helper. It enforces data-model.md "Direction prediction frame": the columns `p_down`, `p_flat` and `p_up` are float64, `y_class` is int8 in {−1, 0, +1}, the index equals `test_df.index`, and attrs = `{model, target, horizon, band_k}`.

**Checkpoint**: the config and labelling primitives are tested. The 005 suites
(`pytest tests/models -k "rnn or lstm or recurrent or sequence"`) are unchanged and still pass.

---

## Phase 3: User Story 1 — Classify the direction of the next move, out of sample (Priority: P1) 🎯 MVP

**Goal**: RNN/LSTM softmax classifiers evaluated walk-forward. Each test day gets class
probabilities and a class. Results include accuracy, balanced accuracy, macro-F1, log loss and the
confusion matrix, set against the majority and persistence baselines, plus a gated final-holdout
evaluation.

**Independent Test**: `pytest tests/models -k direction` and `pytest tests/validation -k classif`
pass. The quickstart §2 walk-through prints labelled results, and the probabilities sum to 1.

### Tests for User Story 1 ⚠️

- [X] T010 [P] [US1] Add model tests to `tests/models/test_direction.py`, using `TINY_DIR` and the T004 simulators:
  - **No label beyond training.** A spy on `make_samples`/`split_samples` shows that no training sample's target row exceeds `len(train) − 1` (FR-003).
  - **Band.** `band_` equals `flat_band` computed on the training returns only, and perturbing the test rows leaves it unchanged.
  - **Class weights.** Weights are inverse frequency, an absent class gets weight 0 plus a `UserWarning` naming it, and `class_weighting: none` gives all 1s. Check through ClassifierSummary.class_weights and ClassifierSummary.missing_classes.
  - **Determinism.** Two fits give identical probabilities (FR-010).
  - **Output.** Probabilities sum to 1 within 1e-9, and `y_class` follows the tie rule (tested with a stub net whose logits tie).
  - **Errors.** `TrainingWindowTooShortError` on a short window, and `NotFittedError` before `fit`.
  - **Inputs.** The classifier works with a `log_return`-only frame and with a `close`-only frame.
- [X] T011 [P] [US1] Write `tests/models/test_direction_conformance.py`:
  - `RNNDirectionClassifier` and `LSTMDirectionClassifier` pass `check_classifier_conformance` for h ∈ {1, 5, 10};
  - a deliberately leaky stub subclass, which reads test rows at positions > i − h, fails with `AssertionError`;
  - a stub with a wrong column, wrong attrs or probabilities that don't sum to 1 fails, with a message that names the problem.
- [X] T012 [P] [US1] Write `tests/validation/test_classification_metrics.py` against hand-worked 3×3 cases (contracts/classification_validation.md):
  - accuracy, `bal_acc` over the classes present, and `macro_f1` with a class that is never true nor predicted (excluded) and with an undefined per-class F1 (NaN);
  - `log_loss` with clipping at 1e-15, and the confusion matrix in the order (−1, 0, +1);
  - class counts for the true and predicted classes;
  - only rows with a finite `y_true` are scored, and with no scored rows every value is NaN;
  - `dir_acc`, `n_dir_excluded` and `flat_share` follow FR-021a: flat calls are left out, a zero move is excluded and counted, and the result equals the 002 `directional_accuracy` on the non-flat subset.
- [X] T013 [P] [US1] Write `tests/validation/test_classification.py` for `walk_forward_classifier`, using tiny classifiers on the synthetic frames:
  - **Folds.** The fold dates and record index equal those of `walk_forward` on the same `FoldPlan`, and the purge rows never appear in `records`.
  - **Schema.** The records columns match data-model.md ClassificationResult.records. ClassificationResult.fold_metrics, ClassificationResult.aggregate, ClassificationResult.baselines and ClassificationResult.confusion have the documented columns or shape. The description reads `target == "direction"` and `evaluation == "walk_forward"`.
  - **Bands per fold.** Test labels use each fold's own `band_`. On a series whose volatility changes between folds, ClassificationResult.bands differ between folds.
  - **Baselines.** Perturbing rows after a fold's training window leaves that fold's `base_majority` unchanged. `base_persistence` matches a hand calculation of `log(C_{d−h} / C_{d−2h})` classified with the fold's band.
  - **Plan errors.** Passing both a plan and overrides, a plan with the wrong row count, or a purge gap < h raises `ValueError`.
  - **Wrapping and progress.** A fit or predict failure becomes a `WalkForwardError` naming the label and fold. `on_fold` is called once per fold.
  - **Collapse.** A stub that always predicts one class sets `collapsed`.
  - **Class counts.** `fold_metrics` has `n_train_*` equal to each fold's fitted `summary.class_counts_fit`, and `n_test_*` equal to the counts of `y_true` (FR-012, User Story 1 scenario 4).
- [X] T014 [P] [US1] Add `check_classifier_walk_forward_leakage` tests to `tests/validation/test_leakage.py`: it passes for both classifiers at h ∈ {1, 5, 10}, catches a leaky stub, and returns the number of rows compared (SC-003).
- [X] T015 [P] [US1] Add `final_classification` tests to `tests/validation/test_final_eval.py`, using the temp config and `FakeFetcher`:
  - in `holdout.mode: dev` it raises `HoldoutModeError` before any fetch (`FakeFetcher` records no call);
  - in `final_eval` mode it scores every holdout row with `evaluation == "final_holdout"` and appends a log line with `target: "direction"`;
  - a repeat run warns `HoldoutReuseWarning`.

  The existing `final_evaluation` tests must still pass without edits.

### Implementation for User Story 1

- [X] T016 [US1] Implement `SequenceClassifier`, `RecurrentDirectionClassifier`, `RNNDirectionClassifier` (`name="rnn_dir"`, `nn.RNN` tanh) and `LSTMDirectionClassifier` (`name="lstm_dir"`, `nn.LSTM`) in `src/models/direction.py`, per research R2–R4 and contracts/classifier.md.
  - **Samples and scaling.** Build samples with `make_samples(r, target="price")` and `split_samples`, then label them with `direction_labels(y, band_)`. Fit the x-`StandardScaler` on `r[: last_fit_row + 1]`.
  - **Training loop.** Reuse `_deterministic`, `_log_returns`, float64 on CPU and `fork_rng` seeding from `src/models/recurrent.py`. Use weighted `CrossEntropyLoss`, Adam, chronological unshuffled batches, `grad_clip`, early stopping on the validation weighted cross-entropy with the best state restored, and `TrainingDivergedError` on a non-finite loss.
  - **`predict`.** Use the 005 tail mechanism: decision row `d = T + i − h`, and `prediction_windows`. Apply a softmax and the argmax with the tie rule, then call `_finalize_output`.
  - **Summary.** Populate data-model.md ClassifierSummary.epochs_run, ClassifierSummary.best_epoch, ClassifierSummary.fit_loss, ClassifierSummary.val_loss, ClassifierSummary.stopped_early, ClassifierSummary.n_fit, ClassifierSummary.n_val, ClassifierSummary.n_purged, ClassifierSummary.dropped_samples, ClassifierSummary.band, ClassifierSummary.sigma_train, ClassifierSummary.class_counts_fit, ClassifierSummary.class_weights (0 for an absent class) and ClassifierSummary.missing_classes.
  - Do not modify `src/models/recurrent.py` behaviour (FR-007).
  - This makes T010 pass.
- [X] T017 [US1] Implement `check_classifier_conformance(model, train_df, test_df, *, n_probe=5, seed=None)` in `src/models/direction.py`, following the five steps in contracts/classifier.md and mirroring `src/models/base.py: check_conformance`. This makes T011 pass.
- [X] T018 [P] [US1] Implement `classification_metrics(y_true, y_class, proba, *, move=None)` and `confusion_matrix(y_true, y_class)` in the new module `src/validation/classification_metrics.py`, in NumPy only, per research R6/R7. `dir_acc` calls `src.validation.metrics.directional_accuracy` on the non-flat subset. This makes T012 pass.
- [X] T019 [US1] Implement `ClassificationResult` and `walk_forward_classifier(template, df, *, asset, label=None, plan=None, on_fold=None, **fold_overrides)` in the new module `src/validation/classification.py`.
  - ClassificationResult per data-model.md ClassificationResult.description (`target="direction"`), ClassificationResult.plan, ClassificationResult.records (the columns in the records table), ClassificationResult.fold_metrics, ClassificationResult.aggregate (a Series that `comparison_table` can read), ClassificationResult.mean_of_folds, ClassificationResult.confusion (3×3, order −1/0/+1), ClassificationResult.baselines (rows `majority` and `persistence`), ClassificationResult.bands and ClassificationResult.band_k.
  - Record each fold's training class counts (`summary.class_counts_fit`) and test class counts into ClassificationResult.fold_metrics before discarding the fold's model (FR-012).
  - The function follows research R5 and contracts/classification_validation.md.
  - Reuse `make_fold_spec`, `make_folds`, `FoldPlan`, `FoldProgress`, `RunDescription`, `WalkForwardError` and `set_seed`.
  - Compute the majority baseline from the training labels with the fold's band, and the persistence baseline from `log(C_{d−h} / C_{d−2h})`.
  - Compute the collapse flag with `config.collapse_share`.
  - This makes T013 pass.
- [X] T020 [US1] Implement `check_classifier_walk_forward_leakage(template, df, *, fold=None, seed=None, **fold_overrides)` in `src/validation/leakage.py`, mirroring `check_walk_forward_leakage`. It compares `p_*`, `y_class`, `band`, `base_majority` and `base_persistence` for folds ≤ `fold`. This makes T014 pass.
- [X] T021 [US1] Refactor `src/validation/final_eval.py`.
  - Extract the gating, loading and single-fold plan into `_holdout_frame(...)`, and the reuse warning plus log append into `_log_run(...)`, keeping `final_evaluation`'s behaviour identical.
  - Add `final_classification(template, ticker, start, end, *, factors=None, price_source="corrected", fetcher=None, purge_gap=None)`. It uses those helpers and the per-fold body of `walk_forward_classifier`, and logs with `target: "direction"`.
  - This makes T015 pass.
- [X] T022 [US1] Export `ClassificationResult`, `walk_forward_classifier`, `final_classification`, `check_classifier_walk_forward_leakage`, `classification_metrics` and `confusion_matrix` from `src/validation/__init__.py`. Extend `tests/validation/test_init.py` to assert the exports.

**Checkpoint**: US1 is complete. `pytest tests/models tests/validation` is green, and the
quickstart §2 classification part runs.

---

## Phase 4: User Story 2 — Trade on the predicted direction, after costs (Priority: P1)

**Goal**: class probabilities → long/flat/short directions → the existing 007 engine path. The
engine applies a minimum confidence, ignores the dead band, and reports gross and net results
with buy-and-hold.

**Independent Test**: `pytest tests/strategy` passes, including the SC-004 equivalence test. The
tests use hand-written probability frames, so they do not depend on US1's networks, only on
`CLASS_COLUMNS` from Phase 2. US1's `ClassificationResult` is needed only for the `backtest()`
dispatch in T031.

### Tests for User Story 2 ⚠️

- [X] T023 [P] [US2] Extend `tests/strategy/test_settings.py`:
  - `backtest.yaml` loads with `min_confidence == 0.0`, per data-model.md BacktestSettings.min_confidence;
  - a value outside [0, 1), a bool or a missing key raises `ConfigError` naming `min_confidence`;
  - `with_overrides(min_confidence=…)` works.
- [X] T024 [P] [US2] Extend `tests/strategy/test_signals.py` for `class_directions` (contracts/strategy_signals.md):
  - argmax maps up → +1, down → −1, flat → 0, and a tie (difference < 1e-12) gives 0;
  - `max p < min_confidence` gives 0;
  - `long_only` turns −1 into 0;
  - raising `min_confidence` never increases the number of non-zero directions;
  - the output is indexed by target date.
- [X] T025 [P] [US2] Extend `tests/strategy/test_engine.py`:
  - **SC-004 equivalence.** For random probability frames, h ∈ {1, 5, 10} and both fills, `run_class_backtest(P)` equals `run_backtest(class_directions(P), target="log_return", dead_band=0)` on every shared ledger column and on the summary.
  - **Dead band ignored.** `dead_band=0.0` and `0.04` give identical class ledgers (User Story 2, scenario 4).
  - **Description.** It has `signal_source="class"`, `dead_band_used=False`, `target="direction"`, the `min_confidence` used and `band_k` equal to the `meta` value (shown in `str()` as `flat band k=…`), per data-model.md BacktestDescription.signal_source, BacktestDescription.dead_band_used, BacktestDescription.min_confidence and BacktestDescription.band_k. `str()` contains `band=not used (class signal)`.
  - **Ledger.** It has `p_down`, `p_flat` and `p_up`, `forecast` = the class code and `implied_move` = NaN.
  - **Bad input.** Probabilities with missing columns, values outside [0, 1] or rows not summing to 1 raise `BacktestError`.
  - **Forecasters unchanged.** Forecaster runs report `signal_source="forecast"` and `dead_band_used=True`, and every existing assertion still passes.
- [X] T026 [P] [US2] Extend `tests/strategy/test_leakage.py` (FR-017): perturbing prices after day *t* leaves the class directions decided at ≤ *t* and the class-backtest ledger rows ≤ *t* unchanged.
- [X] T027 [P] [US2] Extend `tests/strategy/test_export.py`: `ledger_csv` and `summary_json` for a class run include the probability columns and the new description fields, with NaN written as null.

### Implementation for User Story 2

- [X] T028 [US2] Add `min_confidence` to `BacktestSettings`, `_KEYS` and `_validate` in `src/strategy/settings.py`, per data-model.md BacktestSettings.min_confidence. This makes T023 pass.
- [X] T029 [US2] Add `class_directions(proba, settings)` to `src/strategy/signals.py`, per contracts/strategy_signals.md, and export it. This makes T024 pass.
- [X] T030 [US2] Add data-model.md BacktestDescription.signal_source (`"forecast"` or `"class"`, default `"forecast"`), BacktestDescription.min_confidence (default 0.0), BacktestDescription.dead_band_used (default True) and BacktestDescription.band_k (default None) to `BacktestDescription` in `src/strategy/results.py`; class runs set BacktestDescription.target to `"direction"`. The defaults keep existing constructions valid. Update `__str__` to print `band=not used (class signal) min_conf=… flat band k=…` for class runs.
- [X] T031 [US2] Refactor `src/strategy/engine.py`.
  - Split the body of `run_backtest` after the directions `s` are computed into `_run_directions(s, prices, ..., extra_ledger=None, description_overrides)`, keeping the forecaster outputs bit-identical.
  - Add `run_class_backtest(proba, prices, *, asset, horizon, settings=None, meta=None)`, which validates the probabilities, builds `s` with `class_directions` plus the shared missing-forecast and `first` handling, and calls `_run_directions`.
  - Make `backtest(result, ...)` dispatch a `ClassificationResult` to `run_class_backtest` on `result.records[CLASS_COLUMNS]`, passing `meta["band_k"] = result.band_k`.
  - Export `run_class_backtest` from `src/strategy/__init__.py`.
  - This makes T025–T027 pass.

**Checkpoint**: US1 and US2 both work. `pytest tests/strategy` is green, and every 007 test
passes without edits except for additive asserts.

---

## Phase 5: User Story 3 — Compare the classifier's signal with the regressors' signal (Priority: P2)

**Goal**: one shared plan, with classifier and forecaster backtests side by side under identical
settings. A failure in one model is isolated.

**Independent Test**: `pytest tests/strategy/test_compare.py tests/validation/test_compare.py`
passes on fixture data with tiny networks.

### Tests for User Story 3 ⚠️

- [X] T032 [P] [US3] Extend `tests/strategy/test_compare.py`. A `ComparisonResult` whose `results` mix `WalkForwardResult` (GARCH, naive) and `ClassificationResult` (tiny `lstm_dir`) on one plan gives one row each through `backtest_comparison`. The rows share the same span, cost and fill, and buy-and-hold comes last.
- [X] T033 [P] [US3] Extend `tests/validation/test_compare.py`:
  - `comparison_table` over mixed results gives classifier rows with NaN `rmse`, `mae`, `mape`, `rmse_ratio` and `mae_ratio`;
  - the classifier rows' `dir_acc` equals the `ClassificationResult.aggregate["dir_acc"]` (FR-021a);
  - their `bal_acc`, `log_loss` and `flat_share` are carried through.

### Implementation for User Story 3

- [X] T034 [US3] Make `comparison_table` in `src/validation/compare.py` accept `ClassificationResult` values. It reindexes the aggregate columns so that missing error metrics become NaN, and it keeps `bal_acc`, `log_loss` and `flat_share` when they are present. Update the type hints of `ComparisonResult.results` in `src/validation/results.py`. This makes T033 pass.
- [X] T035 [US3] Confirm that `backtest_comparison` in `src/strategy/compare.py` works with mixed results through the `backtest()` dispatch from T031, and adjust its horizon and span checks if needed. No column change in `src/strategy/compare.py`: `bal_acc`, `log_loss` and `flat_share` are added by the app leaderboard (T046). This makes T032 pass. (As built: no code change was needed.)

**Checkpoint**: a mixed comparison backtests end to end at the library level.

---

## Phase 6: User Story 4 — Backtest and compare the classifier from the app (Priority: P3)

**Goal**: the classifiers appear in the sidebar Model list. For a classifier run, the Forecast
tab shows scores only, and the Backtest tab works with the dead band unused and a minimum-confidence
knob. The leaderboard gets classifier rows. The target is ignored, and changing it reuses the
run.

**Independent Test**: `pytest tests/app tests/models/test_registry.py` passes, and quickstart §3
passes by hand.

### Tests for User Story 4 ⚠️

- [X] T036 [P] [US4] Extend `tests/models/test_registry.py`:
  - `rnn_dir` and `lstm_dir` exist with their labels, `targets=("direction",)` and `kind="classifier"`, per data-model.md ModelSpec.kind;
  - existing entries default to `kind="forecaster"`;
  - `build` ignores the target for classifiers;
  - `selectable(kind=…)` filters, with forecasters ordered first;
  - `model_config("lstm_dir")` returns the resolved `DirectionConfig` dict.
- [X] T037 [P] [US4] Extend `tests/app/test_settings.py`:
  - `AppSettings.backtest_ui` loads `max_min_confidence` and `min_confidence_step`;
  - each one raises `ConfigError` when missing, ≤ 0 or ≥ 1 (for the maximum), when the step exceeds the maximum, or when the `backtest.yaml` `min_confidence` default exceeds the maximum;
  - `slow_models` accepts the new keys.
- [X] T038 [P] [US4] Extend `tests/app/test_service.py`:
  - **Request normalisation** (FR-019b). `RunRequest(model="lstm_dir", target="price")` equals the same request with `target="log_return"`, and its target is `"direction"`, per data-model.md RunRequest change.
  - **Validation.** `validate_request` rejects `target="direction"` for a forecaster and accepts it for a classifier.
  - **Run.** A classifier `run()` returns `kind == "classifier"`, `scored` of type `ScoredClassification` with metrics rows `model`, `majority` and `persistence`, and `forward is None`. Check against data-model.md ScoredClassification and RunResult.
  - **Reuse.** `store_run` reuse works when only the target changes.
  - **Forecasters unchanged.** Forecaster runs are unchanged, and the existing tests pass.
- [X] T039 [P] [US4] Extend `tests/app/test_report.py`. A classifier report has `target: "direction"`, `band_k`, the per-fold `bands`, the classification metrics for the model and both baselines, the confusion matrix, the per-fold class counts and `collapsed`, and no `forward` block. `forecasts_csv` writes the classification columns in the order given in contracts/app_ui.md.
- [X] T040 [P] [US4] Extend `tests/app/test_backtesting.py`:
  - **Knob.** `BacktestKnobs.min_confidence` defaults from `backtest.yaml`, per data-model.md BacktestKnobs change. `validate_knobs` enforces [0, max_min_confidence].
  - **Backtest.** `backtest_run` on a classifier run uses the class path and calls no `fit` (a spy).
  - **Comparison.** `run_comparison` with `["garch", "lstm_dir"]` uses one plan for every model, and reuses a stored classifier run with an identical plan. A failing classifier (an override that forces an error) lands in `failed` while the others finish.
  - **Leaderboard.** Classifier rows show NaN `rmse`, `mae`, `mape` and `rmse_ratio`, `dir_acc` per FR-021a, and `bal_acc`, `log_loss` and `flat_share`. The note reads `direction classifier (band k=…, min confidence …)`. `measure_view`, `leaderboard_csv` and `comparison_json` include the new columns, with NaN written as null or "n/a".
- [X] T041 [P] [US4] Extend `tests/app/test_streamlit_app.py` (AppTest, tiny overrides through `service.MODEL_OVERRIDES`):
  - **Forecast tab.** Selecting "LSTM direction classifier" and pressing Run shows the classification table, the confusion matrix and the info note pointing to the Backtest tab, with no `scored_chart`, `forward_box` or `metrics` element. The Target caption reads "Ignored for direction classifiers".
  - **Backtest tab.** It shows `band=not used (class signal)` and `flat band k=`.
  - **Knob.** Changing Minimum confidence recomputes the backtest without calling `fit`.
  - **Compare tab.** The default selection excludes the classifiers.
  - **Forecasters unchanged.** Every existing page test passes without edits.

### Implementation for User Story 4

- [X] T042 [US4] Update `src/models/registry.py`:
  - add `kind` to `ModelSpec` (data-model.md ModelSpec.kind);
  - add the `rnn_dir` and `lstm_dir` entries (contracts/app_ui.md);
  - make `build` ignore the target for classifiers;
  - add `selectable(kind=None)`;
  - add `_CONFIG_LOADERS` for `load_direction_config`.

  This makes T036 pass.
- [X] T043 [US4] Parse `backtest_ui.max_min_confidence` and `min_confidence_step` in `src/app/settings.py`, with the cross-check against `load_backtest_settings().min_confidence`. This makes T037 pass.
- [X] T044 [US4] Update `src/app/service.py`:
  - normalise data-model.md RunRequest.target to `"direction"` in `RunRequest.__post_init__` for classifiers;
  - accept `"direction"` only for classifiers in `validate_request`;
  - add the `ScoredClassification` dataclass (data-model.md ScoredClassification) and `run_classified(req, df, *, on_fold, settings, model_overrides)` on the `fold_overrides` plan;
  - branch `run()` on `registry.get(req.model).kind`, skipping `run_forward` for classifiers;
  - change data-model.md RunResult.scored to `ScoredForecast | ScoredClassification` and RunResult.forward to `ForwardForecast | None` (None for classifiers), and add the RunResult.kind property.

  This makes T038 pass.
- [X] T045 [US4] Update `src/app/report.py`: make `build_report` and `forecasts_csv` produce the classifier variants per contracts/app_ui.md, and keep the forecaster output byte-identical. This makes T039 pass.
- [X] T046 [US4] Update `src/app/backtesting.py`:
  - add data-model.md BacktestKnobs.min_confidence to `BacktestKnobs`, `default_knobs`, `validate_knobs` (bounds from `app.yaml backtest_ui`) and `to_settings` (maps to BacktestSettings.min_confidence);
  - dispatch `backtest_run` to `run_class_backtest` for classifier runs, passing `band_k` from the stored classifier result into `meta`;
  - in `run_comparison`, dispatch per model to `walk_forward_classifier`, and extend `_reusable` to stored classifier runs (`scored.plan == plan`);
  - add `CLASS_COLUMNS`/labels ("Balanced accuracy", "Log loss", "Flat calls") to `leaderboard`, `measure_view`, `leaderboard_csv` and `comparison_json`, plus the classifier note;
  - extend `_SHARED_FIELDS` with `min_confidence`.

  This makes T040 pass.
- [X] T047 [US4] Update `src/app/streamlit_app.py`:
  - add `render_classification(result)` (contracts/app_ui.md, Forecast tab) and branch on `result.kind` in the Forecast tab;
  - add the Target caption for classifiers;
  - add the "Minimum confidence (classifiers)" number input to `render_backtest_settings` (`_KNOB_KEYS`, `_knob_widget_values`, Reset);
  - make the Backtest-tab header show "Direction" for classifier runs;
  - make the Compare tab default `cmp_models` to `registry.selectable(kind="forecaster")`;
  - adjust the stem file names to use the request's normalised target.

  This makes T041 pass.

**Checkpoint**: every user story works. `pytest` (the fast suite) is green, and quickstart §3
passes by hand.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [X] T048 [P] Write `tests/models/test_direction_slow.py` (`@pytest.mark.slow`, SC-001) using the production config:
  - on the regime-drift series, walk-forward `bal_acc` beats the majority baseline by ≥ 10 percentage points;
  - on the random walk, it stays within 5 percentage points of the baseline;
  - test both `rnn_dir` and `lstm_dir`.
- [X] T049 [P] Add a fast regime check to `tests/models/test_direction.py`: with a tiny network on a strongly persistent regime series, the classifier beats the majority baseline (a smoke test for SC-001).
- [X] T050 [P] Update `CLAUDE.md`:
  - set roadmap row 010 to Done;
  - add `src/models/direction.py`, `src/validation/classification.py` and the `run_class_backtest`/`min_confidence` notes to the Architecture Conventions;
  - add `rnn_dir.yaml`/`lstm_dir.yaml` to the configs line.
- [X] T051 Run `pytest --durations=15` and confirm that the new direction tests add ≤ about 30 s to the fast suite (SC-006). If they don't, shrink the tiny settings in `tests/models/conftest.py` and `tests/app/conftest.py`.
- [X] T052 Run the full gate, `pytest -m "not network"`. All 005–008 suites must pass without edits (FR-007, FR-022). Then walk through quickstart.md §2–§3 by hand and record any deviation in `specs/010-direction-classifier/quickstart.md`.

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: needs T001. It blocks every user story.
- **US1 (Phase 3)**: needs Phase 2.
- **US2 (Phase 4)**: needs Phase 2 (`CLASS_COLUMNS`) and T002. Its tasks are independent of US1 except for the `backtest()` dispatch in T031, which imports `ClassificationResult` (T019). If US2 starts first, guard that import or do T031's dispatch part last.
- **US3 (Phase 5)**: needs US1 (T019) and US2 (T031).
- **US4 (Phase 6)**: needs US1, US2 and US3 (the leaderboard uses the mixed comparison), plus T003 and T005.
- **Polish (Phase 7)**: needs every story.

### Within each story

The tests come first and must fail. Then model → validation → strategy → app. A task that edits
the same file as another task runs in sequence after it (for example T008 → T009 → T016 → T017
in `direction.py`).

### Parallel opportunities

- Phase 1: T001–T005 are all [P].
- Phase 2: T006 and T007 in parallel, then T008 → T009.
- US1: T010–T015 in parallel. T018 is in parallel with T016 and T017. T019 → T020 → T021 → T022.
- US2: T023–T027 in parallel, then T028 → T029 → T030 → T031.
- US3: T032 and T033 in parallel.
- US4: T036–T041 in parallel, then T042 → T043 → T044 → T045 → T046 → T047. T045 can run in parallel with T046 after T044.
- Polish: T048–T050 in parallel.

## Parallel Example: User Story 1

```bash
# Write the US1 tests together (different files):
Task: "T010 model tests in tests/models/test_direction.py"
Task: "T011 conformance tests in tests/models/test_direction_conformance.py"
Task: "T012 metric tests in tests/validation/test_classification_metrics.py"
Task: "T013 runner tests in tests/validation/test_classification.py"
Task: "T014 leakage tests in tests/validation/test_leakage.py"
Task: "T015 final-eval tests in tests/validation/test_final_eval.py"
# Then T016 (direction.py) and T018 (classification_metrics.py) in parallel
```

## Parallel Example: User Story 4

```bash
Task: "T036 tests/models/test_registry.py"
Task: "T037 tests/app/test_settings.py"
Task: "T038 tests/app/test_service.py"
Task: "T039 tests/app/test_report.py"
Task: "T040 tests/app/test_backtesting.py"
Task: "T041 tests/app/test_streamlit_app.py"
```

## Implementation Strategy

### MVP first (US1 only)

1. Phase 1, then Phase 2.
2. Phase 3 (US1): classifiers, metrics, walk-forward, baselines, leakage check and holdout gate.
3. **Stop and validate**: `pytest tests/models tests/validation`, then the classification part
   of quickstart §2.

### Incremental delivery

1. US1: direction scores (MVP).
2. US2: the class signal backtested after costs. US1 and US2 together complete both P1 stories.
3. US3: library-level comparison with the forecasters.
4. US4: app integration.
5. Polish: the SC-001 slow test, the SC-006 timing check and the CLAUDE.md update.

Each phase ends at a checkpoint where `pytest` is green and `main` stays runnable if it is
merged at that point.
