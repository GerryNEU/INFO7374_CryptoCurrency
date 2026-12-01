---

description: "Task list for feature 005: RNN and LSTM forecasters"
---

# Tasks: RNN and LSTM Forecasters

**Input**: design documents in `specs/005-rnn-lstm-forecasters/`: plan.md, spec.md, research.md,
data-model.md, contracts/recurrent_api.md, contracts/config_schema.md and quickstart.md.

**Prerequisites**: plan.md and spec.md (required); research.md, data-model.md and contracts/.

**Tests**: required. Constitution VII is NON-NEGOTIABLE, and spec SC-001 to SC-008 are test
outcomes. For each story, write the tests first and confirm they fail before implementing.

**Test speed** (spec SC-005/SC-006, research R12):
- An **unmarked** test is a fast test. It uses the `tiny_overrides` fixture (T008) and must
  finish in under 5 s.
- A **`@pytest.mark.slow`** test uses the production YAML and has no time limit.
- Never lower the production values in `configs/models/*.yaml` to make a test faster.

**Organization**: tasks are grouped by user story, so each story can be built and tested on its
own.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel with other tasks (different files, no dependency on unfinished
  tasks).
- **[Story]**: the user story the task belongs to (US1–US4).

## Path Conventions

This is a single project: `src/`, `tests/` and `configs/` sit at the repository root (plan.md
→ Project Structure).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: unblock imports, add the dependency, register the test marker and add the model
configs.

- [x] T001 *(Done 2026-12-01: committed directly on `main` as `ef85eaa` and pushed at the user's request instead of a PR.)* On a new branch off `main` (not this branch), change the `.gitignore` line `data/` to `/data/`. Then `git add src/data/` from the main checkout (`../INFO7374_CryptoCurrency/src/data/`: `__init__.py`, `_cache.py`, `assets.py`, `cleaning.py`, `errors.py`, `factors.py`, `fetch.py`, `holdout.py`, `loader.py`, `transforms.py`, plus any `tests/data/` that is untracked for the same reason). Open a PR to `main` and merge it. Research R0. BLOCKS everything else.
- [x] T002 *(Done 2026-12-01: `main` merged; 10 modules tracked; 395 passed.)* Merge `main` into `005-rnn-lstm-forecasters` and check that `git ls-files src/data` lists the modules and that `pytest` (the existing suite) passes in this worktree.
- [X] T003 Add `torch>=2.2` to `requirements.txt`. Create or activate a `.venv` for this worktree, install the CPU wheel and check `python -c "import torch"` (research R1).
- [X] T004 [P] In `pyproject.toml`, register the `slow` marker and set `addopts = "-m 'not network and not slow'"`, exactly as in contracts/config_schema.md (research R12).
- [X] T005 [P] Create `configs/models/rnn.yaml` and `configs/models/lstm.yaml` with the production values and sections in contracts/config_schema.md. Use `max_epochs: 200` and `patience: 10`, and leave out `seed`.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: the shared windowing, the config loader and the test fixtures that every story
needs.

**⚠️ CRITICAL**: no user story work can start until this phase is complete.

### Tests (write first, confirm they fail)

- [X] T006 [P] Write windowing leakage tests in `tests/models/test_sequence.py`. Use an `arange` return series with `L ∈ {1, 5}`, `h ∈ {1, 5, 10}` and both targets.
  - Every input index of `SequenceSamples.X` is `≤` its `SequenceSamples.decision_rows` entry, and every target index is `>` it and `≤ n − 1` (data-model.md SequenceSamples invariants, FR-013).
  - `decision_rows` is strictly increasing.
  - `SequenceSamples.y` equals `r[t+h]` for the log-return target and `Σ r[t+1..t+h]` for the price target.
  - A NaN target is dropped and counted in `SequenceSamples.dropped`.
  - `SampleSplit.val` is the chronological tail of size `max(2, ceil(val_fraction·N))`.
  - Every `SampleSplit.fit` decision row is `≤ t_v − 2h`, with `len(SampleSplit.purged) ≤ 2h − 1`.
  - The target gap `min(val target row) − max(fit target row) − 1 ≥ h` (data-model.md SampleSplit invariant, US3-3).
  - `SampleSplit.last_fit_row` equals the largest fit decision row.
  - `TrainingWindowTooShortError` carries `needed` and `given` when `len(fit) < min_fit_samples` or `len(val) < 2`.
  - `prediction_windows` returns `r[d−L+1..d]` for each decision row.
- [X] T007 [P] Write config-loader tests in `tests/models/test_recurrent_config.py`.
  - `load_recurrent_config("lstm")` reads the YAML from the `TmpConfig` copy.
  - `seed` defaults to `experiment.yaml → seed`.
  - Overrides take precedence over the YAML.
  - An unknown override name raises `TypeError`.
  - An unknown or missing YAML key raises `ConfigError` naming the file and key.
  - Each out-of-range value raises an error naming the field: `RecurrentConfig.n_layers` = 0 or 4, `RecurrentConfig.hidden_size` = 0, `RecurrentConfig.window` = 0, `RecurrentConfig.dropout` = 1.0, `RecurrentConfig.learning_rate` = 0, `RecurrentConfig.batch_size` = 0, `RecurrentConfig.max_epochs` = 0, `RecurrentConfig.patience` = 0, `RecurrentConfig.min_delta` = −1, `RecurrentConfig.grad_clip` = 0, `RecurrentConfig.val_fraction` = 0.5, `RecurrentConfig.min_fit_samples` = 0, `RecurrentConfig.interval_level` = 1.0, `RecurrentConfig.collapse_threshold` = 1.0, `RecurrentConfig.seed` = −1 (data-model.md RecurrentConfig; FR-022).
  - `RecurrentConfig.grad_clip: null` is accepted.

### Implementation

- [X] T008 [P] Create `tests/models/conftest.py` with:
  - a `tiny_overrides` fixture: `n_layers=1, hidden_size=4, window=5, max_epochs=3, patience=2, batch_size=32, min_fit_samples=8`;
  - an `ar1_returns(n, phi, sigma, seed)` generator and a `price_frame(returns, p0, calendar)` helper that returns a frame with `close` and `log_return` on a 7-day or weekday index;
  - an autouse hook that fails any **unmarked** test in `tests/models/test_sequence.py`, `test_recurrent*.py`, `test_rnn.py` and `test_lstm.py` that takes longer than 5 s, and skips the check for `slow` tests (SC-005).
- [X] T009 [P] Implement `src/models/sequence.py` (NumPy only, research R3/R6/R13):
  - `SequenceSamples` (fields per data-model.md SequenceSamples.decision_rows, .X, .y, .dropped);
  - `SampleSplit` (data-model.md SampleSplit.fit, .purged, .val, .last_fit_row);
  - `make_samples`, `split_samples`, `prediction_windows`;
  - `TrainingWindowTooShortError(ValueError)` with `needed` and `given`. The "rows needed" figure comes from the same formula the split uses.
  Make T006 pass.
- [X] T010 Implement `RecurrentConfig` (frozen dataclass whose fields and rules are data-model.md RecurrentConfig.n_layers, .hidden_size, .window, .dropout, .learning_rate, .batch_size, .max_epochs, .patience, .min_delta, .grad_clip, .val_fraction, .min_fit_samples, .interval_level, .collapse_threshold, .seed) and `load_recurrent_config(name, overrides, config_dir)` in `src/models/recurrent.py`.
  - The loader reads `configs/models/<name>.yaml` through `src.config.resolve_config_dir` and raises `ConfigError` for file or key problems. Do **not** edit `src/config.py`.
  - The seed default comes from `load_config().experiment.seed` (research R11).
  - Make T007 pass.

**Checkpoint**: windowing and config are tested; story work can begin.

---

## Phase 3: User Story 1 - Forecast log returns with an RNN or an LSTM (Priority: P1) 🎯 MVP

**Goal**: both models fit on a training window and forecast the log-return target at `h = 1`.
They pass conformance, are reproducible and return `y_pred`, `sigma`, `lower` and `upper`.

**Independent Test**: `pytest tests/models -k "log_return and h1"` passes conformance for both
models. The `slow` AR(1) test shows RMSE at least 10% below the always-zero forecast and within
15% of the oracle.

### Tests for User Story 1 (write first, confirm they fail)

- [X] T011 [P] [US1] Write guideline-equation tests in `tests/models/test_rnn.py` (FR-007). For a built `nn.RNN`/head with fixed weights, one step equals the hand-computed `tanh(b + W h_{t−1} + U x_t)` with `b = b_ih + b_hh`, and the output equals `c + V h_t`. Also: `check_conformance(RNNForecaster("log_return", 1, **tiny_overrides), train, test)` passes on a `price_frame` of about 200 rows.
- [X] T012 [P] [US1] Write guideline-equation tests in `tests/models/test_lstm.py` (FR-008). The gates computed by hand from `weight_ih/hh` and `bias_ih/hh` give `c_t = f∘c_{t−1} + i∘C̃_t` and `h_t = o∘tanh(c_t)`, matching `nn.LSTM`. Also: `check_conformance(LSTMForecaster("log_return", 1, **tiny_overrides), …)` passes.
- [X] T013 [P] [US1] Write behaviour tests in `tests/models/test_recurrent.py`, run for both models with tiny overrides:
  - `predict` before `fit` raises `NotFittedError` (US1-4).
  - Two fits with the same seed give bit-identical output, and a different `seed=` gives different `y_pred` (SC-004, FR-023).
  - Adding factor columns (`dxy`, `vix`, `close_raw`) to train and test frames leaves the output unchanged (FR-010, contract B8).
  - The output has exactly `y_pred`, `sigma`, `lower` and `upper`, all finite, with `lower ≤ y_pred ≤ upper` and `sigma` constant, equal to `summary.sigma_r` (FR-027).
  - Perturbing validation-slice rows of `train_df`, or any test rows, leaves `_x_scaler.params_` and `_y_scaler.params_` unchanged (FR-015). The validation-slice row positions come from `split_samples`.
  - A NaN inside an input window still produces a finite forecast (R5).
  - A constant training series fits and forecasts finite values.
  - A training window that is too short raises `TrainingWindowTooShortError`, and `is_fitted` stays False.
- [X] T014 [P] [US1] Write `slow` accuracy and coverage tests in `tests/models/test_recurrent_slow.py`, each marked `@pytest.mark.slow`, using production config. For each of `rnn` and `lstm` on AR(1) with φ = 0.5, n = 1,500 and a chronological 80/20 split at `h = 1`:
  - test RMSE ≤ 0.9 × the RMSE of the always-zero forecast;
  - test RMSE ≤ 1.15 × the oracle `φ·r_{t−1}` RMSE (SC-002);
  - coverage of the 95% `[lower, upper]` interval is within [0.88, 0.99] (SC-008);
  - `summary.collapsed` is False (FR-029).

### Implementation for User Story 1

- [X] T015 [US1] Implement `TrainingSummary` (frozen dataclass; data-model.md TrainingSummary.epochs_run, .best_epoch, .fit_loss, .val_loss, .stopped_early, .n_fit, .n_val, .n_purged, .dropped_samples, .anchor_fallbacks, .sigma_r, .spread_ratio, .collapsed) and `TrainingDivergedError(RuntimeError)` with `epoch` in `src/models/recurrent.py`.
- [X] T016 [US1] Implement the abstract `RecurrentForecaster(BaseForecaster)` in `src/models/recurrent.py`. `__init__` validates config through `load_recurrent_config(type(self).name, overrides)` (contract B1). The abstract `_build_net(cfg)` must return a float64 CPU `nn.Module` that maps `[B, L, 1]` to `[B]`.
  `fit` does the following, setting the state in data-model.md RecurrentForecaster:
  1. Check the required columns (B2).
  2. Seed `torch`/NumPy from `RecurrentConfig.seed`.
  3. Build `r` from `log_return`, or from `log(close).diff()` (R3).
  4. Run `make_samples` and `split_samples`.
  5. Fit `_x_scaler` on `r[: SampleSplit.last_fit_row + 1]` and `_y_scaler` on the fit-portion targets, using `src.data.transforms.StandardScaler` (R7).
  6. Fill NaN inputs with 0 after scaling (R5).
  7. Train with Adam(`learning_rate`), MSE, chronological batches of `batch_size` with no shuffle, `grad_clip`, and early stopping on validation MSE with `patience`/`min_delta`. Restore the best `state_dict`. Raise `TrainingDivergedError` on a non-finite loss (R8).
  8. Compute `σ_r` and the `spread_ratio`/`collapsed` values in original units (R9, R10).
  9. Store `_tail`, the last `L + h` rows of `close`/`log_return` (R4).
  10. Set `_z = NormalDist().inv_cdf(0.5 + interval_level/2)`.
  11. Set `_fitted = True` only when every step has succeeded (B4).
  Run training and inference inside a context that enables `torch.use_deterministic_algorithms(True)` and restores the previous setting.
- [X] T017 [US1] Implement `RecurrentForecaster.predict` for the log-return target in `src/models/recurrent.py`:
  - Build the combined history `_tail ++ test_df` and set decision rows `d = len(_tail) + i − h`.
  - Get windows from `prediction_windows`, scale them with the fitted `_x_scaler` (never refit), fill NaN with 0, run the network in `eval()`/`no_grad`, and inverse-scale with `_y_scaler`.
  - Set `sigma = σ_r` and `lower/upper = ŷ ∓ z·σ_r`.
  - Return through `_finalize_output`. Do not modify `test_df` (B5, B6; data-model.md Forecast table).
- [X] T018 [P] [US1] Implement `RNNForecaster` (`name = "rnn"`) in `src/models/rnn.py`. `_build_net` returns `nn.RNN(input_size=1, hidden_size, num_layers=n_layers, nonlinearity="tanh", dropout, batch_first=True)` plus `nn.Linear(hidden_size, 1)` on the last step's top hidden state, as `.double()` (R2).
- [X] T019 [P] [US1] Implement `LSTMForecaster` (`name = "lstm"`) in `src/models/lstm.py`, the same way with `nn.LSTM` (R2).
- [X] T020 [US1] Run `pytest tests/models` (fast) and `pytest -m slow tests/models/test_recurrent_slow.py`. Fix until T011–T014 pass. If SC-002 fails with the production YAML, tune `configs/models/*.yaml` (for example `window` or `learning_rate`) and record the change in research.md R8. Do **not** lower `max_epochs`.

**Checkpoint**: US1 is fully functional. This is the MVP: log-return RNN and LSTM forecasters.

---

## Phase 4: User Story 2 - Forecast prices by forecasting returns and rebuilding the price (Priority: P1)

**Goal**: with `target="price"`, the models learn the `h`-bar cumulative log return and return
`anchor·exp(r̂)` with positive intervals. They are compared with the naive baseline in
walk-forward.

**Independent Test**: price conformance passes for both models. A walk-forward comparison
reports finite, positive forecasts and their RMSE/MAE ratios to the naive baseline.

### Tests for User Story 2 (write first, confirm they fail)

- [X] T021 [P] [US2] Add price tests to `tests/models/test_recurrent.py`, for both models with tiny overrides:
  - conformance with `target="price"` at `h = 1`;
  - `y_pred[i] == close[i−h] · exp(r̂_i)`, where `r̂_i` comes from a log-return-scale probe (a spy on the inverse-scaled network output), and for `i < h` the anchor is the last training close (US2-1, FR-012);
  - `lower = A·exp(r̂ − zσ_r)` and `upper = A·exp(r̂ + zσ_r)`, both `> 0`, with `sigma = y_pred·σ_r` and `lower ≤ y_pred ≤ upper` (FR-028);
  - a NaN close, and a close ≤ 0 (a CL=F-style negative close), at the anchor row use the most recent earlier positive close, and `summary.anchor_fallbacks` counts them (US2-3, edge case; data-model.md TrainingSummary.anchor_fallbacks).
- [X] T022 [P] [US2] Write a `slow` walk-forward test in `tests/models/test_recurrent_walkforward.py` (`@pytest.mark.slow`, production config). On a synthetic price series of about 900 rows with the default `validation.yaml`, run `compare_models([RNNForecaster.from_config("price"), LSTMForecaster.from_config("price")], df, asset="BTC-USD")`. Check that the table has `rmse_ratio`/`mae_ratio` rows for `rnn`, `lstm` and the naive baseline, and that every stitched `y_pred` is finite and `> 0` (FR-025, SC-007). Use the actual column and row names from `src/validation/results.py`.

### Implementation for User Story 2

- [X] T023 [US2] Extend `RecurrentForecaster.predict` in `src/models/recurrent.py` for the price target. For each decision row `d`, the anchor is the latest row `≤ d` in the combined history with a finite `close > 0`, and each use of an earlier row increments the fallback count. Set `y_pred = A·exp(r̂)`, `lower/upper = A·exp(r̂ ∓ z·σ_r)` and `sigma = y_pred·σ_r` (research R9). Store the count in `summary` with `dataclasses.replace` (data-model.md TrainingSummary.anchor_fallbacks). Forecast values are unaffected (FR-006).
- [X] T024 [US2] Run T021 (fast) and T022 (`-m slow`) and fix until both pass.

**Checkpoint**: US1 and US2 both work. Every guideline target is covered at `h = 1`.

---

## Phase 5: User Story 3 - Forecast several bars ahead (Priority: P2)

**Goal**: every horizon in {1, 5, 10} works for both targets and both models, with the target
gap of `≥ h` in early stopping.

**Independent Test**: `pytest tests/models -k conformance` runs all 12 combinations and passes
(SC-001).

### Tests for User Story 3 (write first, confirm they fail)

- [X] T025 [P] [US3] Parametrize conformance over `{RNNForecaster, LSTMForecaster} × {"price", "log_return"} × {1, 5, 10}` in `tests/models/test_recurrent_conformance.py`, with tiny overrides and about 250 rows so that `h = 10` still leaves enough fit samples (SC-001). Each case must finish in under 5 s.
- [X] T026 [P] [US3] Add horizon tests to `tests/models/test_recurrent.py`:
  - with `h = 5` and the log-return target, the training targets are `r[t+5]` (US3-1);
  - with `h = 10` and the price target, `y_pred[i] = close[i−10]·exp(r̂_i)` (US3-2);
  - the fitted model's `summary.n_purged == 2h − 1` (or fewer when there are not enough samples), and the split gap is `≥ h` (US3-3; data-model.md SampleSplit.purged);
  - running walk-forward on the 002 runner with `purge_gap = h` completes with one scored forecast per test row (spec US3 Independent Test).

### Implementation for User Story 3

- [X] T027 [US3] Fix any horizon-specific failures from T025/T026 in `src/models/sequence.py` and `src/models/recurrent.py`: tail length `L + h`, decision row `len(_tail) + i − h`, and the `TrainingWindowTooShortError` message for large `h`. No new public API.

**Checkpoint**: US1–US3 work. Multi-step forecasts are ready for feature 007's strategies.

---

## Phase 6: User Story 4 - Configure and reproduce training (Priority: P3)

**Goal**: every hyperparameter can be configured without code changes. Invalid values are
rejected when the model is built, and the training summary can be inspected.

**Independent Test**: editing `hidden_size` in the `TmpConfig` copy of `lstm.yaml` changes the
built network. Invalid values raise errors that name the setting. The summary fields are
populated.

### Tests for User Story 4 (write first, confirm they fail)

- [X] T028 [P] [US4] Add config-integration tests to `tests/models/test_recurrent.py`:
  - `TmpConfig.set("models/lstm.yaml", "architecture.hidden_size", 8)`, followed by `LSTMForecaster.from_config("log_return")` and a tiny fit, gives a network whose `hidden_size == 8` (US4-1);
  - `RNNForecaster("price", 1, n_layers=4)` and `hidden_size=0` raise `ValueError` naming the field and its range when the model is built, before any training (US4-2; data-model.md RecurrentConfig.n_layers, RecurrentConfig.hidden_size);
  - `from_config` takes the horizon from `experiment.yaml` (FR-021).
  Check that `TmpConfig.set` supports nested paths under `configs/models/`. If it does not, write the YAML directly in the test.
- [X] T029 [P] [US4] Add summary and collapse tests to `tests/models/test_recurrent.py`:
  - after a tiny fit, `summary.epochs_run ≥ 1` and `1 ≤ summary.best_epoch ≤ epochs_run`; `fit_loss` and `val_loss` are finite; `n_fit`, `n_val` and `n_purged` are consistent with `split_samples`; `stopped_early` is False when `max_epochs = 3` and `patience = 10` (US4-3; data-model.md TrainingSummary.epochs_run, .best_epoch, .stopped_early);
  - with `patience = 1` and a learning rate large enough to worsen the loss, `stopped_early` is True and the restored weights reproduce `val_loss` at `best_epoch`;
  - collapse: monkeypatch the network output to a constant, then `summary.collapsed` is True and `spread_ratio == 0`; on an AR(1) fixture with tiny overrides the flag follows `spread_ratio < collapse_threshold` (FR-029; data-model.md TrainingSummary.spread_ratio, .collapsed);
  - a non-finite loss (monkeypatch the loss to return NaN) raises `TrainingDivergedError` naming the epoch, and `is_fitted` stays False.

### Implementation for User Story 4

- [X] T030 [US4] Finish `src/models/recurrent.py` until T028/T029 pass:
  - `summary` raises `NotFittedError` before `fit`;
  - every `TrainingSummary` field is populated;
  - constructor override errors name the field and its allowed range (contract B1/B4).

**Checkpoint**: all user stories work on their own.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [X] T031 [P] Update the "Exports" of `src/models/__init__.py` only if that file already re-exports models (check first). Otherwise leave it, because the registry belongs to 006.
- [X] T032 [P] Add module docstrings in `src/models/sequence.py`, `recurrent.py`, `rnn.py` and `lstm.py` that cite the FRs and research R-numbers, matching the style of `src/models/base.py`.
- [X] T033 Run the whole default suite with `pytest`. Check that it passes, that the feature's fast tests take under 60 s in total (`pytest tests/models --durations=15`) and that no unmarked test exceeds 5 s (SC-005, SC-006).
- [X] T034 Run `pytest -m slow` and record the AR(1) RMSE ratios and coverage per model in the PR description.
- [X] T035 Follow `specs/005-rnn-lstm-forecasters/quickstart.md` sections 1, 2 and 4. If network access is available, also run section 3 (BTC smoke test), and note the rmse_ratio against naive and the collapse flag values for the PR.
- [X] T036 Update the 005 row in the `CLAUDE.md` roadmap to `Done` and add the `pytest -m slow` command under Common Commands.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001 → T002 → T003. T004 and T005 can run in parallel after T002.
- **Foundational (Phase 2)**: depends on Phase 1. T006, T007 and T008 run in parallel. T009 needs T006. T010 needs T007.
- **US1 (Phase 3)**: depends on Phase 2. This is the MVP.
- **US2 (Phase 4)**: depends on US1 (T016/T017 `predict`).
- **US3 (Phase 5)**: depends on US1. It needs US2 for the price cases in T025 and T026; if US2 is not done yet, run the log-return cases only.
- **US4 (Phase 6)**: depends on US1. It is independent of US2 and US3.
- **Polish (Phase 7)**: depends on every story it touches.

### Within each story

Tests come first and must fail, then the implementation, then the checkpoint run. T015 → T016 →
T017 → (T018 ∥ T019) → T020.

---

## Parallel Examples

```text
# Phase 2 (after T002–T005):
T006 tests/models/test_sequence.py  ∥  T007 tests/models/test_recurrent_config.py  ∥  T008 tests/models/conftest.py

# US1 tests:
T011 test_rnn.py  ∥  T012 test_lstm.py  ∥  T013 test_recurrent.py  ∥  T014 test_recurrent_slow.py

# US1 thin subclasses (after T017):
T018 src/models/rnn.py  ∥  T019 src/models/lstm.py

# After US1, two developers:
US2 (T021–T024)  ∥  US4 (T028–T030)
```

---

## Implementation Strategy

### MVP first (User Story 1 only)

1. Phase 1, including the `.gitignore` PR on `main` (T001), which blocks everything.
2. Phase 2: windowing, config and fixtures.
3. Phase 3 (US1): log-return RNN and LSTM at `h = 1`, conformant, reproducible, with intervals.
4. **Stop and validate**: run the fast suite and the `slow` AR(1) test.

### Incremental delivery

1. US2 makes price forecasts possible, which the UI needs (feature 006).
2. US3 adds horizons 5 and 10, which the strategies need (feature 007).
3. US4 adds configuration robustness and diagnostics.
4. Polish: timing checks, slow-suite results in the PR, CLAUDE.md status.

---

## Notes

- `[P]` means a different file with no dependency on an unfinished task.
- Never edit `src/config.py`, `src/models/base.py` or `src/validation/*` here, because they are shared (CLAUDE.md, research R11).
- Never shuffle samples, never refit a scaler outside `fit`, and never lower the production `max_epochs`.
- Commit after each task or logical group.
