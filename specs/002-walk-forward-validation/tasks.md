---

description: "Task list for 002 Walk-Forward Validation with Purge Gap"
---

# Tasks: Walk-Forward Validation with Purge Gap

**Input**: Design documents from `specs/002-walk-forward-validation/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: REQUIRED. Constitution Principle VII (NON-NEGOTIABLE) requires pytest tests for every
module, plus dedicated leakage tests for code that splits or windows data by time. Test tasks come
before the implementation they cover and must FAIL first. Every test is offline.

**Organization**: tasks are grouped by user story from spec.md, in priority order:

1. US1 (P1) folds
2. US2 (P1) walk-forward runner, metrics and leakage check
3. US3 (P2) comparison
4. US4 (P3) final holdout evaluation

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependencies on incomplete tasks).
- **[Story]**: US1–US4 from spec.md.
- Paths are relative to the repository root.
- "data-model.md `Entity.field`" cites the canonical field rule. Tasks restate a rule only when
  they narrow it.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: create the package skeleton and the new config file.

- [X] T001 Create the package skeleton: `src/validation/__init__.py` (a module docstring only; the
  re-exports are added in T029) and an empty `tests/validation/__init__.py`.
- [X] T002 [P] Create `configs/validation.yaml` with exactly the keys, defaults and comments shown
  in `contracts/config_schema.md` (scheme `expanding`, 365/365/30, `step: null`,
  `purge_gap: null`, `min_last_test_fraction: 0.5`, `max_folds: 500`,
  `final_eval_log: data/final_eval_runs.log`).

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: config parsing, test wiring, errors and test helpers that every story uses.

**⚠️ CRITICAL**: no user story work can begin until this phase is complete.

### Tests

- [X] T003 [P] Add `validation.yaml` tests to `tests/test_config.py`:
  - the shipped file parses into `Config.validation` with the defaults from T002;
  - a missing file raises `ConfigError` naming `validation.yaml`;
  - one invalid value per rule in `contracts/config_schema.md` (bad `scheme`, a size of 0,
    `step: 0`, `purge_gap: 0`, `min_last_test_fraction` of 0 and of 1.5, an empty
    `final_eval_log`) raises `ConfigError("validation.yaml: <key>: ...")`;
  - a relative `final_eval_log` resolves against the project root.
- [X] T004 [P] Write `tests/validation/test_errors.py` (Constitution VII: one test module per
  source module): `FoldConfigError` is a `ValueError`, `WalkForwardError` a `RuntimeError`,
  `HoldoutModeError` a `HoldoutViolationError` (and so a `DataLayerError`), and
  `HoldoutReuseWarning` a `UserWarning`; each keeps its message.

### Implementation

- [X] T005 Add `ValidationCfg` to `src/config.py`: a frozen dataclass with the fields and rules of
  data-model.md `ValidationCfg.scheme`, `ValidationCfg.min_train_size`,
  `ValidationCfg.train_window`, `ValidationCfg.test_size`, `ValidationCfg.step`,
  `ValidationCfg.purge_gap`, `ValidationCfg.min_last_test_fraction`, `ValidationCfg.max_folds`
  and `ValidationCfg.final_eval_log`. Add `_parse_validation(content, root)` using the existing
  `_get`, `_int`, `_choice` and `_path` helpers (add a small helper for "null or int ≥ 1" and for
  the (0, 1] fraction). Add `validation: ValidationCfg` to `Config` and load it in
  `load_config()` (update its docstring). Makes T003 pass.
- [X] T006 In `tests/conftest.py`, extend `TmpConfig.__init__` to set `validation.yaml`
  `final_eval_log` to `root / "data" / "final_eval_runs.log"`, and add a `final_eval_log`
  property (contracts/config_schema.md, "Test wiring").
- [X] T007 [P] Create `src/validation/errors.py` with `FoldConfigError(ValueError)`,
  `WalkForwardError(RuntimeError)`, `HoldoutModeError(HoldoutViolationError)` (imported from
  `src.data.errors`) and `HoldoutReuseWarning(UserWarning)`, as in data-model.md "Errors and
  warnings". Makes T004 pass.
- [X] T008 [P] Create `tests/validation/_helpers.py`:
  - `series(n, calendar="7d", seed=0)`: wraps `tests.conftest.synthetic_ohlcv` and adds a
    `log_return` column (`np.log(close).diff()`), so both targets are available;
  - `SpyForecaster(BaseForecaster)`: behaves like the naive rule and records the index and a copy
    of every frame passed to `fit` and `predict`, in a class-level list that survives
    `deepcopy`;
  - `NaNForecaster`: returns NaN `y_pred` for chosen positions;
  - `FailingForecaster`: raises inside `fit` (or `predict`) for a chosen fold;
  - `LeakyFeatureForecaster` plus a `leaky_prepare(df)` that adds a `future` column built with
    `close.shift(-1)`; the model forecasts from that column (research.md R5).

**Checkpoint**: `pytest tests/test_config.py` passes and the whole existing suite still passes.

---

## Phase 3: User Story 1 - Generate leakage-safe walk-forward folds (Priority: P1) 🎯 MVP

**Goal**: an ordered fold plan with train, purge and test windows that never overlap, with a purge
gap of at least the horizon.

**Independent Test**: `pytest tests/validation/test_folds.py`. It checks fold counts and
boundaries, strict ordering, gap ≥ horizon and non-overlapping test windows, on synthetic
indexes only.

### Tests for User Story 1 ⚠️

- [X] T009 [P] [US1] Write `tests/validation/test_folds.py` for `make_fold_spec`:
  - config defaults are merged with overrides; `train_size` maps to `min_train_size` for
    `expanding` and to `train_window` for `rolling`;
  - `step=None` resolves to `test_size`, `purge_gap=None` to the horizon, and
    `min_last_test == ceil(fraction · test_size)`;
  - **leakage test**: `purge_gap < horizon` raises `FoldConfigError` whose message states both
    values (`"purge_gap=1 is smaller than horizon=2"`);
  - sizes < 1 and a fraction outside (0, 1] raise `FoldConfigError`; an unknown override key
    raises `TypeError`;
  - `FoldSpec.to_dict()` round-trips every field.
- [X] T010 [US1] Add `make_folds` tests to `tests/validation/test_folds.py`:
  - spec US1 scenario 1 (1,000 rows, expanding, 500/50, h=1): 10 folds, the last test window has
    49 rows, every train starts at 0, every purge has 1 row, test windows are contiguous and
    disjoint;
  - scenario 2 (rolling, window 500): every train has 500 rows and starts one step after the
    previous one;
  - scenario 4 (too short): the error says rows needed (`train_size + purge_gap + min_last_test`)
    and rows available;
  - a last window shorter than `min_last_test` is dropped and recorded in `dropped_last`;
  - more than `max_folds` folds raises `FoldConfigError` with both numbers;
  - a non-increasing index raises `FoldConfigError`;
  - **leakage invariants (SC-001)**, checked for a grid of schemes, sizes, steps, gaps and
    horizons, on a 7-day and a weekday index: `train.stop == purge.start`,
    `purge.stop == test.start`, `len(purge) == purge_gap ≥ horizon`, folds in chronological
    order, and no test date repeated when `step == test_size`;
  - fold dates (`train_dates`, `purge_dates`, `test_dates`) match the index positions.

### Implementation for User Story 1

- [X] T011 [US1] In `src/validation/folds.py`, implement `FoldSpec` (frozen dataclass, fields and
  rules per data-model.md `FoldSpec.scheme`, `FoldSpec.train_size`, `FoldSpec.test_size`,
  `FoldSpec.step`, `FoldSpec.purge_gap`, `FoldSpec.horizon`, `FoldSpec.min_last_test`,
  `FoldSpec.max_folds`, plus `to_dict()`), the `FoldOverrides` TypedDict and
  `make_fold_spec(horizon, *, cfg=None, **overrides)` as in contracts/validation_api.md. Load
  `ValidationCfg` through `load_config()` when `cfg` is None; no literal defaults in code.
- [X] T012 [US1] In `src/validation/folds.py`, implement `Fold` (data-model.md `Fold.number`,
  `Fold.train`, `Fold.purge`, `Fold.test`, `Fold.train_dates`, `Fold.purge_dates`,
  `Fold.test_dates`), `FoldPlan` (data-model.md `FoldPlan.spec`, `FoldPlan.folds`,
  `FoldPlan.n_rows`, `FoldPlan.dropped_last`) and `make_folds(index, spec)` using the position
  arithmetic table in research.md R1. Generate folds while the test start is `< n`; keep or drop
  the last short window per `min_last_test`. Makes T009 and T010 pass.

**Checkpoint**: US1 works alone. `pytest tests/validation/test_folds.py` passes.

---

## Phase 4: User Story 2 - Run a model through walk-forward and get out-of-sample metrics (Priority: P1)

**Goal**: refit a fresh model per fold on training rows only, stitch out-of-sample forecasts,
and report per-fold, pooled and mean-of-folds metrics with a full run description. Includes the
walk-forward leakage check (FR-018).

**Independent Test**: `pytest tests/validation/test_metrics.py tests/validation/test_runner.py
tests/validation/test_leakage.py`. The naive baseline on a fixture gives one forecast per test
row, forecasts equal to the naive rule and metrics equal to hand-computed values.

### Tests for User Story 2 ⚠️

- [X] T013 [P] [US2] Write `tests/validation/test_metrics.py` with small hand-computed fixtures
  (tolerance 1e-9, SC-005):
  - `rmse` and `mae`, ignoring rows where `y_true` is NaN;
  - `mape` in percent with rows `y_true ≤ 0` excluded and counted (a negative price as in CL=F);
  - `directional_accuracy` with `ref=None` (log-return rule: signs of the values) and with `ref`
    (price rule: changes versus `ref`); rows with a NaN or a zero change on either side are
    excluded and counted; all rows excluded gives NaN, not 0;
  - `compute_metrics` returns the keys from contracts/validation_api.md, includes `mape` and
    `n_mape_excluded` only for `target="price"`, and has no side effects on its inputs.
- [X] T014 [P] [US2] Write `tests/validation/test_runner.py` for frame isolation (FR-004,
  FR-005, FR-007, FR-008), using `SpyForecaster`. **Leakage tests**:
  - each `fit` frame equals `df.iloc[fold.train]` exactly;
  - each `predict` frame equals `df.iloc[fold.purge.start:fold.test.stop]` exactly;
  - no frame passed to the model contains a row after `fold.test.stop`;
  - the frames are copies (mutating them inside the model does not change `df`);
  - `fit` is called exactly once per fold, on a fresh deep copy of the template;
  - purge-row forecasts are discarded: `records` contains test dates only.
- [X] T015 [US2] Add result tests to `tests/validation/test_runner.py`:
  - naive baseline, `log_return` and `price`: every test date appears once in `records` with
    `fold`, `y_true`, `y_pred` and `scored`; `y_pred` equals the naive rule computed by hand,
    including the first test rows, which use purge rows;
  - optional columns `sigma`/`lower`/`upper` appear only when the model returns them;
  - rows with NaN `y_true` are kept with `scored=False` and counted in `n_unscored`;
  - `fold_metrics` has one row per fold with the columns of data-model.md; `mape` is present for
    price only; the naive price baseline has `dir_acc` NaN and `n_dir_excluded == n_scored`;
  - `aggregate` equals `compute_metrics` over the pooled scored rows; `mean_of_folds` equals the
    unweighted mean of the per-fold values with NaN folds skipped;
  - `description` holds every FR-016 field with `evaluation == "walk_forward"`, and `str()` gives
    a one-line summary.
- [X] T016 [US2] Add error and reproducibility tests to `tests/validation/test_runner.py`:
  - a fitted template, or a frame missing `template.target_column`, raises `ValueError`;
  - `NaNForecaster` raises `WalkForwardError` naming the model, the fold, its test dates and the
    number of missing forecasts; no result is returned;
  - `FailingForecaster` raises `WalkForwardError` with the same context, chained from the
    original exception;
  - two runs with the same seed give identical `records` and metrics (SC-003), and the seed in
    `description` equals `experiment.seed`;
  - SC-004: the naive baseline on a synthetic 3,650-row 7-day series with `test_size=30` finishes
    in under 5 s.
- [X] T017 [P] [US2] Write `tests/validation/test_leakage.py` (FR-018, SC-002):
  - `check_walk_forward_leakage` passes for the naive baseline, for both targets;
  - it raises `AssertionError` naming the fold, the date and both values for
    `LeakyFeatureForecaster` with `prepare=leaky_prepare`, for each of at least 10 seeds;
  - the default fold is the middle fold that still has later rows; an explicit `fold` is honoured.
- [X] T018 [P] [US2] Write `tests/validation/test_results.py` (Constitution VII): `RunDescription`,
  `WalkForwardResult` and `ComparisonResult` are frozen (assignment raises
  `FrozenInstanceError`); `RunDescription.to_dict()` holds every FR-016 field;
  `str(RunDescription)` is one line containing the asset, target, horizon, scheme, `n_folds` and
  `evaluation`, and mentions a dropped short last window when the plan has one.

### Implementation for User Story 2

- [X] T019 [P] [US2] Implement `src/validation/metrics.py`: `rmse`, `mae`, `mape`,
  `directional_accuracy` and `compute_metrics` per research.md R6–R7 and the signatures in
  contracts/validation_api.md. Vectorised NumPy, no per-row loops. Makes T013 pass.
- [X] T020 [P] [US2] Implement `src/validation/results.py`: `RunDescription` (data-model.md
  `RunDescription.asset`, `RunDescription.model`, `RunDescription.start`, `RunDescription.end`,
  `RunDescription.target`, `RunDescription.horizon`, `RunDescription.fold_spec`,
  `RunDescription.n_folds`, `RunDescription.seed`, `RunDescription.evaluation`, with `to_dict()`
  and a one-line `__str__`; add an optional `dropped_last: str | None` holding the date range of
  a dropped short last window, shown in the summary, so the drop is reported per the spec's Edge
  Cases), `WalkForwardResult` (data-model.md `WalkForwardResult.description`,
  `WalkForwardResult.plan`, `WalkForwardResult.records`, `WalkForwardResult.fold_metrics`,
  `WalkForwardResult.aggregate`, `WalkForwardResult.mean_of_folds`) and `ComparisonResult`
  (data-model.md `ComparisonResult.table`, `ComparisonResult.results`, `ComparisonResult.plan`,
  `ComparisonResult.baseline_label`). Frozen dataclasses, no logic beyond formatting. Makes T018
  pass.
- [X] T021 [US2] In `src/validation/runner.py`, implement the internal
  `_run_fold(template, df, fold, *, label) -> pd.DataFrame`: `set_seed(experiment.seed)`,
  `deepcopy(template)`, `fit(df.iloc[fold.train].copy())`,
  `predict(df.iloc[fold.purge.start:fold.test.stop].copy())`, drop the purge rows, and build the
  fold's records with the columns data-model.md `OutOfSampleRecords.fold`,
  `OutOfSampleRecords.y_true`, `OutOfSampleRecords.y_pred`, `OutOfSampleRecords.sigma`,
  `OutOfSampleRecords.lower`, `OutOfSampleRecords.upper` and `OutOfSampleRecords.scored`
  (section "Out-of-Sample Records (`WalkForwardResult.records`)"), indexed by test dates named
  `date`. Wrap fit/predict exceptions and NaN
  forecasts in `WalkForwardError` (research.md R8). Depends on T012, T019, T020.
- [X] T022 [US2] In `src/validation/runner.py`, implement `walk_forward(template, df, *, asset,
  label=None, plan=None, **overrides)` per contracts/validation_api.md: validate the template is
  unfitted and the target column exists, build the plan with
  `make_folds(df.index, make_fold_spec(template.horizon, **overrides))` unless `plan` is given,
  run `_run_fold` for every fold, concatenate `records` once at the end, and compute
  `fold_metrics` (data-model.md `FoldMetrics.test_start`, `FoldMetrics.test_end`,
  `FoldMetrics.n_test`, `FoldMetrics.n_scored`, `FoldMetrics.n_unscored`, `FoldMetrics.rmse`,
  `FoldMetrics.mae`, `FoldMetrics.mape`, `FoldMetrics.dir_acc`, `FoldMetrics.n_dir_excluded`,
  `FoldMetrics.n_mape_excluded`), the pooled `aggregate` and
  `mean_of_folds` (FR-011–FR-013). For price targets pass `ref = df["close"]` at position
  `t − horizon` (research.md R6). Fill `RunDescription` with `evaluation="walk_forward"` and
  `dropped_last` from `plan.dropped_last`. Makes
  T014–T016 pass.
- [X] T023 [US2] Implement `src/validation/leakage.py`: `check_walk_forward_leakage(template, df,
  *, fold=None, prepare=None, seed=None, **overrides)` per research.md R5. Build the plan once from
  the unperturbed `df`, perturb every numeric value after the chosen fold's test window (seeded,
  scaled by `|value| + 1`, as in `check_conformance`), rerun with the same plan, and compare
  folds `0..fold` to 1e-12. Makes T017 pass.

**Checkpoint**: US1 + US2 work. Quickstart scenarios 2, 3 and 6 can be run.

---

## Phase 5: User Story 3 - Compare several models on identical folds against a baseline (Priority: P2)

**Goal**: one comparison table over shared folds, with the naive baseline always included and
error ratios relative to it.

**Independent Test**: `pytest tests/validation/test_compare.py`.

### Tests for User Story 3 ⚠️

- [X] T024 [P] [US3] Write `tests/validation/test_compare.py`:
  - two models in, N + 1 = 3 rows out, including `naive (baseline)` (SC-006);
  - the baseline's `rmse_ratio` and `mae_ratio` are exactly 1.0; other ratios equal
    model / baseline on the same rows;
  - every result has identical scored dates and every run uses the same `FoldPlan`;
  - a list with a repeated model name gets labels `name`, `name#2`; a mapping keeps its labels;
  - passing a naive model explicitly still adds the baseline (N + 1 rows);
  - mixing `price` and `log_return`, or different horizons, raises `ValueError` listing
    `label: target/horizon` for every model;
  - `table` has an `evaluation` column equal to `walk_forward` (FR-022).

### Implementation for User Story 3

- [X] T025 [US3] Implement `src/validation/compare.py`: `compare_models(models, df, *, asset,
  **overrides)` per research.md R11 and contracts/validation_api.md. Build one plan, add
  `NaiveForecaster(target, horizon)` as `naive (baseline)`, call `walk_forward(..., plan=plan)`
  for each label, and assemble `ComparisonResult.table` (data-model.md `ComparisonResult.table`,
  including its invariants). Makes T024 pass.

**Checkpoint**: US1–US3 work. Quickstart scenario 4 can be run.

---

## Phase 6: User Story 4 - One-time final evaluation on the locked holdout (Priority: P3)

**Goal**: in `final_eval` mode only, fit once on development data minus the purge gap, score the
holdout, label the result "final holdout" and record the run.

**Independent Test**: `pytest tests/validation/test_final_eval.py`, using `TmpConfig` and
`FakeFetcher` with data spanning the 2026-06-01 cutoff.

### Tests for User Story 4 ⚠️

- [X] T026 [P] [US4] Write `tests/validation/test_final_eval.py`:
  - **leakage test**: in `dev` mode, `final_evaluation` raises `HoldoutModeError` and
    `FakeFetcher.calls` is empty and no model `fit` is called (SpyForecaster) (FR-019, SC-007);
  - in `final_eval` mode (set via `TmpConfig.set("data.yaml", "holdout.mode", "final_eval")`):
    `fit` is called once, on rows ending `purge_gap` rows before the first holdout row; the
    `predict` frame is the purge rows plus the holdout rows; every holdout row up to `end` is
    scored;
  - the result is a `WalkForwardResult` with one fold and `description.evaluation ==
    "final_holdout"` and all FR-016 fields;
  - the run log gets one JSON line with the keys `ts`, `asset`, `model`, `target`, `horizon`,
    `settings` and `metrics`;
  - a second run with the same `(asset, model, target, horizon)` warns `HoldoutReuseWarning`,
    still runs, and leaves 2 lines; a different model gives no warning;
  - `factors=[...]` uses `build_panel`; an empty holdout, or fewer than `purge_gap + 1`
    development rows, raises `WalkForwardError`;
  - an `end` before `holdout.cutoff` raises `WalkForwardError` saying the holdout range is empty,
    and no model is fitted;
  - the real `data/` directory is untouched (the log is at `TmpConfig.final_eval_log`).

### Implementation for User Story 4

- [X] T027 [US4] Implement `src/validation/final_eval.py`: `final_evaluation(template, ticker,
  start, end, *, factors=None, price_source="corrected", fetcher=None, purge_gap=None)` per
  research.md R10 and contracts/validation_api.md. Check `holdout.mode` first, then load with
  `load_series`/`build_panel`, split at `holdout.cutoff`, build one synthetic `Fold`, and reuse
  `_run_fold` and the metrics code from `runner.py`. Validate `purge_gap ≥ horizon` through
  `make_fold_spec`. If `end < holdout.cutoff`, or no rows fall in `[cutoff, end]`, raise
  `WalkForwardError` before fitting.
- [X] T028 [US4] In `src/validation/final_eval.py`, add the run-log helpers: read the JSON-lines
  file at `validation.final_eval_log` (missing file = no entries), warn `HoldoutReuseWarning` on a
  duplicate `(asset, model, target, horizon)` key, and append one record with data-model.md
  `FinalEvaluationRecord.ts` (UTC ISO format), `FinalEvaluationRecord.asset`,
  `FinalEvaluationRecord.model`, `FinalEvaluationRecord.target`, `FinalEvaluationRecord.horizon`,
  `FinalEvaluationRecord.settings` (`start`, `end`, `cutoff`, `purge_gap`, `seed`,
  `hyperparams`) and `FinalEvaluationRecord.metrics` (the aggregate). Create the
  parent directory if needed. Makes T026 pass.

**Checkpoint**: all four stories work. Quickstart scenario 5 can be run on a temporary config.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [X] T029 Re-export the public API in `src/validation/__init__.py` exactly as listed at the top of
  contracts/validation_api.md, with `__all__`.
- [X] T030 [P] Add `tests/validation/test_init.py` asserting that every name in the contract's
  import block is importable from `src.validation`.
- [X] T031 [P] Fix stale feature numbers in `specs/002-walk-forward-validation/contracts/validation_api.md`
  ("Stability" section): the consumers are features 007 (backtest engine) and 006 (Streamlit UI)
  per the CLAUDE.md roadmap.
- [X] T032 [P] Update `CLAUDE.md`: set 002's status in the Roadmap table to `Done`, and add one
  bullet under Architecture Conventions naming the validation entry points (`walk_forward`,
  `compare_models`, `final_evaluation`, `check_walk_forward_leakage` in `src/validation/`).
- [X] T033 Run `pytest` (offline suite) and `pytest --cov=src/validation`; (395 passed; `src/validation/` coverage 94–100% per module, `pytest-cov` added to `requirements.txt`) every module in
  `src/validation/` has a test module and the whole suite passes.
- [X] T034 Run quickstart.md scenarios 2, 3, 4 and 6 against cached BTC data (scenario 3 needs a
  network download the first time; skip it if offline and say so). Do not run scenario 5 against
  the real config.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: none.
- **Foundational (Phase 2)**: depends on Setup. Blocks every story.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on US1 (the runner consumes `FoldPlan`). Its tests and
  `metrics.py`/`results.py` can be written in parallel with US1.
- **US3 (Phase 5)**: depends on US2 (`walk_forward`).
- **US4 (Phase 6)**: depends on US2 (`_run_fold`, metrics). Independent of US3, so US3 and US4 can
  run in parallel.
- **Polish (Phase 7)**: after all stories.

### Task-level dependencies

- T007 → T004 passes; T005 → T003 passes; T006 needs T005 (the key must exist).
- T011 → T012 (same file).
- T019, T020 → T021 → T022 → T023.
- T022 → T025.
- T021, T022 → T027 → T028 (same file).
- T029 needs T012, T022, T023, T025, T028.

### Within Each User Story

- Tests are written first and must FAIL.
- Data structures before functions; functions before the code that composes them.
- Finish a story's checkpoint before moving on.

---

## Parallel Examples

### Foundational

```bash
Task: "T003 validation.yaml tests in tests/test_config.py"
Task: "T004 tests/validation/test_errors.py"
Task: "T007 errors in src/validation/errors.py"
Task: "T008 test helpers in tests/validation/_helpers.py"
```

### User Story 2

```bash
# Tests, all different files or independent sections:
Task: "T013 tests/validation/test_metrics.py"
Task: "T014 tests/validation/test_runner.py (then T015, T016 in sequence)"
Task: "T017 tests/validation/test_leakage.py"
Task: "T018 tests/validation/test_results.py"
# Implementation that does not depend on the runner:
Task: "T019 src/validation/metrics.py"
Task: "T020 src/validation/results.py"
```

### After US2

```bash
Task: "US3: T024 + T025 (compare.py)"
Task: "US4: T026–T028 (final_eval.py)"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Phase 1 + Phase 2.
2. Phase 3 (US1): the fold generator with its leakage invariants.
3. **STOP and VALIDATE**: `pytest tests/validation/test_folds.py`.

### Incremental Delivery

1. Setup + Foundational → config and helpers ready.
2. US1 → folds (MVP).
3. US2 → walk-forward runner, metrics, leakage check. This is what features 003–007 need.
4. US3 → model comparison.
5. US4 → final holdout evaluation (needed only at the end of the project, feature 009).
6. Each step leaves `pytest` green, so it can merge to `main` at any checkpoint.

### Unblocking other features

Features 003–005 (models) only need feature 001 to start. They need US2 here to run their models
through walk-forward, so prioritise US1 + US2 if model work is running in parallel worktrees.

---

## Notes

- [P] tasks touch different files and have no dependencies on incomplete tasks.
- Story labels map tasks to spec.md user stories.
- Commit after each task or logical group.
- Avoid same-file conflicts: T014–T016 all edit `tests/validation/test_runner.py`, so run them in
  sequence if done by different agents.
