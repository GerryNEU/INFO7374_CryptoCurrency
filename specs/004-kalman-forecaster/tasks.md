---

description: "Task list for the Kalman filter forecaster (004)"
---

# Tasks: Kalman Filter Forecaster

**Input**: Design documents from `specs/004-kalman-forecaster/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/kalman_forecaster.md,
contracts/config_schema.md, quickstart.md

**Tests**: Required. The spec mandates leakage tests (FR-014) and parameter-recovery tests
(FR-025), and constitution Principle VII requires a test module for every `src/` module. Within
each story, write the tests first and confirm they fail before implementing.

**Organization**: Tasks are grouped by user story. All model code goes in one module,
`src/models/kalman.py`, and all tests in `tests/models/test_kalman.py`. Most tasks therefore touch
the same two files and are sequential. `[P]` marks only tasks on separate files.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1–US6)

## Path Conventions

Single project: `src/`, `tests/` and `configs/` at the repository root (plan.md, Project Structure).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Dependency and environment

- [x] T001 Prerequisite R0 (research.md): `.gitignore` anchored to `/data/`, and `src/data/` and `tests/data/` tracked on `main` and merged into this branch (commits `ef85eaa`, `30ef518`). Verify with `python -c "import src.config, src.data.loader"`
- [x] T002 Add `statsmodels>=0.14` to `requirements.txt` (research R1; it pulls `scipy`). Install it into `.venv` and check `python -c "import statsmodels, scipy"`. Note in the commit message that a merge conflict with 003/005 on this file is expected
- [x] T003 [P] Create `configs/models/kalman.yaml` with exactly the five keys and defaults in contracts/config_schema.md (`state_model: local_level`, `price_space: log`, `interval_level: 0.95`, `min_train_size: 30`, `maxiter: 200`), with the comment header from that contract

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Config loading, module skeleton and simulators that every story uses

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [x] T004 [P] Create the test helper `tests/models/_kalman_sim.py` with seeded simulators, all built on `numpy.random.default_rng(seed)` and returning a `pd.DataFrame` on a daily `DatetimeIndex` (research R10):
  - `simulate_local_level(n, q, h, seed, start_level)`
  - `simulate_local_linear_trend(n, q_level, q_slope, h, seed)`
  - `as_price_frame(y_log)`, which adds `close = exp(y)` and `log_return` columns
- [x] T005 Create `src/models/kalman.py` with the module docstring and the public skeleton from contracts/kalman_forecaster.md:
  - the `KalmanConfig` frozen dataclass, with fields from data-model.md (`KalmanConfig.state_model`, `KalmanConfig.price_space`, `KalmanConfig.interval_level`, `KalmanConfig.min_train_size`, `KalmanConfig.maxiter`);
  - the `FittedKalman` frozen dataclass, with fields from data-model.md (`FittedKalman.state_model`, `.observed`, `.params`, `.loglike`, `.converged`, `.n_obs`, `.scale`, `.train_end`);
  - `KalmanConvergenceWarning(UserWarning)`;
  - a `KalmanForecaster(BaseForecaster)` stub with `name = "kalman"`
- [x] T006 Implement `load_kalman_config(config_dir=None)` in `src/models/kalman.py`:
  - read `models/kalman.yaml` under `src.config.resolve_config_dir(config_dir)`;
  - validate each key per contracts/config_schema.md and data-model.md (`KalmanConfig.state_model` and `KalmanConfig.price_space` are allowed-value choices, `KalmanConfig.interval_level` is in (0, 1), `KalmanConfig.min_train_size` and `KalmanConfig.maxiter` are integers ≥ 1);
  - reject unknown keys;
  - raise `src.data.errors.ConfigError("models/kalman.yaml: <key>: <reason>")`, listing the allowed values for choice keys (FR-021, FR-022, research R8)
- [x] T007 Implement `KalmanForecaster.__init__` and `from_config` in `src/models/kalman.py`:
  - keyword overrides (`state_model`, `price_space`, `interval_level`, `min_train_size`, `maxiter`, `config_dir`) take precedence over file values;
  - when every override is given, the file is not read;
  - overrides are validated by the same rules, raising `ValueError` naming the keyword;
  - `from_config(target, exp_cfg=None, **overrides)` takes the horizon from `experiment.yaml` through `BaseForecaster.from_config` (contracts/kalman_forecaster.md);
  - store the result in `self.config`, set `self.fitted_ = None`, and add a `summary` property that raises `NotFittedError` before fit
- [x] T008 Write the foundational config tests in `tests/models/test_kalman.py`:
  - the shipped `configs/models/kalman.yaml` loads to the documented defaults;
  - each invalid value from contracts/config_schema.md raises `ConfigError` naming the key, using `tmp_config_dir.write("models/kalman.yaml", ...)`;
  - an unknown key is rejected;
  - a missing file raises `ConfigError`;
  - overrides win over the file;
  - an invalid override raises `ValueError` (FR-022);
  - `summary` before fit raises `NotFittedError`

**Checkpoint**: The config and skeleton are ready, and `pytest tests/models/test_kalman.py -k config` passes.

---

## Phase 3: User Story 1 - Forecast either target with a local-level Kalman filter (Priority: P1) 🎯 MVP

**Goal**: A local-level `KalmanForecaster` that fits by MLE on the training window and forecasts both targets in the standard schema (`y_pred`, `sigma`, `lower`, `upper`).

**Independent Test**: The shared conformance check passes for `price` and `log_return` at horizon 1, and a walk-forward comparison against naive completes on a fixture series.

### Tests for User Story 1 ⚠️ (write first, confirm they fail)

- [x] T009 [US1] Add these US1 tests in `tests/models/test_kalman.py`:
  - `check_conformance(KalmanForecaster(target, 1, state_model="local_level"), train, test)` passes for target `price` (log space) and for target `log_return`, on a simulated series from `tests/models/_kalman_sim.py`;
  - predict before fit raises `NotFittedError`;
  - the output has exactly the columns `y_pred`, `sigma`, `lower` and `upper`, with `attrs` model `"kalman"`;
  - the forecast-table invariants from data-model.md (Forecast table) hold: `sigma > 0`, `lower ≤ y_pred ≤ upper`, all values finite;
  - interval width matches `q = Φ⁻¹((1 + interval_level)/2)` for level-space and return targets;
  - `fit` does not mutate `train_df`;
  - `summary` reports `FittedKalman.state_model`, `.observed`, `.params`, `.loglike`, `.converged` and `.n_obs` (data-model.md)
- [x] T010 [US1] Add a test in `tests/models/test_kalman.py` that runs `src.validation.compare_models([KalmanForecaster.from_config("price")], df)` on a fixture or simulated price frame with a small `validation.yaml` override via `tmp_config_dir` (spec US1 scenario 5). Every fold must report metrics for both `kalman` and `naive`, with no `NaN` forecasts

### Implementation for User Story 1

- [x] T011 [US1] Implement the observed-series preparation in `src/models/kalman.py`:
  - pick the target column;
  - for target `price` with `price_space: log`, take `ln(close)`; with `level`, take `close`; for `log_return`, take the series as-is (FR-002a, FR-005, research R6);
  - set `FittedKalman.observed` to `log_price`, `price` or `log_return` (data-model.md);
  - training window: a non-positive price in log space raises `ValueError`, naming the first date and `price_space: level`;
  - forecast window: a non-positive price becomes `NaN`, with a `UserWarning` naming the first date (FR-018)
- [x] T012 [US1] Implement `fit(train_df)` for the local level in `src/models/kalman.py`:
  - **Validate**: the target column exists; the non-missing count is ≥ `KalmanConfig.min_train_size`, raised to at least `n_diffuse + 2` (data-model.md); the series is not constant (FR-009).
  - **Scale**: compute the internal scale `FittedKalman.scale` from the training window only (std of first differences for price series, std of the series for `log_return`, 1 if it is zero; research R5).
  - **Estimate**: build `UnobservedComponents(y/c, level="local level", use_exact_diffuse=True)` (R4) and call `fit(method="lbfgs", maxiter=KalmanConfig.maxiter, disp=False, return_params=True)`, which skips the smoother (R2). Read convergence from the optimiser return values.
  - **Validity**: non-finite parameters or negative variances raise `ValueError`. Non-convergence emits `KalmanConvergenceWarning` and keeps the estimate (FR-010, R7).
  - **Store `FittedKalman`**: params in original units (`sigma2_irregular`, `sigma2_level`, multiplied by `c²`), `loglike` from `model.filter(params)`, `n_obs`, `train_end`, and the training `y` series for later continuation.
- [x] T013 [US1] Implement `predict(test_df)` in `src/models/kalman.py` with the continuous fixed-parameter filter (research R3):
  - check the model is fitted; require `test_df.index.min() > FittedKalman.train_end` (data-model.md), else raise `ValueError`;
  - build `y_full = concat(y_train, y_test)` scaled by `c`, and run `UnobservedComponents(...).filter(params)`, never `smooth`;
  - for each test row `i`, take the origin `o = n_train + i − h`, read `filtered_state[:, o]` and `filtered_state_cov[:, :, o]`, and compute `μ = Z Tʰ a_o` and `s² = Z(Tʰ P_o Tʰ′ + Σ_{j<h} Tʲ RQR′ Tʲ′)Z′ + H` from the system matrices; then unscale (`μ·c`, `s²·c²`);
  - map to `y_pred`, `sigma`, `lower` and `upper` per observed series, using the table in contracts/kalman_forecaster.md (lognormal median and quantiles for `log_price`, symmetric otherwise; `q` from `scipy.stats.norm.ppf`);
  - return through `self._finalize_output(out, test_df)` (FR-004, FR-012, FR-013)
- [x] T014 [US1] Run `pytest tests/models/test_kalman.py -k "conformance or config or compare"` and fix until green. Then run `pytest` to confirm the existing suite still passes

**Checkpoint**: US1 is a working, contract-conformant local-level Kalman model for both targets at horizon 1 (MVP).

---

## Phase 4: User Story 2 - Trust that forecasts use filtered information only (Priority: P1)

**Goal**: Prove that no forecast, interval or innovation uses future rows or smoothed states, and that parameters stay fixed after fit.

**Independent Test**: Perturb or append future rows; forecasts at earlier rows stay bit-for-bit identical. Parameters are unchanged after predict calls. The smoother is never invoked.

### Tests for User Story 2

- [x] T015 [US2] Add these leakage tests in `tests/models/test_kalman.py` (FR-014, SC-004):
  - **Append rows**: forecast `test[:n]` and `test[:n+k]`; the first `n` rows of all four columns are bit-for-bit equal (`np.array_equal`).
  - **Manual perturbation**: replace rows `≥ i − h + 1` with arbitrary values; row `i` (all four columns) is unchanged. This goes beyond the shared check, which only compares `y_pred`.
  - **Parameter immutability**: `summary.params` is identical before and after two `predict` calls on different windows (FR-007).
  - **Train-side causality**: perturbing the last training rows of a copy leaves the earlier one-step filtered quantities unchanged. This is covered fully in US6 for innovations.
- [x] T016 [US2] Add these smoother guards in `tests/models/test_kalman.py` (research R2):
  - **Spy**: monkeypatch `statsmodels.tsa.statespace.mlemodel.MLEModel.smooth` to raise, then run `fit`, `predict` and (once US6 exists) `standardized_innovations` successfully.
  - **Static**: the source text of `src/models/kalman.py` contains no `smooth` token.

### Implementation for User Story 2

- [x] T017 [US2] Fix any leak or smoother use the tests in T015–T016 expose in `src/models/kalman.py`. For example, make sure `fit(..., return_params=True)` is used so the default post-fit smoother never runs (FR-011). Rename any identifier containing `smooth` so the static guard holds

**Checkpoint**: US1 and US2 pass. Leakage is proven with tests, not just argued.

---

## Phase 5: User Story 3 - Forecast several steps ahead (Priority: P1)

**Goal**: Horizons 1, 5 and 10 work, forecast `sigma` grows with the horizon, and rows with `i < h` are forecast from the training-window end.

**Independent Test**: Conformance passes for h ∈ {1, 5, 10}; sigma is non-decreasing in h; a test window shorter than h still gets a forecast for every row.

### Tests for User Story 3

- [x] T018 [US3] Add these tests in `tests/models/test_kalman.py`:
  - **Conformance**: parametrise over `target × horizon ∈ {1, 5, 10}` for the local level (FR-015).
  - **Sigma grows with h**: for one fitted parameter set, refit-free comparison across horizons (build forecasters with the same overrides and the same training data; MLE is deterministic, FR-023). Sigma at a fixed test row is non-decreasing in `h`, and strictly increasing when `sigma2_level > 0` (FR-016).
  - **Short window**: with `h = 10` and an 8-row test window, all rows are finite (spec US3 scenario 3).
  - **Local-level mean**: the `μ` equals the filtered level at origin `o`, checked against a direct `filter` call.

### Implementation for User Story 3

- [x] T019 [US3] Vectorise and check the `h`-step moment computation in `src/models/kalman.py`:
  - precompute `Tʰ` and the accumulated `Σ_{j<h} Tʲ RQR′ Tʲ′` once per predict call;
  - handle origins `o < n_diffuse` with a clear `ValueError` (the training window is too short for `h`), so a degenerate diffuse state is never forecast;
  - confirm the `i < h` path reads origins inside the training window (FR-012, FR-015)

**Checkpoint**: All P1 stories are done. The model is usable for T+5 and T+10 strategies.

---

## Phase 6: User Story 4 - Recover known parameters from simulated data (Priority: P2)

**Goal**: Evidence that MLE recovers true variances on simulated processes.

**Independent Test**: The simulate → fit → compare loop stays within tolerances over fixed seeds.

### Tests for User Story 4

- [x] T020 [US4] Add local-level recovery tests in `tests/models/test_kalman.py` (FR-025, SC-002, research R10):
  - parametrise over 3 seeds × `Q/H ∈ {0.1, 1, 10}`, with `n = 2000`, using `simulate_local_level` from `tests/models/_kalman_sim.py` and target `log_return` (the observed series is used as-is) or `price` with `price_space: level`;
  - relative error ≤ 25% for `FittedKalman.params["sigma2_irregular"]` and `["sigma2_level"]` (data-model.md);
  - report the seed in assertion messages
- [x] T021 [US4] Add a pure-random-walk test in `tests/models/test_kalman.py` (spec US4 scenario 3): with `H = 0`, the estimated `sigma2_irregular` is small relative to `sigma2_level` (for example < 5% of it). One-step `y_pred` is within a small tolerance of `NaiveForecaster` on the same test window. Forecasts, sigma and intervals stay finite and positive (boundary-variance edge case)

### Implementation for User Story 4

- [x] T022 [US4] Tune only what the recovery tests show is needed in `src/models/kalman.py`, such as start parameters taken from the scaled training variance. Do not loosen the tolerances. If a seed is genuinely borderline, record it in a comment next to the test with the observed error, rather than silently swapping seeds (research R10). **Done:** no tuning was needed. Seed 11 at Q/H = 10 misses on `H` (0.68× the truth, the same as plain statsmodels MLE) and is a strict `xfail` with that note

**Checkpoint**: Local-level estimation is verified against the truth.

---

## Phase 7: User Story 5 - Choose the state model and settings from configuration (Priority: P2)

**Goal**: The local linear trend is selectable from `configs/models/kalman.yaml`, and the fitted summary reports the settings used.

**Independent Test**: Build from config with each state model, fit, check conformance, and confirm the summary matches the file.

### Tests for User Story 5

- [x] T023 [US5] Add these tests in `tests/models/test_kalman.py`:
  - with `state_model: local_linear_trend` written into the `tmp_config_dir` copy of `models/kalman.yaml`, `KalmanForecaster.from_config(target)` passes conformance for both targets × h ∈ {1, 5, 10}. With the US1 and US3 cases this completes the 12 combinations in SC-001;
  - an unknown `state_model` raises an error listing the allowed names (spec US5 scenario 2);
  - `summary` reports `FittedKalman.state_model == "local_linear_trend"`, `FittedKalman.params` with keys `sigma2_irregular`, `sigma2_level` and `sigma2_trend`, `.loglike`, `.converged` and `.n_obs` (data-model.md; spec US5 scenario 3)
- [x] T024 [US5] Add a local-linear-trend recovery test in `tests/models/test_kalman.py` (SC-003): use `simulate_local_linear_trend` with `n = 2000` and a slope variance of about 1% of the level variance. Level and observation variances must be within 25% and slope variance within 50%
- [x] T025 [US5] Add a test in `tests/models/test_kalman.py` checking that the local-linear-trend mean equals `level + h · slope` from the filtered state at the origin

### Implementation for User Story 5

- [x] T026 [US5] Extend `fit` and `predict` in `src/models/kalman.py` for `KalmanConfig.state_model == "local_linear_trend"` (data-model.md):
  - build `UnobservedComponents(level="local linear trend", use_exact_diffuse=True)`;
  - map the statsmodels parameter names to `sigma2_irregular`, `sigma2_level` and `sigma2_trend` in original units;
  - use `n_diffuse = 2` in the minimum-size rule and the origin check;
  - reuse the generic `Z`, `T`, `R`, `Q`, `H` moment code unchanged (FR-003)

**Checkpoint**: Both state models work from configuration.

---

## Phase 8: User Story 6 - Inspect standardized innovations (Priority: P3)

**Goal**: The `standardized_innovations` method returns `v_t / √F_t` for the training window or a later window, without adding a forecast column.

**Independent Test**: On a correctly specified simulation the innovations are close to N(0, 1), causal, and absent from `predict` output.

### Tests for User Story 6

- [x] T027 [US6] Add these tests in `tests/models/test_kalman.py`:
  - **Shape**: `standardized_innovations()` (training) and `standardized_innovations(test_df)` return a `pd.Series` named `innovation`, indexed like the window, with `NaN` at missing observations and diffuse periods (data-model.md, Standardized innovations);
  - **Distribution**: on a 2,000-row simulated series, the test-window mean is within 0.1 of 0 and the variance within 0.15 of 1 (spec US6 scenario 2);
  - **Causality**: perturbing rows `> t` leaves the innovation at `t` unchanged (FR-020);
  - **Window position**: a `df` that overlaps or precedes the training window raises `ValueError`;
  - **No column**: `predict` output has no innovation column (spec US6 scenario 3);
  - **Before fit**: raises `NotFittedError`

### Implementation for User Story 6

- [x] T028 [US6] Implement `standardized_innovations(df=None)` in `src/models/kalman.py` (research R9):
  - with `df=None`, filter the training series with the fitted parameters and return `standardized_forecasts_error` for those rows;
  - otherwise, check `df.index.min() > FittedKalman.train_end` (data-model.md), reuse the continuous `filter(params)` over `train + df` from `predict` (factor it into a shared private helper), and return the rows of `df`;
  - apply the same non-positive-price handling as forecast windows (FR-018, FR-019);
  - then re-run the US2 smoother spy test (T016) with this method included

**Checkpoint**: All user stories are complete.

---

## Phase 9: Polish & Cross-Cutting Concerns

- [x] T029 Add edge-case tests in `tests/models/test_kalman.py`, named with `edge` for `-k edge` (spec Edge Cases):
  - missing values in training (the fit still works) and in test (those rows still get forecasts; FR-017);
  - purge-style leading test rows (a test frame that includes unscored history rows);
  - a training window below `min_train_size` (the message states the minimum and the count found);
  - a constant training series;
  - a non-positive training price in log space (error names the date and `price_space: level`);
  - a non-positive test price (`UserWarning`, the row is treated as missing, earlier forecasts unchanged);
  - non-convergence: `maxiter=1` triggers `KalmanConvergenceWarning` and still returns, with `summary.converged is False`;
  - wide price levels: an EUR/USD-like level of about 1.1 and a BTC-like level of about 60,000 both fit with the default config, no rescaling (SC-006)
- [x] T030 Add an interval-coverage test in `tests/models/test_kalman.py`, named `coverage`, on a correctly specified local level with a test window of at least 500 rows at `interval_level = 0.95`. Coverage must be in [0.92, 0.98] (SC-007)
- [x] T031 Add a determinism test in `tests/models/test_kalman.py`: two fits on the same data give identical `summary.params` and identical forecasts (FR-023, SC-008)
- [x] T032 Add a timing smoke test in `tests/models/test_kalman.py`: fit on 2,000 rows plus predict on 30 takes under 5 s (SC-005). Then run `pytest tests/models/test_kalman.py --durations=10` and confirm the module takes under 30 s (SC-009). If it doesn't, shrink the non-recovery fixtures
- [x] T033 Run all quickstart.md scenario checks 1–10 and the full `pytest`. Optionally run the manual BTC walk-forward check from quickstart.md (it downloads data, so it is not part of the offline suite). Record the Kalman/naive RMSE ratio in the PR description
- [x] T034 [P] Update the `CLAUDE.md` roadmap row 004 status to `Done` (the status column only, to keep merge conflicts small)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001 is done. T002 and T003 can run in parallel.
- **Foundational (Phase 2)**: depends on Setup. T004 can run in parallel with T005. T005 → T006 → T007 → T008.
- **US1 (Phase 3)**: depends on Foundational. It is the MVP and everything else builds on it.
- **US2 (Phase 4)**: depends on US1, because it tests the `predict` path.
- **US3 (Phase 5)**: depends on US1. It can run alongside US2 in principle, but both edit the same two files, so do them in sequence.
- **US4 (Phase 6)**: depends on US1 (`fit`). It is independent of US2 and US3.
- **US5 (Phase 7)**: depends on US1 and US3, since it reuses the generic moment code.
- **US6 (Phase 8)**: depends on US1 (it shares the continuous-filter helper). T028 revisits the US2 spy test.
- **Polish (Phase 9)**: depends on every story.

### Story completion order

`Setup → Foundational → US1 (MVP) → US2 → US3 → US4 → US5 → US6 → Polish`

### Parallel Opportunities

Most work is in one source file and one test file, so real parallelism is limited:

- T002 ‖ T003 (requirements and config file)
- T004 ‖ T005 (simulator helper and module skeleton)
- T034 ‖ anything in Phase 9

### Parallel Example: Foundational

```text
Task: "T004 Create the test helper tests/models/_kalman_sim.py with seeded simulators"
Task: "T005 Create the src/models/kalman.py skeleton (KalmanConfig, FittedKalman, warning, stub)"
```

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Phase 1 and Phase 2 (config, skeleton, simulators).
2. Phase 3: a local-level model, both targets, h = 1, conformant, and runnable in walk-forward.
3. **Stop and validate**: `pytest tests/models/test_kalman.py`, then `pytest`. This already satisfies the guideline's "Kalman for both targets".

### Incremental Delivery

1. US2: leakage proven (required by the constitution before merge).
2. US3: h ∈ {1, 5, 10} (required by CLAUDE.md for strategies).
3. US4: recovery evidence (required by Principle VII).
4. US5: local linear trend.
5. US6: innovations.
6. Polish: edge cases, coverage, timing, quickstart run.

US1–US4 are needed before merge. US5 and US6 complete the spec, and should land in the same PR
unless time forces a split.

---

## Notes

- Never call `smooth`, and never read `smoothed_*`, anywhere in `src/models/kalman.py` (FR-011). The static test enforces this.
- All hyperparameters come from `configs/models/kalman.yaml` or overrides, never literals (Principle V). Numeric tolerances in tests are allowed.
- Do not edit `src/config.py`, `src/models/__init__.py`, `src/validation/` or `configs/*.yaml` other than `configs/models/kalman.yaml` (FR-024).
- Commit after each phase checkpoint.
