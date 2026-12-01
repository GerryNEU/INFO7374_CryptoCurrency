---

description: "Task list for 003 GARCH(1,1) Forecaster"
---

# Tasks: GARCH(1,1) Forecaster

**Input**: Design documents from `specs/003-garch-forecaster/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: REQUIRED.
- Spec FR-020 asks for them, and so does Constitution Principle VII (NON-NEGOTIABLE): one test
  module per source module, recovery of known parameters, and leakage tests.
- Test tasks come before the implementation they cover and must FAIL first.
- Every test is offline except the one marked `@pytest.mark.network`.

**Organization**: tasks are grouped by user story from spec.md, in priority order:

1. US1 (P1) return forecasts
2. US2 (P1) price target
3. US3 (P1) initial-variance conventions
4. US4 (P2) multi-step horizons
5. US5 (P2) walk-forward integration

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependencies on incomplete tasks).
- **[Story]**: US1–US5 from spec.md.
- Paths are relative to the repository root.
- "data-model.md `Entity.field`" cites the canonical field rule. Tasks restate a rule only when
  they narrow it.
- `R<n>` refers to research.md.
- Almost all production code is in one file, `src/models/garch.py`. That is why
  implementation tasks are mostly sequential, and the parallelism is in the test files and
  helpers.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: unblock the worktree, add the dependencies, the config file and the test simulator.

- [X] T001 Verify that prerequisite P0 (plan.md, research R11) is in place: `git ls-files src/data
  tests/data` is non-empty, `.gitignore` anchors the cache as `/data/`, and
  `python -c "import src.models.base"` succeeds in this worktree. If any check fails, stop. P0
  ships as a separate fix PR to `main`, and this branch is rebased onto it. Do not fix it inside
  this feature.
- [X] T002 Add `arch>=7.0` and `scipy>=1.11` to `requirements.txt`, keeping the existing lines and
  order (R10). Install them into `.venv` and confirm that `import arch, scipy.stats` works.
- [X] T003 [P] Create `configs/models/garch.yaml` with exactly the keys, defaults and comments in
  `contracts/config_schema.md`. The values are those of data-model.md `GarchConfig.init_variance`,
  `GarchConfig.dist`, `GarchConfig.interval_level`, `GarchConfig.min_train_obs`,
  `GarchConfig.scale`, `GarchConfig.init_denominator_tol` and `GarchConfig.min_return_std`.
- [X] T004 [P] Create the test helper `tests/models/garch_sim.py`:
  - `simulate_garch(n, *, mu, omega, alpha, beta, nu=None, seed) -> np.ndarray` uses
    `numpy.random.default_rng(seed)` and starts at the long-run variance. When `nu` is given, it
    draws standardized Student-t innovations, `t_ν·√((ν−2)/ν)`.
  - `returns_frame(r, *, start="2015-01-01", calendar="7d", p0=100.0) -> pd.DataFrame` returns a
    frame with a `DatetimeIndex`, `log_return` and `close = p0·exp(cumsum(r))`.

  The helper is not imported by `src/` (Principle VI).

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: the module skeleton, config loading and the pure numeric helpers. Every story builds
on them.

**⚠️ CRITICAL**: no user-story work can begin until this phase is complete.

### Tests (write first; they must fail)

- [X] T005 [P] Write config tests in `tests/models/test_garch_config.py`:
  - `load_garch_config()` returns the defaults from the committed file.
  - Each data-model.md `GarchConfig.*` field rejects an out-of-domain value with `ConfigError`.
    The message names `models/garch.yaml`, the key and the allowed values or range. For
    `GarchConfig.init_variance`, it must list both `unconditional` and `guideline` (US3-3).
  - An unknown key raises `ConfigError`.
  - A missing file raises `ConfigError` saying "file not found".
  - Keyword overrides win over the file, key by key, and are validated the same way.
  - The file is read from `INFO7374_CONFIG_DIR/models/garch.yaml`. Use the `TmpConfig` fixture to
    edit it.
- [X] T006 [P] Write helper tests in `tests/models/test_garch.py`, in a section
  `# --- helpers ---`:
  - **`initial_variance`.** It returns `ω/(1−α−β)` for `unconditional` and `ω/(1−α)` for
    `guideline`, with `used_fallback=False`. It returns `(fallback, True)` when the denominator is
    below `tol`, and also when `V0` is non-finite or ≤ 0. Check both modes at `α+β = 1` and at
    `α + β = 1 − tol/2`. Assert that no `RuntimeWarning` escapes (R2, FR-007).
  - **`garch_filter`.** It reproduces a hand-computed 5-step recursion. On a `NaN` return it takes
    the expected-value step `ω + φσ²` (FR-013).
  - **`multi_step_variance`.** `h=1` gives `v_1 = s1`. For `φ < 1` it matches the closed form
    `V + φ^{k−1}(s1 − V)`. For `φ = 1` it equals `s1 + (k−1)ω`. `S_h` equals the sum of
    `v_1..v_h` (R4).

### Implementation

- [X] T007 Create `src/models/garch.py` with:
  - a module docstring;
  - `InitVarianceMode` and `Distribution` literals;
  - `GarchFitError(ValueError)` and `GarchForecastError(ValueError)`, as in `contracts/garch_api.md`;
  - the frozen dataclass `GarchConfig`, with defaults per data-model.md `GarchConfig.*`.
- [X] T008 Implement `load_garch_config(config_dir=None, **overrides)` in `src/models/garch.py`:
  - read `resolve_config_dir(config_dir) / "models" / "garch.yaml"` with `yaml.safe_load`;
  - validate every key against data-model.md `GarchConfig.init_variance`, `GarchConfig.dist`,
    `GarchConfig.interval_level`, `GarchConfig.min_train_obs`, `GarchConfig.scale`,
    `GarchConfig.init_denominator_tol` and `GarchConfig.min_return_std`;
  - reject unknown keys and a missing file with `src.data.errors.ConfigError`;
  - apply the overrides after validation (R8).

  Do not edit `src/config.py`. T005 should now pass.
- [X] T009 Implement the pure helpers in `src/models/garch.py`:
  - `initial_variance(omega, alpha, beta, *, mode, tol, fallback) -> tuple[float, bool]`, with
    the division done under `np.errstate(divide="ignore", invalid="ignore")` (R2);
  - `garch_filter(returns, mu, omega, alpha, beta, sigma2_start, resid_start) -> np.ndarray`,
    returning `s1` (R4);
  - `multi_step_variance(s1, omega, phi, h) -> tuple[np.ndarray, np.ndarray]`, returning `v_h` and
    `S_h` with the general formula `ω·Σφ^j + φ^{k−1}·s1` (R4).

  T006 should now pass.

**Checkpoint**: config loading and the numeric core are tested. The stories can now begin.

---

## Phase 3: User Story 1 - Forecast log returns with volatility and intervals (Priority: P1) 🎯 MVP

**Goal**: `GarchForecaster("log_return", h=1)` fits by MLE with `arch`, using the
`unconditional` initial variance. `predict` returns `y_pred = μ̂`, `sigma` and an interval, for
normal or Student-t innovations.

**Independent Test**: simulate a GARCH(1,1) with known parameters, fit it on 2,500 rows and
forecast the rest. The test passes when all of the following hold:
- the parameters are recovered (SC-001);
- `check_conformance` passes;
- `sigma` reacts to shocks;
- 95% coverage is between 0.92 and 0.98 (SC-002).

### Tests for User Story 1 (write first; they must fail)

- [X] T010 [P] [US1] Add a `# --- US1 ---` section to `tests/models/test_garch.py`. Parameter
  recovery: over 10 seeds, simulate n = 3,000 with `μ=5e-4`, `ω=1e-5`, `α=0.08` and `β=0.90`, and
  fit the first 2,500 rows. Assert that at least 9 of 10 seeds have `|α̂−α| ≤ 0.05`,
  `|β̂−β| ≤ 0.05` and `|α̂+β̂−0.98| ≤ 0.03` (SC-001). The checked fields are data-model.md
  `FittedGarchState.alpha`, `FittedGarchState.beta` and `FittedGarchState.persistence`.
- [X] T011 [P] [US1] In `tests/models/test_garch.py`, write the conformance, schema and output
  tests:
  - `check_conformance(GarchForecaster("log_return", 1), train, test)` passes.
  - The output has exactly the columns `y_pred`, `sigma`, `lower` and `upper` and
    `attrs == {"model": "garch", "target": "log_return", "horizon": 1}`. This covers data-model.md
    `GarchForecaster.name` and the forecast table.
  - `y_pred == μ̂`.
  - `lower < y_pred < upper` and `sigma > 0`.
  - Fitting twice gives identical output (FR-016, US1-4).
- [X] T012 [P] [US1] In `tests/models/test_garch.py`, write the volatility-dynamics and coverage
  tests:
  - Inject a 10σ return at one test row and compare with a copy where that row is small. `sigma`
    at the next row is larger in the shocked copy (US1-3).
  - On a calm stretch, `sigma` decays monotonically toward `√long_run_variance`.
  - 95% one-step coverage over at least 500 test rows of a fixed-seed simulation is in
    [0.92, 0.98] (SC-002).
- [X] T013 [P] [US1] In `tests/models/test_garch.py`, write the cross-checks against `arch`:
  - Over the training rows, `garch_filter`, run from `σ_1²` at the raw-unit `θ̂`, reproduces
    `fitted_.conditional_volatility**2` to a relative error below 1e-8.
  - The output is in raw units: `sigma` is about 1e-2 for simulated BTC-like data, not about 1,
    so the `scale` field data-model.md `GarchConfig.scale` does not leak into outputs (FR-012).
- [X] T014 [P] [US1] In `tests/models/test_garch.py`, write the Student-t tests:
  - With `dist="t"` on 10 seeded simulations with `ν = 6`, data-model.md `FittedGarchState.nu`
    lies within ±3 of 6.
  - With `dist="normal"`, `fitted_.nu is None`.
  - The interval quantile uses `t_ν⁻¹((1+level)/2)·√((ν−2)/ν)`. Check that
    `(upper−y_pred)/sigma` matches it (R6).
  - `check_conformance` passes under `dist="t"`.
- [X] T015 [P] [US1] In `tests/models/test_garch.py`, write the edge-case tests:
  - **Too few rows.** Fewer than `min_train_obs` valid returns raises `GarchFitError`, and the
    message names the counts required and available (data-model.md `GarchConfig.min_train_obs`).
  - **Constant returns.** Raise `GarchFitError` (data-model.md `GarchConfig.min_return_std`).
  - **Optimizer failure.** Monkeypatch `arch` so the result has `convergence_flag = 1`, and
    expect a `GarchFitError` that includes the message.
  - **Captured warnings.** A captured `arch` warning appears in data-model.md
    `FittedGarchState.warnings`.
  - **Missing returns.** The leading `NaN` and an interior `NaN` training return are dropped, and
    data-model.md `FittedGarchState.n_obs` counts only valid rows. `NaN` test returns produce
    finite forecasts (FR-013).
  - **Predict before fit.** It raises `NotFittedError`, and so does accessing `fitted_`.
  - **FX scale.** The EUR/USD fixture fits without a scale warning reaching the user.

### Implementation for User Story 1

- [X] T016 [US1] In `src/models/garch.py`, implement `_InitVarianceGARCH(arch.univariate.GARCH)`
  as GARCH(1,0,1), carrying `mode`, `tol` and `fallback_variance`. Override `compute_variance` so
  that:
  1. it computes `V0` with `initial_variance` at the trial `(ω, α, β)`;
  2. it sets `bc = (V0−ω)/(α+β)`, or `V0` when `α+β = 0`;
  3. it calls `super().compute_variance(parameters, resids, sigma2, bc, var_bounds)` (R1).
- [X] T017 [US1] Implement `GarchForecaster.__init__` in `src/models/garch.py`. It takes
  `(target, horizon, *, config_dir=None, **hyperparams)`, calls `super().__init__`, builds
  `self._config = load_garch_config(config_dir, **hyperparams)`, and exposes the `config`
  property. Validation errors are raised here (data-model.md `GarchForecaster.config`), and
  `hyperparams` keeps only the explicit overrides (data-model.md `GarchForecaster.hyperparams`).
  `from_config` works unchanged.
- [X] T018 [US1] Implement `GarchForecaster.fit` in `src/models/garch.py`:
  1. Select the returns: the `log_return` column if present, else `diff(log(close))` (R5). Drop
     the missing ones.
  2. Enforce `min_train_obs` and `min_return_std` with `GarchFitError` (R7).
  3. Build `ConstantMean(scale·r, volatility=_InitVarianceGARCH(...), distribution=Normal() |
     StudentsT())` with `fallback_variance = var(scale·r)`, then `fit(disp="off")`. Capture the
     warnings and raise `GarchFitError` when `convergence_flag != 0`.
  4. Back-transform the parameters to raw units (R3).
  5. Build the frozen `FittedGarchState` with every field in data-model.md `FittedGarchState`.
     That includes `long_run_variance`, `init_variance_mode`, `init_variance`, `init_fallback`
     (the guard re-evaluated at `θ̂`), `conditional_volatility` (raw units, indexed by the dates
     used), `last_sigma2`, `last_resid`, `tail_s1` and `tail_close`. The tails have length
     `horizon`. `tail_close` is forward-filled to finite and positive values and is recorded for
     both targets.
  6. Set `self._fitted = True`.

  Expose the state as the `fitted_` property, which raises `NotFittedError` before `fit`.
- [X] T019 [US1] Implement `GarchForecaster.predict` for `target="log_return"` in
  `src/models/garch.py`:
  1. `_check_fitted()`.
  2. Get the test returns the same way as in `fit`, without dropping missing ones.
  3. Compute `s1_test = garch_filter(...)`, starting from `last_sigma2` and `last_resid`.
  4. For each position `i`, the origin `o = i−h` takes `s1` from `tail_s1[o]` when `o < 0` (it
     indexes from the end) and from `s1_test[o]` otherwise.
  5. Compute `v_h` from `multi_step_variance`.
  6. Output `y_pred = μ`, `sigma = √v_h` and `lower`/`upper = μ ∓ q·sigma`. `q` comes from
     `interval_level` and `dist` via `scipy.stats` (R5, R6).
  7. Return `self._finalize_output(out, test_df)`.

  Never refit, and never read test rows after `o`. T010–T015 should now pass.

**Checkpoint**: US1 works end to end for returns. This is the MVP.

---

## Phase 4: User Story 2 - Forecast prices by rebuilding them from return forecasts (Priority: P1)

**Goal**: `GarchForecaster("price", h)` returns `y_pred = P_o·exp(hμ̂)`, with log-normal `sigma`
and bounds.

**Independent Test**: on the BTC fixture and simulated prices, check that `y_pred` equals the
origin close times `exp(hμ̂)`, that `lower < y_pred < upper`, and that `check_conformance` passes.

### Tests for User Story 2 (write first; they must fail)

- [X] T020 [P] [US2] In a `# --- US2 ---` section of `tests/models/test_garch.py`, write the
  price-target formula tests:
  - With `h=1`, `y_pred[i] == close[i−1]·exp(μ̂)`. For `i=0`, the origin is the last training
    close (US2-1).
  - `lower`/`upper == P_o·exp(hμ̂ ∓ q·√S_h)`.
  - `sigma == exp(m+S/2)·√(exp(S)−1)` (R5).
  - The forecast path is a smooth drift line: `y_pred/close.shift(h)` is constant and equals
    `exp(hμ̂)` (US2-2).
  - The intervals are wider in a high-volatility stretch than in a calm one (US2-3).
  - `check_conformance(GarchForecaster("price", 1), ...)` passes.
- [X] T021 [P] [US2] In `tests/models/test_garch.py`, write the price edge-case tests:
  - On the `cl_negative` fixture, a non-positive close at the origin falls back to the last
    positive close (data-model.md `FittedGarchState.tail_close`).
  - A frame with no positive close at or before an origin raises a `GarchForecastError` that
    names the date.
  - A frame without a `log_return` column derives returns from `close`.

### Implementation for User Story 2

- [X] T022 [US2] Extend `GarchForecaster.predict` in `src/models/garch.py` for `target="price"`:
  1. Build the origin-price vector. Use `tail_close[o]` when `o < 0`. Otherwise use the test
     closes forward-filled over finite and positive values, read at position `o`. Raise
     `GarchForecastError` naming the date when none exists.
  2. Compute `S_h` from `multi_step_variance`.
  3. Output `y_pred = P_o·exp(hμ)`, log-normal `sigma`, and `lower`/`upper` per R5.

  T020 and T021 should now pass.

**Checkpoint**: both targets work at `h = 1`.

---

## Phase 5: User Story 3 - Choose the initial variance convention (Priority: P1)

**Goal**: `init_variance: unconditional | guideline` controls `σ_1²` at `θ̂` exactly. The value
used is recorded, and the difference is documented.

**Independent Test**: fit the same series under each option. The first in-sample variance should
match the option's formula to a relative error below 1e-6, and the two options should differ.

### Tests for User Story 3 (write first; they must fail)

- [X] T023 [P] [US3] In a `# --- US3 ---` section of `tests/models/test_garch.py`, write the
  convention tests:
  - Under `unconditional`, `fitted_.conditional_volatility.iloc[0]**2 / (ω̂/(1−α̂−β̂)) − 1` is
    below 1e-6 in absolute value (US3-1, SC-004).
  - Under `guideline`, the same holds against `ω̂/(1−α̂)` (US3-2, SC-004).
  - data-model.md `FittedGarchState.init_variance_mode` and `FittedGarchState.init_variance`
    match the formula. data-model.md `FittedGarchState.init_fallback` is `False` on simulated
    data.
  - For the same series, the guideline `σ_1²` is smaller than the unconditional `σ_1²`.
  - Building without the key yields `unconditional` (US3-4).
  - `init_variance="ARCH"` raises `ConfigError` at construction (US3-3).
- [X] T024 [P] [US3] In `tests/models/test_garch.py`, write the fallback test. Monkeypatch
  `initial_variance` inside the module so it reports a fallback, or set `init_denominator_tol`
  above `1−α̂−β̂` through overrides. Then `fitted_.init_fallback is True`, and `init_variance`
  equals the sample variance of the training returns in raw units (FR-007). This covers
  data-model.md `GarchConfig.init_denominator_tol`. Also check that `long_run_variance is None`
  whenever `1−persistence < tol`.

### Implementation for User Story 3

- [X] T025 [US3] In `src/models/garch.py`, confirm and finish the wiring:
  - `init_variance` and `init_denominator_tol` from `GarchConfig` reach `_InitVarianceGARCH`.
  - `FittedGarchState.init_fallback` and `FittedGarchState.long_run_variance` follow the guard at
    `θ̂` (data-model.md `FittedGarchState.long_run_variance`).
  - `init_variance` is reported in raw units (`/scale²`).

  Add to the module docstring the explanation required by FR-019: `ω/(1−α)` is the ARCH(1)
  long-run variance, `ω/(1−α−β)` is the GARCH(1,1) long-run variance, and why `unconditional` is
  the default. T023 and T024 should now pass.

**Checkpoint**: all P1 stories are complete. The guideline formula is selectable and tested.

---

## Phase 6: User Story 4 - Multi-step forecasts for horizons 1, 5 and 10 (Priority: P2)

**Goal**: every output is correct and leakage-free for `h ∈ {1, 5, 10}`, for both targets.

**Independent Test**: run `check_conformance` (which includes the perturbation leakage test) for
2 targets × 3 horizons × 2 distributions. The multi-step variances should match `arch`'s analytic
forecast and converge toward the long-run variance.

### Tests for User Story 4 (write first; they must fail)

- [X] T026 [P] [US4] In a `# --- US4 ---` section of `tests/models/test_garch.py`, add a
  parametrised conformance test over `target ∈ {log_return, price}` × `h ∈ {1, 5, 10}` ×
  `dist ∈ {normal, t}`. `check_conformance` passes for all 12 combinations (SC-003, US4-1).
  Check that `out.attrs["horizon"] == h`.
- [X] T027 [P] [US4] In `tests/models/test_garch.py`, write the multi-step property tests:
  - At the training end, `v_k` for `k = 1..10`, computed from `fitted_.tail_s1[-1]`, matches
    `arch_result.forecast(horizon=10, method="analytic").variance / scale²` to a relative error
    below 1e-6 (R4). Expose the `arch` result through a test-only hook, or refit `arch` in the
    test.
  - From a high-volatility origin, `v_10` lies between `s1[o]` and `long_run_variance` (US4-2).
  - For the price target, the `h=10` interval from an origin is wider than the `h=1` interval
    from the same origin (US4-3).
  - The first `h` test rows use data-model.md `FittedGarchState.tail_s1` and
    `FittedGarchState.tail_close`, with lengths equal to data-model.md `GarchForecaster.horizon`.

### Implementation for User Story 4

- [X] T028 [US4] In `src/models/garch.py`, fix whatever T026 and T027 expose in the origin and
  tail indexing for `h > 1`. Typical cases are an off-by-one in `tail_s1[o]` when `o < 0`, or a
  training set shorter than `h`. In the second case, raise `GarchFitError` requiring
  `n_obs ≥ max(min_train_obs, h)`. Add the R6 note to `predict`'s docstring: the multi-step
  Student-t price interval is an approximation.

**Checkpoint**: horizons 1, 5 and 10 are verified leakage-free.

---

## Phase 7: User Story 5 - Run GARCH through walk-forward validation (Priority: P2)

**Goal**: `walk_forward` and `compare_models` from feature 002 run GARCH unchanged, on crypto and
FX data, for both targets.

**Independent Test**: on the BTC and EUR/USD fixtures, run walk-forward and comparison for both
targets. Every fold should have finite forecasts, and the leakage check should pass.

### Tests for User Story 5 (write first; they must fail, then pass with no validation-code changes)

- [X] T029 [P] [US5] Create `tests/models/test_garch_walk_forward.py`:
  - Load the `btc_7d` and `eurusd_weekday` fixtures through `load_series` with the `FakeFetcher`.
  - Run `walk_forward(GarchForecaster.from_config(target), df, asset=...)` for both targets, with
    the fold settings shrunk through `TmpConfig` if needed so each test stays under about 10 s.
  - Every fold reports metrics, and there are no missing forecasts (SC-005, US5-1, US5-2).
  - `compare_models([GarchForecaster.from_config("price")], df, asset="EURUSD=X")` includes the
    naive baseline.
  - `check_walk_forward_leakage` passes for GARCH.
- [X] T030 [P] [US5] In `tests/models/test_garch_walk_forward.py`, add one
  `@pytest.mark.network` smoke test. It runs GARCH on real BTC-USD data through `load_series` in
  `dev` mode, and asserts that the run completes and `fitted_.persistence < 1`.

### Implementation for User Story 5

- [X] T031 [US5] Make T029 pass by changing only `src/models/garch.py` if anything is needed, for
  example `deepcopy` safety of `GarchForecaster` or fit-error messages. If a change seems to be
  needed in `src/validation/`, stop and record it as a finding instead. FR-018 requires that code
  to be unchanged.

**Checkpoint**: all stories are complete.

---

## Phase 8: Polish & Cross-Cutting Concerns

- [X] T032 [P] Finish the documentation in `src/models/garch.py`:
  - class and method docstrings for `GarchForecaster`, `fit`, `predict` and `fitted_`;
  - why the price forecast is a drift line, and why GARCH's value is in `sigma` and the intervals
    (FR-019);
  - the units and the `scale` convention.
- [X] T033 [P] Timing check. Add a test in `tests/models/test_garch.py` asserting that fit plus
  predict on about 2,000 simulated rows takes under 5 s (SC-006). Then run
  `pytest tests/models/test_garch.py tests/models/test_garch_config.py
  tests/models/test_garch_walk_forward.py --durations=10`, confirm that the total is under 60 s
  (SC-007), and trim the seed counts or sizes only if needed.
- [X] T034 Run `pytest -q`, the full offline suite, and `pytest --cov=src/models/garch.py`. Both
  must pass, and `src/models/garch.py` should be at or above 90% coverage. Then walk through
  `specs/003-garch-forecaster/quickstart.md` sections 1–4 and confirm each expected outcome.
- [X] T035 Update `CLAUDE.md`: set the Roadmap row 003 Status to "Done", and change nothing else
  in that file.

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)**: T001 gates everything. T002–T004 follow T001, and T003 and T004 can run in
  parallel.
- **Foundational (Phase 2)**: depends on Setup. It blocks all stories.
- **US1 (Phase 3)**: depends on Phase 2. It is the MVP.
- **US2 (Phase 4)**: depends on US1, because it reuses `fit` and the return-target `predict` path.
- **US3 (Phase 5)**: depends on US1 (`_InitVarianceGARCH` and `fit`). It is independent of US2,
  so US2 and US3 can run in either order.
- **US4 (Phase 6)**: depends on US1 and US2, because it tests both targets at `h > 1`.
- **US5 (Phase 7)**: depends on US1 and US2 (both targets). It needs feature 002's
  `src/validation/`, which is already merged.
- **Polish (Phase 8)**: depends on all stories.

### Within each story

The tests are written and fail first. Then the implementation tasks run in order, because they
are all in `src/models/garch.py`. Last, the checkpoint: the story's tests pass and the rest of the
suite stays green.

### Parallel opportunities

- Phase 1: T003 ∥ T004.
- Phase 2: T005 ∥ T006, which are in different test files.
- In each story, every test task marked [P] can be drafted in parallel. They are separate
  sections, so merge them with care when they share `tests/models/test_garch.py`.
- US2 ∥ US3 once US1 is done, for test writing. Their implementations both touch
  `src/models/garch.py`, so serialise those edits.
- T029 ∥ T030. T032 ∥ T033.

## Parallel Example: User Story 1

```text
# Draft all US1 tests together (they all fail until T016–T019 land):
T010 recovery over 10 seeds                tests/models/test_garch.py  (# --- US1 --- recovery)
T011 conformance + schema + determinism    tests/models/test_garch.py  (# --- US1 --- contract)
T012 volatility dynamics + coverage        tests/models/test_garch.py  (# --- US1 --- dynamics)
T013 cross-check vs arch + raw units       tests/models/test_garch.py  (# --- US1 --- arch)
T014 Student-t                             tests/models/test_garch.py  (# --- US1 --- dist)
T015 edge cases                            tests/models/test_garch.py  (# --- US1 --- edges)
# Then implement sequentially: T016 → T017 → T018 → T019
```

## Implementation Strategy

### MVP first (US1 only)

1. Phase 1, with T001 confirming the P0 fix is present.
2. Phase 2.
3. Phase 3, which gives a working return-target GARCH with `sigma` and intervals.
4. **Stop and validate**: run quickstart §2. This already shows the model's main value,
   volatility forecasting.

### Incremental delivery

1. US1, the MVP, for return forecasts.
2. US2: price target. Together with US1, the guideline's "both targets" requirement is met.
3. US3: the guideline initial-variance option and the report explanation. All P1 stories are
   then done, which is enough for the guideline grade.
4. US4: horizons 5 and 10, which strategies 007 and later need.
5. US5: walk-forward proof, then Polish.

Each increment leaves `pytest -q` green and `main` runnable.
