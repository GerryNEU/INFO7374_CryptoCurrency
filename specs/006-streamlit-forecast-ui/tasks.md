---

description: "Task list for feature 006: Streamlit Forecast UI"
---

# Tasks: Streamlit Forecast UI

**Input**: Design documents from `specs/006-streamlit-forecast-ui/`

**Prerequisites**: plan.md and spec.md (required); research.md, data-model.md, contracts/ and
quickstart.md.

**Tests**: Required. Constitution Principle VII makes tests mandatory for every new `src/` module,
with dedicated leakage tests for anything that splits data by time. All tests run offline with
`FakeFetcher` from `tests/conftest.py`; RNN/LSTM tests pass tiny overrides through
`registry.build(..., **overrides)` (for example `hidden_size=4, n_layers=1, max_epochs=3,
patience=2`) and never edit `configs/models/*.yaml`. Production-config tests are marked
`@pytest.mark.slow`.

**Organization**: Tasks are grouped by user story so each story can be implemented and tested on
its own.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Every task names its exact file paths

## Path Conventions

Single project: `src/`, `tests/` and `configs/` at the repository root (plan.md → Project
Structure).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: dependencies, configuration, the USD/CNY asset and the matching constitution amendment.

- [X] T001 Add `streamlit>=1.40` and `plotly>=5.20` to `requirements.txt` (after `torch`, before `pytest`), install with `uv pip install -r requirements.txt`, and check `python -c "import streamlit, plotly"` (research R0).
- [X] T002 [P] Create `configs/app.yaml` exactly as in contracts/config_schema.md (research R4, R9).
- [X] T003 [P] Add `CNY=X` (USD/CNY, fx, weekday, no volume, no aliases) to `configs/assets.yaml` and change its header comment to "exactly 11"; set `N_ASSETS = 11` in `src/config.py`; in `tests/test_config.py` expect 11 assets; in `tests/data/test_assets.py` remove `CNY=X` from the "bad" parametrize list, add another unknown ticker (for example `XAU=X`), and add a test that `resolve_asset("CNY=X")` returns the fx/weekday asset (research R13).
- [X] T004 [P] Update the asset count note in `specs/001-data-layer-model-interface/contracts/config_schema.md` ("Exactly 10 assets" → 11, with a pointer to spec 006) and add USD/CNY `CNY=X` to the asset table in `CLAUDE.md`, replacing the "will be added in feature 006" decision with "added in feature 006".
- [X] T005 [P] Amend `.specify/memory/constitution.md` to v2.0.1 (PATCH): Principle I names the universe as "BTC-USD, GC=F, CL=F, the seven major FX pairs and USD/CNY (CNY=X)"; add a Sync Impact Report comment at the top; set Last Amended to the implementation date (plan.md → post-design re-check). Done in the same commit as T003 so the constitution and `configs/assets.yaml` never disagree.
- [X] T006 [P] Create the packages `src/app/__init__.py` and `tests/app/__init__.py` (empty docstring modules).

**Checkpoint**: `pytest` is green with 11 assets; `import streamlit, plotly` works.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: the registry, the progress hook, app settings and error mapping. Every user story
depends on these.

**⚠️ CRITICAL**: no user-story work starts until this phase is complete.

### Tests (write first, see them fail)

- [X] T007 [P] Write `tests/models/test_registry.py` (contracts/registry.md): `REGISTRY` keys are `garch, kalman, rnn, lstm, naive` in that order; `REGISTRY[k].cls.name == k` (data-model.md ModelSpec.key, ModelSpec.cls); every `ModelSpec.label` is non-empty and unique; `selectable()` returns the four guideline models and excludes `naive` (ModelSpec.user_selectable); `build(k, target, 1)` returns an unfitted `BaseForecaster` with the right target and horizon for both targets (ModelSpec.targets); `build` passes overrides through (tiny RNN); unknown key → `KeyError` listing known keys; unsupported target → `ValueError`; `REGISTRY` is read-only; `model_config("naive") == {}` and `model_config("lstm")` contains the YAML hyperparameters.
- [X] T008 [P] Write `tests/validation/test_progress.py` (contracts/validation_progress.md): `walk_forward(..., on_fold=cb)` calls `cb` once per fold with `done` 1..n and `total == n` (data-model.md FoldProgress.done, FoldProgress.total, FoldProgress.fold, FoldProgress.label); `compare_models` reports `total = n_folds × (models + 1)` and the baseline runs last; records, aggregates and fold metrics are identical with and without `on_fold` (assert_frame_equal); an exception raised in `cb` propagates and no result is returned.
- [X] T009 [P] Write `tests/app/test_settings.py`: loading the real `configs/app.yaml` (copied into the temp config by the autouse fixture) gives the documented defaults; each rule in data-model.md AppSettings is enforced with a `ConfigError` naming `app.yaml` and the key — AppSettings.default_asset (unknown ticker), AppSettings.default_years (< 1), AppSettings.allowed_horizons (empty, value < 1, missing the experiment horizon), AppSettings.default_scheme (unknown), AppSettings.quick_split.test_fraction (0 and 1), AppSettings.quick_split.min_test_rows (< max horizon), AppSettings.quick_split.min_train_rows (< 1), AppSettings.slow_models (unknown registry key); unknown and missing keys rejected; `default_dates()` returns (cutoff − 1 day − N years, cutoff − 1 day) in dev mode and ends today in `final_eval` mode.
- [X] T010 [P] Write `tests/app/test_errors.py`: `to_user_error` maps `HoldoutViolationError`/`FoldConfigError` → `input`, `DataUnavailableError` → `data`, `WalkForwardError` → `fit`, `ConfigError` → `config` (data-model.md UserFacingError.step); an unexpected `RuntimeError` becomes a generic message for the given step; `UserFacingError.message` never contains "Traceback"; a `UserFacingError` passed in is returned unchanged.

### Implementation

- [X] T011 [P] Implement `src/models/registry.py` per contracts/registry.md and data-model.md ModelSpec (ModelSpec.key, ModelSpec.label, ModelSpec.cls, ModelSpec.targets, ModelSpec.user_selectable): frozen `ModelSpec`, `REGISTRY` as a `MappingProxyType`, `BASELINE_KEY`, `selectable()`, `get()`, `build()`, `model_config()` (loads the model's resolved config via its existing loader, for example `load_garch_config`, `load_kalman_config`, `load_recurrent_config`, and returns it as a plain dict). Makes T007 pass.
- [X] T012 Add `FoldProgress` (data-model.md FoldProgress.label, FoldProgress.fold, FoldProgress.done, FoldProgress.total) and the `OnFold` alias to `src/validation/results.py`; add the keyword-only `on_fold=None` parameter to `walk_forward` in `src/validation/runner.py` (call after each fold's records are built) and to `compare_models` in `src/validation/compare.py` (wrap the callback so `done`/`total` count across all models, baseline last); export both names from `src/validation/__init__.py`. Makes T008 pass; the whole existing validation suite must stay green.
- [X] T013 [P] Implement `src/app/settings.py` (contracts/app_service.md → settings): frozen `AppSettings` with nested quick-split fields, `load_app_settings(config_dir=None)` via `src.config.resolve_config_dir`, validation of each field per data-model.md AppSettings.default_asset, AppSettings.default_years, AppSettings.allowed_horizons, AppSettings.default_scheme, AppSettings.quick_split.test_fraction, AppSettings.quick_split.min_test_rows, AppSettings.quick_split.min_train_rows and AppSettings.slow_models, and `default_dates()`. Makes T009 pass.
- [X] T014 [P] Implement `src/app/errors.py` (contracts/app_service.md → errors, research R10): `UserFacingError(step, message, hint)` (data-model.md UserFacingError.step, UserFacingError.message, UserFacingError.hint) and `to_user_error(exc, *, step)`, logging the original traceback with `logging.getLogger(__name__).exception`. Makes T010 pass.

**Checkpoint**: registry, progress hook, settings and errors are tested; existing suite green.

---

## Phase 3: User Story 1 - Run one forecast and see how it did (Priority: P1) 🎯 MVP

**Goal**: pick asset, dates, model, target, horizon and scheme, press Run, and see the scored
out-of-sample chart with intervals, the metrics and the unscored forward forecast; Stop works;
identical requests are reused within the session.

**Independent Test**: with `FakeFetcher`, run BTC-USD / Kalman / log return / h = 1 / walk-forward
through `service.run` and through `AppTest`; a chart, a metrics table and a forward-forecast box
appear, and no traceback is shown.

### Tests for User Story 1 (write first, see them fail)

- [X] T015 [US1] Write validation tests in `tests/app/test_service.py` (FR-008, research R9), each returning `ValidationIssue`s with the right `field` (data-model.md ValidationIssue.field, ValidationIssue.message) and making no fetcher call: start ≥ end (data-model.md RunRequest.start, RunRequest.end) → `dates`; start on/after the cutoff → `start`; end on/after the cutoff alone is valid; non-selectable model `naive` or unknown model → `model` (RunRequest.model); horizon outside `allowed_horizons` → `horizon` (RunRequest.horizon); unknown scheme → `scheme` (RunRequest.scheme); a 7d range and a weekday range just below the walk-forward minimum and just below the quick minimum are rejected with the needed and estimated row counts in the message; a valid request returns `[]`; `RunRequest` is hashable and an alias ticker (`JPY=X`) is resolved to the canonical ticker (RunRequest.ticker).
- [X] T016 [US1] Write scoring tests in `tests/app/test_service.py`: `plan_summary` for `quick_split` has exactly one fold with `len(purge) ≥ h`, a test window ending at the last row and test size `max(ceil(test_fraction · n), min_test_rows)` (research R4); for `walk_forward` it equals `make_folds(df.index, make_fold_spec(h))`; `run_scored` returns `ScoredForecast.records` with columns `fold, y_true, y_pred, baseline_pred, scored` plus `sigma, lower, upper` for interval models, and `baseline_pred` on exactly the model's test dates (data-model.md ScoredForecast.records, FR-012a); `ScoredForecast.metrics` has rows `model` and `naive` and omits MAPE for the log-return target (data-model.md ScoredForecast.metrics); `on_fold` is forwarded (counter reaches total).
- [X] T017 [US1] Write forward-forecast tests in `tests/app/test_service.py` (FR-013, research R6): for every registry model (tiny RNN/LSTM), both targets and h ∈ {1, 5}, `run_forward` returns a finite `y_pred` (data-model.md ForwardForecast.y_pred), `sigma/lower/upper` for interval models (ForwardForecast.sigma, ForwardForecast.lower, ForwardForecast.upper), `origin_date == fit_end == df.index[-1]` and `fit_start == df.index[0]` (ForwardForecast.origin_date, ForwardForecast.fit_start, ForwardForecast.fit_end); `target_date` is `h` calendar days later on the 7d calendar and `h` business days later on the weekday calendar, Friday + 1 → Monday (ForwardForecast.target_date); `calendar_note` is set only for weekday calendars (ForwardForecast.calendar_note).
- [X] T018 [US1] Write leakage and holdout tests in `tests/app/test_service.py` (Principle II/VII, SC-006): (a) an end date on/after the cutoff gives `quality.truncated_by_holdout` and no date ≥ cutoff in `records`, the forward origin or anything else in the result; (b) start on/after the cutoff raises `UserFacingError(step="input")` with no fetcher call; (c) `holdout.mode: final_eval` (set via `tmp_config_dir.set`) makes `run` raise `UserFacingError(step="config")` before any fetch (research R8); (d) perturbing the frame's rows after a fold's training window does not change that fold's fitted forecasts for the rows before the perturbation (run `run_scored` on `df` and on `df` with the last 30 rows multiplied by 5; forecasts for dates before the perturbed block are equal); (e) for the quick plan the last training date is at least `h` rows before the first test date.
- [X] T019 [US1] Write run-level tests in `tests/app/test_service.py`: `run` on the same request twice returns equal records, metrics and forward values (SC-004); any model failure (monkeypatch the Kalman `fit` to raise) surfaces as `UserFacingError(step="fit")` naming the model, and an unexpected error in `run_forward` as `step="forecast"` (FR-023); captured model warnings (force a `KalmanConvergenceWarning`) appear in `RunResult.notes` (data-model.md RunResult.notes); a fetcher that raises `DataUnavailableError` (and one that returns an empty frame) makes `run` raise `UserFacingError(step="data")` with a "data unavailable" message (spec Edge Cases, FR-023); `store_run(results, req, run_fn)` stores and returns the result on success, and when `run_fn` raises partway (an `on_fold` callback raising a stop exception after two folds, a `UserFacingError`, or a `BaseException` subclass) leaves `results` exactly as before and re-raises, so no partial result exists (FR-015b).
- [X] T020 [P] [US1] Write `tests/app/test_sweep.py` (SC-001): parametrize over all 11 assets × 4 selectable models × 2 targets with the quick scheme, h = 1, a five-year range ending the day before the cutoff, `FakeFetcher` data and tiny RNN/LSTM overrides; each case returns a `RunResult` with finite forecasts or raises `UserFacingError`, never another exception. Add a `@pytest.mark.slow` variant with production configs.
- [X] T021 [P] [US1] Write `tests/app/test_streamlit_app.py` with `streamlit.testing.v1.AppTest.from_file("src/app/streamlit_app.py")`, monkeypatching the page's fetcher factory to return a `FakeFetcher` and patching the registry overrides to tiny RNN/LSTM settings: the page loads without exceptions and the asset select lists 11 options including "USD/CNY (CNY=X)"; defaults match `default_dates()`; start after end disables Run and shows the message under the dates; clicking Run with BTC-USD / Kalman shows a Plotly chart, a metrics dataframe and the forward-forecast box; a second identical Run makes no new fit (spy on `service.run_scored` call count, FR-014a); switching only the target (and, separately, only the model) and pressing Run again adds no new `FakeFetcher` call (SC-003, FR-014); a forced fit failure shows `st.error` text starting with "fit:" and the page has no exception element (FR-023); `final_eval` mode shows the blocking notice and Run is disabled.

### Implementation for User Story 1

- [X] T022 [US1] Implement `RunRequest` (data-model.md RunRequest.ticker, RunRequest.start, RunRequest.end, RunRequest.model, RunRequest.target, RunRequest.horizon, RunRequest.scheme), `ValidationIssue` (data-model.md ValidationIssue.field, ValidationIssue.message), `ensure_dev_mode()` and `validate_request()` in `src/app/service.py` (contracts/app_service.md; research R8, R9). Row estimate: calendar days (7d) or `numpy.busday_count` (weekday) from start to min(end, cutoff − 1 day) inclusive; walk-forward minimum from `make_fold_spec(h)` (`train_size + purge_gap + min_last_test`); quick minimum `min_train_rows + max(h, purge) + min_test_rows`. Makes T015 pass.
- [X] T023 [US1] Implement `load_data()` and `plan_summary()` in `src/app/service.py`: `load_data` calls `load_series(ticker, start, end, fetcher=...)` and maps errors through `to_user_error(step="data")`; `plan_summary` builds the walk-forward plan from `make_fold_spec(h)` or the one-fold quick plan from the overrides in research R4, mapping `FoldConfigError` to `step="input"` with the needed row count.
- [X] T024 [US1] Implement `ScoredForecast` (data-model.md ScoredForecast.records, ScoredForecast.metrics, ScoredForecast.plan) and `run_scored()` in `src/app/service.py`: build the model with `registry.build(req.model, req.target, req.horizon, **model_overrides)`, call `compare_models({req.model: model}, df, asset=req.ticker, on_fold=on_fold, **fold_overrides)` (quick overrides from research R4, none for walk-forward), take the model's `records`, join the baseline's `y_pred` as `baseline_pred` on the same dates, and build the metrics table from `ComparisonResult.table` (rows renamed to `model` and `naive`; MAPE dropped for log return). Makes T016 pass.
- [X] T025 [US1] Implement `ForwardForecast` (data-model.md ForwardForecast.origin_date, ForwardForecast.target_date, ForwardForecast.y_pred, ForwardForecast.sigma, ForwardForecast.lower, ForwardForecast.upper, ForwardForecast.fit_start, ForwardForecast.fit_end, ForwardForecast.calendar_note) and `run_forward()` in `src/app/service.py` (research R6): seed with `set_seed(experiment.seed)`, fit a fresh registry model on all of `df`, build `h` placeholder rows with every column of `df` set to NaN on the next `h` dates of the asset's calendar (`pd.date_range(freq="D")` for 7d, `pd.bdate_range` for weekday), predict, keep the last row; raise `UserFacingError(step="forecast")` if `y_pred` is not finite. Makes T017 pass.
- [X] T026 [US1] Implement `RunResult` (data-model.md RunResult.request, RunResult.scored, RunResult.forward, RunResult.quality, RunResult.notes; `RunResult.report` stays a minimal dict until T032) and `run()` in `src/app/service.py`: `ensure_dev_mode` → `validate_request` (issues → `UserFacingError(step="input")`) → `load_data` → `run_scored` → `run_forward`, with `warnings.catch_warnings(record=True)` collecting model warnings into `notes`, and every other exception converted by `to_user_error` with the current step. Also add `store_run(results: MutableMapping[RunRequest, RunResult], req, run_fn) -> RunResult`, which calls `run_fn()` and writes `results[req]` only after it returns (FR-015b). Makes T018 and T019 pass; then make T020 pass.
- [X] T027 [US1] Implement the page inputs and run flow in `src/app/streamlit_app.py` per contracts/ui.md: `st.set_page_config`; sidebar widgets with defaults from `load_app_settings()`/`default_dates()` and labels from `registry.selectable()` and `configs/assets.yaml`; validation issues rendered under their inputs and Run disabled while any exist (FR-008); a module-level `get_fetcher()` factory (patched in tests) and `@st.cache_data` `load_data` wrapper (research R7); a final-eval blocking notice; before a walk-forward run, the fold count from `plan_summary` and, for `AppSettings.slow_models`, the duration warning (FR-015a); on Run, look up `st.session_state["results"]` by `RunRequest` and reuse a hit (FR-014a), otherwise set `running`, show a Stop button and `st.progress` updated by the `on_fold` callback ("fold d / t (label)"), call `service.run` through `service.store_run(st.session_state["results"], req, ...)` so the result is stored only after it returns (FR-015, FR-015b); a Stop click reruns the script, and the page then shows "Run stopped — no results were saved" above the previous result; `UserFacingError` shown as `st.error(f"{step}: {message}")` plus hint, never `st.exception` (FR-023).
- [X] T028 [US1] Implement the result rendering in `src/app/streamlit_app.py` per contracts/ui.md items 1–4: header line; Plotly scored chart with actual, forecast, shaded `lower..upper` band when present and an optional dashed naive line (FR-017, FR-018); metrics dataframe (FR-019); a separate "Forecast past the end date (unscored)" box with target date, value, interval and a small chart of the last 60 actuals plus the forward point with error bars (FR-013); a "results are for the previous selections" caption when inputs changed after the last run. Makes T021 pass.

**Checkpoint**: US1 is usable end to end (MVP). `pytest tests/app tests/models/test_registry.py tests/validation/test_progress.py` is green.

---

## Phase 4: User Story 2 - Trust the result: baseline and report metadata (Priority: P2)

**Goal**: baseline comparison with ratios, a complete report block, and CSV/JSON downloads.

**Independent Test**: run any model with `FakeFetcher`; the metrics table has a naive row and ratio
columns; the report dict has every RunReport key with values matching the request; the CSV has a
`kind=forward` row and the JSON has `report, metrics, data_quality, notes`.

### Tests for User Story 2 (write first, see them fail)

- [X] T029 [P] [US2] Write `tests/app/test_report.py` for `build_report` (FR-020, SC-005): the returned dict contains every key in data-model.md RunReport (RunReport.asset, RunReport.asset_name, RunReport.asset_class, RunReport.calendar, RunReport.model, RunReport.model_label, RunReport.model_config, RunReport.target, RunReport.horizon, RunReport.requested_start, RunReport.requested_end, RunReport.actual_start, RunReport.actual_end, RunReport.n_rows, RunReport.truncated_by_holdout, RunReport.scheme, RunReport.fold_spec, RunReport.n_folds, RunReport.dropped_last, RunReport.seed, RunReport.evaluation_mode, RunReport.price_source, RunReport.forward, RunReport.code_version, RunReport.generated_at); values match the request and `QualityReport`; `evaluation_mode == "development"`; `scheme == "quick_split"` with `n_folds == 1` for the quick scheme; `code_version` falls back to `"unknown"` when git is unavailable (monkeypatch `subprocess.run` to raise); re-running `service.run` with values read back from the report JSON reproduces the same metrics (SC-005).
- [X] T030 [US2] Add export tests to `tests/app/test_report.py` (FR-021, research R12): `forecasts_csv` parses back with columns `date, kind, fold, y_true, y_pred, sigma, lower, upper, baseline_pred`, one `scored` row per test date and exactly one `forward` row with empty `y_true`, `fold` and `baseline_pred`; models without intervals leave `sigma/lower/upper` empty; `report_json` is valid UTF-8 JSON with top-level keys `report, metrics, data_quality, notes` and dates as ISO strings.
- [X] T031 [P] [US2] Add metrics-table tests to `tests/app/test_service.py`: `ScoredForecast.metrics` (data-model.md ScoredForecast.metrics) has `rmse_ratio` and `mae_ratio` equal to 1.0 on the `naive` row and equal to model/naive on the `model` row; `n_test` is equal for both rows (same periods, FR-012a, FR-019).

### Implementation for User Story 2

- [X] T032 [US2] Implement `build_report()` in `src/app/report.py` producing these keys of data-model.md RunReport (research R11), each from the stated source: RunReport.asset, RunReport.asset_name, RunReport.asset_class, RunReport.calendar from the request and `configs/assets.yaml`; RunReport.model, RunReport.model_label, RunReport.model_config from the registry (`ModelSpec.label`, `registry.model_config`); RunReport.target, RunReport.horizon, RunReport.requested_start, RunReport.requested_end from the `RunRequest`; RunReport.actual_start, RunReport.actual_end, RunReport.n_rows, RunReport.truncated_by_holdout from the `QualityReport`; RunReport.scheme from the request; RunReport.fold_spec, RunReport.n_folds, RunReport.dropped_last, RunReport.seed from the comparison's `RunDescription`; RunReport.evaluation_mode fixed to `"development"`; RunReport.price_source fixed to `"corrected"`; RunReport.forward from the `ForwardForecast` (fit range, origin and target dates, calendar note); RunReport.code_version from `git rev-parse --short HEAD` with a fallback to `"unknown"`; RunReport.generated_at as an ISO timestamp. Wire it into `service.run` so `RunResult.report` (data-model.md RunResult.report) is the full report. Makes T029 pass.
- [X] T033 [US2] Implement `forecasts_csv()` and `report_json()` in `src/app/report.py` per contracts/app_service.md and research R12. Makes T030 pass.
- [X] T034 [US2] Make sure `run_scored` in `src/app/service.py` keeps `rmse_ratio`, `mae_ratio` and `n_test` from `ComparisonResult.table` for both rows. Makes T031 pass.
- [X] T035 [US2] Add the report expander (open by default, every RunReport field, including the forward fit range and target date) and the two `st.download_button`s ("Forecasts (CSV)", "Report (JSON)") to `src/app/streamlit_app.py` (contracts/ui.md items 3, 5, 6); add AppTest checks to `tests/app/test_streamlit_app.py` that the expander and both buttons render after a run and that the metrics table shows the ratio columns.

**Checkpoint**: US1 and US2 both work; every displayed result carries its report.

---

## Phase 5: User Story 3 - Understand the data behind the forecast (Priority: P3)

**Goal**: show data-quality notes and the holdout-truncation notice.

**Independent Test**: load a fixture series with a known reversing spike and an end date after the
cutoff; the data panel lists the corrected date and rule, and the page says the data were cut at
the day before the cutoff.

### Tests for User Story 3 (write first, see them fail)

- [X] T036 [P] [US3] Add `data_quality` tests to `tests/app/test_report.py`: for a `FakeFetcher` frame with an injected one-day reversing spike (as in `tests/data/test_cleaning.py`), the JSON `data_quality` lists `n_rows`, each corrected spike with date and rule, dropped rows and `truncated_by_holdout`; for an end date after the cutoff, `truncated_by_holdout` is true and `actual_end` is the last trading day before the cutoff.
- [X] T037 [P] [US3] Add AppTest checks to `tests/app/test_streamlit_app.py`: with an end date after the cutoff the page shows the "data were cut at <cutoff − 1 day>" notice and the actual last date; the data-quality expander lists the corrected spike; the notes section lists a forced model warning.

### Implementation for User Story 3

- [X] T038 [US3] Add a `data_quality(quality)` helper to `src/app/report.py` (rows used, corrected, dropped, jumps, truncation, actual range) and include it in `report_json`. Makes T036 pass.
- [X] T039 [US3] Add the data-quality expander, the holdout-truncation `st.info` notice and the notes list to `src/app/streamlit_app.py` (contracts/ui.md items 7–8, FR-022). Makes T037 pass.

**Checkpoint**: all three user stories work independently.

---

## Phase 6: Polish & Cross-Cutting Concerns

- [ ] T040 [P] Update `CLAUDE.md`: roadmap row 006 status, the `streamlit run src/app/streamlit_app.py` command (unchanged path, confirm), a short "App layer" bullet under Architecture Conventions describing `src/models/registry.py`, `src/app/service.py` and the `on_fold` hook, and `pytest tests/app` under Common Commands.
- [ ] T041 Run the full offline suite (`pytest`) and the slow sweep (`pytest -m slow tests/app`); fix any failures. Both must be green before merging.
- [ ] T042 Walk through `specs/006-streamlit-forecast-ui/quickstart.md` section 3 against live data with `streamlit run src/app/streamlit_app.py` and record any deviations in the quickstart or as follow-up issues.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies. T001 must finish before any task that imports Streamlit (T021, T027, T028, T035, T037, T039).
- **Foundational (Phase 2)**: depends on Setup (T002 for T009/T013, T003 for T020, T006 for all `src/app` and `tests/app` files). Blocks every user story.
- **US1 (Phase 3)**: depends on Phase 2.
- **US2 (Phase 4)**: depends on Phase 2 and on T024/T026 (service run produces the inputs of the report); its page task T035 depends on T027/T028.
- **US3 (Phase 5)**: depends on Phase 2 and T026; T038 depends on T033 (`report_json` exists); T039 depends on T028.
- **Polish (Phase 6)**: after the stories you intend to ship.

### Within each phase

- Tests are written first and must fail before the matching implementation task.
- In `src/app/service.py`: T022 → T023 → T024 → T025 → T026 (same file, in order).
- In `src/app/streamlit_app.py`: T027 → T028 → T035 → T039 (same file, in order).
- In `src/app/report.py`: T032 → T033 → T038.
- T012 touches three files in `src/validation/` and must finish before T024.

### Parallel Opportunities

- Setup: T002, T003, T004, T005 and T006 in parallel after (or alongside) T001; commit T005 together with T003.
- Foundational tests T007–T010 in parallel; then implementations T011, T013, T014 in parallel with T012.
- US1: T020 and T021 run in parallel with each other and with the T015 → T019 sequence (those five share `tests/app/test_service.py`, so they are written in order).
- US2: T029 → T030 (same file) in parallel with T031; T032/T033 (report.py) can run alongside T034 (service.py).
- US3 tests T036/T037 in parallel.

### Parallel Example: User Story 1

```text
# After Phase 2, launch the US1 test files together:
Task: "T020 SC-001 sweep in tests/app/test_sweep.py"
Task: "T021 AppTest smoke tests in tests/app/test_streamlit_app.py"
Task: "T015–T019 service tests in tests/app/test_service.py"

# Then implement the service in order (one file), and the page after it:
Task: "T022 → T026 in src/app/service.py"
Task: "T027 → T028 in src/app/streamlit_app.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Phase 1 (Setup) and Phase 2 (Foundational).
2. Phase 3 (US1): the guideline-required page — asset, dates, model, target, Run, chart, metrics,
   forward forecast.
3. **Stop and validate**: `pytest tests/app -q` green; manual quickstart steps 1–10.
4. This already satisfies the guideline's UI requirement.

### Incremental Delivery

1. Setup + Foundational → registry and progress hook usable by 007/008 too.
2. US1 → MVP demo.
3. US2 → report block and downloads (constitution reporting rules fully visible in the UI).
4. US3 → data-quality panel.
5. Polish → CLAUDE.md, full suite + slow sweep, live walk-through (the constitution PATCH already landed in Setup).

---

## Notes

- `[P]` = different files and no dependency on an unfinished task.
- Never lower production values in `configs/models/*.yaml` to speed up tests; pass overrides.
- Never call the network in tests; any live test is `@pytest.mark.network`.
- Commit after each task or logical group; keep `main` runnable when merging.
