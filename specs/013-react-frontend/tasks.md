---

description: "Task list for feature 013: trading-terminal web front end (React + FastAPI)"
---

# Tasks: Trading-Terminal Web Front End

**Input**: Design documents from `specs/013-react-frontend/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/ (http_api.md, views.md,
ui.md, config_schema.md), quickstart.md

**Tests**: Included. Constitution VII requires tests for every `src/` module, and v2.2.0 requires the
`web/` typecheck, build and test scripts to pass. Python tests stay offline: they use `FakeFetcher`
and the temporary config from `tests/conftest.py`, and the `TINY` neural-net overrides and
`make_request` helper from `tests/app/conftest.py`. Front-end tests mock the API with MSW and use
fixtures exported from real view models (T043).

**Organization**: tasks are grouped by user story (US1–US4 from spec.md), so each story can be built,
tested and demoed on its own.

**Phase numbering**: plan.md's delivery phases 0–4 map to tasks.md Phases 1–2 (plan phase 0),
3 (plan 1), 4 (plan 2), 5 (plan 3) and 6 (plan 4); Phase 7 is wrap-up.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: US1 / US2 / US3 / US4 from spec.md

---

## Phase 1: Setup

**Purpose**: dependencies, configuration and empty packages.

- [X] T001 Add `fastapi`, `uvicorn[standard]` and `httpx` to `requirements.txt` (research.md R5) and install them into `.venv`
- [X] T002 Add the `api` block to `configs/app.yaml` exactly as in contracts/config_schema.md
- [X] T003 [P] Create the `src/api/` package skeleton: `src/api/__init__.py`, `src/api/__main__.py`, `src/api/main.py`, `src/api/schemas.py`, `src/api/state.py`, `src/api/jobs.py`, `src/api/routes/__init__.py` (empty modules with docstrings naming spec 013)
- [X] T004 [P] Scaffold `web/` with Vite + React 19 + TypeScript (strict): `web/package.json` (scripts `dev`, `build`, `preview`, `typecheck`, `lint`, `test`, `e2e`, `gen:api`), `web/tsconfig.json`, `web/vite.config.ts` (dev proxy `/api` → `http://127.0.0.1:8000`), `web/index.html`, `web/src/main.tsx`; commit `web/package-lock.json`
- [X] T005 [P] Install and configure the UI stack in `web/`: Tailwind CSS v4 (`web/src/index.css`), shadcn/ui (`web/components.json`, `web/src/components/ui/`), Radix, lucide-react, Motion, React Router, TanStack Query, Zustand and Lightweight Charts v5 (research.md R6–R7); bundle Inter and JetBrains Mono under `web/src/assets/fonts/` (no runtime CDN)
- [X] T006 [P] Configure front-end tests: `web/vitest.config.ts`, `web/src/test/setup.ts` (React Testing Library, MSW server, vitest-axe matchers), `web/playwright.config.ts` (research.md R8)
- [X] T007 [P] Add `web/eslint.config.js` (typescript-eslint, react-hooks, jsx-a11y) and ignore `web/node_modules/`, `web/dist/`, `web/test-results/` in `.gitignore`

---

## Phase 2: Foundational (blocking prerequisites)

**Purpose**: the shared view layer, settings, API app factory, meta/validation endpoints and the
web shell. Every user story depends on this phase.

**⚠️ CRITICAL**: no user story work can begin until this phase is complete.

### Tests (write first, see them fail)

- [X] T008 [P] Write `tests/app/test_formatting.py`: `num`, `pct`, `fixed`, `count`, `pp_delta`, `ratio_delta`, `diff_delta`, `same_as`, `tone` give the same output as today's `src/app/theme.py` functions on finite, NaN, None and ±inf inputs (contracts/views.md `formatting.py`)
- [X] T009 [P] Extend `tests/app/test_settings.py` with the `api` block: parsed into `AppSettings.api`; each key in contracts/config_schema.md rejected with a `ConfigError` naming its dotted path when missing or out of range; update `tests/conftest.py` so the temporary config includes the block
- [X] T010 [P] Write `tests/app/test_views.py` (core part): `views.py` imports neither `streamlit` nor `plotly` (subprocess import check); `cell()` and `table()` output passes `json.dumps(..., allow_nan=False)`; `table()` cell `text` equals the `theme.table` formatter output, and `highlight`/`muted`/`tone` follow the same arguments (data-model.md View models: Cell, Table)
- [X] T011 [P] Create `tests/api/__init__.py` and write `tests/api/conftest.py`: `app` fixture built by `create_app()` with a fresh `AppState`; `client` (FastAPI `TestClient`); `FakeFetcher` with a call counter injected through `service.get_fetcher`; `TINY` model overrides through `service.MODEL_OVERRIDES`; a `locked` fixture that sets `holdout.mode: final_eval` in the temporary config
- [X] T012 [P] Write `tests/api/test_meta.py`: `GET /api/meta` returns the five in-scope assets, `registry.selectable()` models with label, kind, note and slow flag, horizons, schemes, defaults from `default_dates`, knob defaults, bounds and steps, `how_to_read`, and holdout `{mode, cutoff, locked}` (data-model.md Meta); `POST /api/validate` returns `issues` with the `field` names `service.validate_request` uses, `folds` and `slow_warning`, and makes zero fetcher calls (FR-002); `GET /api/backtest/validate` returns `validate_knobs` issues
- [X] T013 [P] Write `tests/api/test_holdout.py`: with the `locked` fixture, `GET /api/meta` reports `locked: true` and every data, fit, backtest and comparison endpoint answers 423 with `step: "config"` (FR-004); parametrize over a route list that later stories extend
- [X] T014 [P] Write `tests/api/test_state.py`: `run_id()` and `comparison_id()` are 16 hex characters, equal for identical requests (including a ticker alias and a classifier with a different `target`, which `RunRequest` normalises) and different when any field changes (data-model.md Identifiers: run_id, comparison_id); the backtests and leaderboards stores evict beyond `ApiSettings.cache.backtest_entries` and the data memo beyond `data_entries` (data-model.md Stores); concurrent `load_data` calls for one key hit `service.load_data` once
- [X] T015 [P] Write `tests/api/test_schemas.py`: `RunRequestIn`, `ComparisonIn` and `KnobsQuery` convert to `RunRequest`, `ComparisonRequest` and `BacktestKnobs`; missing knob params give `default_knobs()`; unknown enum values are rejected; `JobOut` serialises every Job field and accepts only the declared status, stage and kind values (data-model.md Job.status, Job.stage, Job.kind)
- [X] T016 [P] Write `tests/app/test_copy.py`: `src/app/streamlit_app.py` uses the `src/app/copy.py` objects (identity, not copies); every `registry.selectable()` model has a `MODEL_NOTES` entry; `HOW_TO_READ` has the `forecast`, `backtest` and `compare` keys

### Implementation

- [X] T017 Create `src/app/formatting.py` with the pure formatters moved from `src/app/theme.py` plus `tone()`, and make `theme.py` import them so its public names stay (contracts/views.md)
- [X] T018 [P] Create `src/app/copy.py` with the labels and texts moved verbatim from `src/app/streamlit_app.py` (contracts/views.md `copy.py` list), and make `streamlit_app.py` import them from there
- [X] T019 [P] Add `ApiSettings` (with nested cache settings) to `src/app/settings.py` and parse `configs/app.yaml → api` in `load_app_settings()` with the existing `_int`/`_positive` helpers (contracts/config_schema.md)
- [X] T020 Create `src/app/views.py` core builders `cell`, `table`, `header`, `holdout_notice` (data-model.md View models: Cell.value, Cell.text, Cell.tone, Table.columns, Table.rows; contracts/views.md Builders)
- [X] T021 Implement `src/api/schemas.py`: Pydantic v2 wire types `RunRequestIn`, `ComparisonIn`, `KnobsQuery` (fractions; missing → `default_knobs()`), `JobOut` (data-model.md Job.job_id, Job.kind, Job.request, Job.result_id, Job.status, Job.progress, Job.stage, Job.error, Job.created_at), `ErrorEnvelope`, and converters to `RunRequest`, `ComparisonRequest`, `BacktestKnobs` (contracts/http_api.md Shared wire types)
- [X] T022 Implement `src/api/state.py`: `AppState` holding the data, runs, comparisons, backtests and leaderboards stores with LRU bounds from `ApiSettings.cache` (data-model.md Stores); `run_id()` and `comparison_id()` as the first 16 hex chars of SHA-256 over canonical JSON (data-model.md Identifiers: run_id, comparison_id); a locked `load_data(ticker, start, end)` memo over `service.load_data` (research.md R4)
- [X] T023 Implement `create_app(settings=None)` in `src/api/main.py`: one `AppState` per app, CORS from `ApiSettings.cors_origins`, a `require_dev` dependency that calls `service.ensure_dev_mode()` and maps failure to 423, and exception handlers producing the error envelope for 400 (Pydantic), 404, 409, 422 (`ValidationIssue` lists), 423 and 500 (`to_user_error`) per contracts/http_api.md Error envelope
- [X] T024 Implement `src/api/routes/meta.py` (`GET /api/meta`, `POST /api/validate`, `GET /api/backtest/validate`) calling `load_app_settings`, `list_assets`, `registry.selectable`, `copy`, `validate_request`, `estimate_folds`, `validate_knobs`; register the router in `src/api/main.py`
- [X] T025 Add `python -m src.api.openapi` (in `src/api/openapi.py`) that writes `web/src/api/openapi.json` from `create_app().openapi()`, and `tests/api/test_openapi.py` asserting the committed file equals the live schema (research.md R5)

### Web foundation

- [X] T026 [P] Define the design tokens in `web/src/theme/tokens.css` (dark default and light: bg, surface, surface-raised, border, ink, ink-muted, accent, pos, neg, warn) and the series palette keyed by registry key and reference keys in `web/src/theme/palette.ts` (contracts/ui.md Visual system); check both themes' text contrast against WCAG AA and record the ratios in a comment
- [X] T027 [P] Generate `web/src/api/schema.d.ts` from `openapi.json` with `openapi-typescript` (`npm run gen:api`) and implement `web/src/api/client.ts` (typed fetch wrapper; error envelope → `ApiError` with `status`, `step`, `message`, `hint`, `issues`)
- [X] T028 [P] Implement `web/src/state/ui.ts` (Zustand: theme persisted to `localStorage`, drawer open, active job id) and `web/src/state/useRunInputs.ts` (inputs read from and written to the URL query, falling back to `/api/meta` defaults, contracts/ui.md Routes and URL state); backtest knobs and `basis` also live in the shared store, stay in sync with the URL, and are carried in the nav links between `/backtest` and `/compare`, so both pages use one set of settings (FR-014)
- [X] T029 Implement `web/src/api/queries.ts` TanStack Query hooks `useMeta` and `useValidate` (debounced 250 ms, contracts/ui.md Behaviour rules)
- [X] T030 Implement the app shell in `web/src/components/layout/`: `AppShell.tsx` (top bar with product mark, nav Overview/Forecast/Backtest/Compare, job-pill slot, theme toggle), `InputRail.tsx` container (fixed ≥ 1280 px, drawer below), and `web/src/routes.tsx` with the four routes rendering placeholder pages; wire it in `web/src/App.tsx`
- [X] T031 [P] Write `web/src/components/layout/AppShell.test.tsx`: nav links reach each route by keyboard; theme toggle switches the `data-theme` attribute and persists across a remount

**Checkpoint**: `pytest` is green (Streamlit tests unchanged), `npm run typecheck/lint/test/build` pass, and the shell opens in the browser with live `/api/meta` data.

---

## Phase 3: User Story 1 - Run a forecast in the new terminal (Priority: P1) 🎯 MVP

**Goal**: Overview landing page, the input rail with live validation, background runs with progress,
Stop and reattach, and the Forecast page for forecasters and classifiers.

**Independent Test**: run GARCH on BTC-USD, walk-forward, h = 1, and check that every metric text
equals the Streamlit app's (SC-002); stop an LSTM run; reload during a run and see it reattach.

### Tests for User Story 1 (write first, see them fail)

- [X] T032 [P] [US1] Extend `tests/app/test_views.py` with forecast parity: for fixture runs (forecaster walk-forward, forecaster quick split, `rnn_dir` classifier with `TINY` overrides), `forecast_view` / `classification_view` metric cells equal the current `streamlit_app.metrics_table` values and formatter texts, KPI values and delta texts equal what `forecast_kpis` passes to `st.metric`, and the confusion counts equal `res.confusion` (contracts/views.md Parity tests)
- [X] T033 [P] [US1] Write `tests/app/test_overview.py`: one entry per in-scope coin; `change == latest/first − 1` and its text uses `pct(signed=True)`; sparkline has at most `api.sparkline_points` points and keeps the first and last; a coin whose fetch fails gets `error` and the others still load; **leakage**: with a fixture series that crosses the holdout cutoff, no `latest_date` or sparkline date is ≥ the cutoff (data-model.md Coin overview: CoinOverview.latest_date, CoinOverview.sparkline, CoinOverview.change, CoinOverview.error)
- [X] T034 [P] [US1] Write `tests/api/test_jobs.py` for `JobManager`: queued → running → finished with the result stored before `finished` is visible; a failing run → `failed` with nothing stored; cancel while running → `stopping` immediately, then `stopped` at the next fold, nothing stored; cancel while queued → `stopped`; a `stopping` job does not block a new job, which waits as `queued`; only one active job; history bounded by `api.job_history`; `current()` returns the active job, else the most recent (data-model.md Job.status, Job.progress, Job.stage)
- [X] T035 [P] [US1] Write `tests/api/test_runs.py`: `POST /api/runs` → 202 with `run_id` and job; the same body again after it finishes → 200 with `job: null` and no second fit (fit counter, FR-007); a second request while one is active → 409 with `active_job` (FR-009); invalid input → 422 with field issues and no fetch; `GET /api/runs/{run_id}` returns `views.forecast_view(result)` (or `classification_view`); unknown id → 404; `forecasts.csv` and `report.json` byte-equal `report.forecasts_csv` / `report.report_json`
- [X] T036 [P] [US1] Write `tests/api/test_events.py`: `GET /api/jobs/{id}/events` emits `status` and one `progress` event per fold, each a full Job snapshot, and closes after the terminal status; `GET /api/jobs/current` during and after a run reflects a page reload (FR-008a); `DELETE /api/jobs/{id}` returns 202 `stopping`
- [X] T037 [P] [US1] Write `tests/api/test_overview_api.py`: `GET /api/overview` returns `period` and five coins with per-coin errors kept at 200; repeat calls hit the data memo (fetcher call count unchanged); add `/api/overview`, `/api/runs` to the 423 route list in `tests/api/test_holdout.py`

### Implementation for User Story 1 (server)

- [X] T038 [US1] Implement `forecast_kpis`, `forecast_view` and `classification_view` in `src/app/views.py` (contracts/views.md View shapes: ForecastView, ClassificationView; data-model.md View models: Kpi.value, Kpi.delta, Series.kind, Series.points, Series.color_key)
- [X] T039 [US1] Refactor `render_result`, `forecast_kpis`, `render_classification` and `metrics_table` in `src/app/streamlit_app.py` to read their values and texts from the views (Streamlit widgets unchanged); `tests/app/test_streamlit_app.py` must stay green
- [X] T040 [P] [US1] Implement `coin_overview(settings, *, load, today=None)` in `src/app/overview.py` (research.md R10; data-model.md Coin overview: CoinOverview.ticker, CoinOverview.name, CoinOverview.latest_close, CoinOverview.latest_date, CoinOverview.first_close, CoinOverview.change, CoinOverview.period, CoinOverview.sparkline, CoinOverview.error)
- [X] T041 [US1] Implement `JobManager` and `JobCancelled(BaseException)` in `src/api/jobs.py`: one-worker executor, an `on_fold` callback that records progress and raises when cancelled, stage updates, store-then-finish ordering, bounded history, and a thread-safe snapshot/subscribe API for SSE (research.md R2; data-model.md Job.job_id, Job.status, Job.progress, Job.stage, Job.error, Job.started_at, Job.finished_at)
- [X] T042 [US1] Implement `src/api/routes/runs.py` (`POST /api/runs`, `GET /api/runs/{run_id}`, `forecasts.csv`, `report.json`), `src/api/routes/jobs.py` (`current`, `{id}`, `events` as `text/event-stream` with `api.sse_heartbeat_s` heartbeats, `DELETE`) and `src/api/routes/overview.py`; register them in `src/api/main.py` (contracts/http_api.md Runs, Jobs, Overview)
- [X] T043 [US1] Add `tests/api/export_fixtures.py` (run as `python -m tests.api.export_fixtures`) that writes real view-model JSON (meta, validate, overview, forecaster run, classifier run, jobs) from the fixture runs into `web/src/test/fixtures/`, and a pytest asserting the committed fixtures are current; regenerate `web/src/api/openapi.json` and `schema.d.ts`

### Implementation for User Story 1 (web)

- [X] T044 [P] [US1] Implement `web/src/api/useJob.ts`: start a run, subscribe with `EventSource`, reattach with `GET /api/jobs/current` on mount and reconnect, a "connection lost, reconnecting" flag, and `stop()` via `DELETE` (contracts/ui.md Behaviour rules)
- [X] T045 [P] [US1] Implement the input controls in `web/src/components/inputs/` (`AssetSelect`, `DateRange`, `ModelSelect` with note, `TargetToggle` showing "ignored for direction classifiers", `HorizonToggle`, `SchemeToggle`) with errors placed under the control named by the issue `field` (same map as the Streamlit `slots`), fold estimate, slow-model warning and the locked-holdout banner; fill `InputRail.tsx`
- [X] T046 [P] [US1] Implement `web/src/components/run/RunControls.tsx` (Run disabled on issues, lock or active job; Stop while running; progress bar "fold n of N"; optimistic "Stopped — nothing saved" toast; a `failed` job shows an error card with `Job.error` step, message and hint, and the previous result stays) and `web/src/components/layout/JobPill.tsx` in the top bar
- [X] T047 [P] [US1] Implement `web/src/components/kpi/KpiStrip.tsx` and `KpiCard.tsx` (value text, delta text with up/down/same and good/bad colouring from `Kpi.delta`, help tooltip) and `web/src/components/tables/DataTable.tsx` (renders a `Table` view: `text` verbatim, tone colours, highlighted and muted rows, sort by raw `value`, real `<table>` markup)
- [X] T048 [US1] Implement the chart base `web/src/components/charts/TimeSeriesChart.tsx` (Lightweight Charts wrapper: theme tokens, `color_key` → palette, null gaps, resize, `aria-label` text summary) and `web/src/components/charts/bandPrimitive.ts` (fills between lower and upper, research.md R6; fallback dashed lines)
- [X] T049 [US1] Implement `web/src/components/charts/ForecastChart.tsx` (actual, forecast, band, naive toggle; percent or price axis from `chart.y_format`) and `ForwardPanel.tsx` (forward text, fit text, tail and marker mini chart)
- [X] T050 [US1] Implement `web/src/pages/ForecastPage.tsx`: header chips, holdout notice, KPI strip, how-to-read panel, chart, metrics table, forward panel, report drawer (JSON viewer), data-quality section, notes, CSV/JSON export links, stale badge (URL inputs ≠ shown request, FR-008), empty state (also when a stored `run_id` answers 404 after a server restart); the classifier variant with `ScoresTable`, `ConfusionMatrix.tsx` (heat-table) and collapse warning, and no chart (FR-012)
- [X] T051 [P] [US1] Implement `web/src/pages/OverviewPage.tsx` with `web/src/components/overview/CoinCard.tsx` and `Sparkline.tsx`: latest close, signed change with tone, sparkline, quick start → `/forecast?ticker=…`, per-card error (FR-000)
- [X] T052 [P] [US1] Write `web/src/components/inputs/InputRail.test.tsx`: a field error appears under its control; Run disabled for issues, lock and active job; target shown as ignored for `rnn_dir`
- [X] T053 [P] [US1] Write `web/src/pages/ForecastPage.test.tsx` (fixture view texts shown verbatim; stale badge after an input change; classifier variant has no chart; a 404 for the shown run renders the empty state, not an error) and `web/src/pages/OverviewPage.test.tsx` (five cards; quick-start URL; one failing card)
- [X] T054 [P] [US1] Write `web/src/api/useJob.test.ts`: progress updates, reattach on mount, Stop toast, connection-lost flag, a failed job surfaces its step and message (MSW SSE handler)

**Checkpoint**: Overview → quick start → run → results works end to end; quickstart rows 1–11 pass.

---

## Phase 4: User Story 2 - Backtest the forecasts (Priority: P2)

**Goal**: the Backtest page trades the shown run's forecasts with editable settings and synced
equity, drawdown and exposure panels, without refitting.

**Independent Test**: run any model, open Backtest, change the cost per side, and check that only the
backtest changes, no job starts, and the figures equal the Streamlit Backtest tab's.

### Tests for User Story 2 (write first, see them fail)

- [X] T055 [P] [US2] Extend `tests/app/test_views.py` with backtest parity: `equity_series` and `drawdown_series` equal the current `anchored_equity` and `drawdown_chart` data; `summary_table` texts equal `summary_display`; `backtest_kpis` equal what `backtest_kpis` passes to `st.metric`; `settings_line` unchanged
- [X] T056 [P] [US2] Write `tests/api/test_backtests.py`: `GET /api/runs/{id}/backtest` with default and custom knobs returns `views.backtest_view`; no fit happens (fit counter) and no job is created (FR-015); the same knobs again hit the cache; `cost_per_side=0` or out-of-bounds → 422 with field issues; a too-short period → 422 with `step: "backtest"`; `ledger.csv` and `summary.json` byte-equal `ledger_csv` / `summary_json`; add the backtest routes to the 423 list in `tests/api/test_holdout.py`

### Implementation for User Story 2

- [X] T057 [US2] Implement `equity_series`, `drawdown_series`, `backtest_kpis`, `summary_table`, `settings_line` and `backtest_view` in `src/app/views.py` (contracts/views.md View shapes: BacktestView)
- [X] T058 [US2] Refactor the backtest helpers in `src/app/streamlit_app.py` (`anchored_equity`, `drawdown_chart`, `backtest_kpis`, `summary_display`, `settings_line`, `render_backtest`) to use the views; `tests/app/test_streamlit_app.py` stays green
- [X] T059 [US2] Add the backtest endpoints (`/backtest`, `/backtest/ledger.csv`, `/backtest/summary.json`) to `src/api/routes/runs.py`, using the backtests LRU in `AppState` keyed by `(run_id, knobs)` (data-model.md Stores) and `backtesting.backtest_run`; regenerate fixtures (T043 script) and the OpenAPI types
- [X] T060 [P] [US2] Implement `web/src/components/backtest/BacktestSettings.tsx`: signal and fill segmented controls, dead band, cost and minimum-confidence inputs (percent display, fractions in the URL) with bounds and steps from meta, field errors from `/api/backtest/validate`, Reset to defaults, the fixed-settings caption; shown in the input rail on `/backtest` and `/compare` (FR-014)
- [X] T061 [P] [US2] Implement `web/src/components/charts/SyncedPanels.tsx`: equity (net, gross, buy-and-hold), drawdown and exposure (step) charts sharing the visible time range and crosshair via `subscribeVisibleLogicalRangeChange` / `subscribeCrosshairMove` / `setCrosshairPosition` (FR-022)
- [X] T062 [US2] Implement `web/src/pages/BacktestPage.tsx`: empty state without a run or when the run answers 404, stale badge when the inputs differ from the run's request (FR-008), header chips, KPI strip, how-to-read, synced panels, summary table, settings line, notes, ledger/summary downloads; knob changes re-query the backtest (debounced) and never call `/api/runs`
- [X] T063 [P] [US2] Write `web/src/pages/BacktestPage.test.tsx` (empty state; texts verbatim; a knob change issues only a backtest request; cost 0 shows the field error) and `web/src/components/charts/SyncedPanels.test.tsx` (range change on one panel is applied to the others, using a mocked chart API)

**Checkpoint**: quickstart rows 12–14 pass; US1 still passes.

---

## Phase 5: User Story 3 - Compare models on a leaderboard (Priority: P3)

**Goal**: the Compare page runs several models on one shared plan and shows the leaderboard, Sharpe
ranking and equity overlay, with reuse, failures and exports.

**Independent Test**: compare GARCH and Kalman on BTC-USD and check that rows, order and figures equal
the Streamlit Compare tab's.

### Tests for User Story 3 (write first, see them fail)

- [X] T064 [P] [US3] Extend `tests/app/test_views.py` with leaderboard parity: `leaderboard_table(lb, basis)` texts equal the current `leaderboard_table`, its highlighted row equals the old best row, `sharpe_ranking` order equals `sharpe_chart`'s, `overlay_series` equals `overlay_chart` data, `compare_kpis` equal the old `st.metric` arguments
- [X] T065 [P] [US3] Write `tests/api/test_comparisons.py`: `POST /api/comparisons/estimate` lists reused models when a matching run exists; `POST /api/comparisons` → 202 job, progress events, then `GET …/leaderboard?basis=net` returns `views.leaderboard_view`; switching `basis` does not recompute (backtest call counter); a model forced to fail appears in `failed` and the others are ranked; Stop stores nothing; repeat request → 200 `job: null`; `leaderboard.csv` / `comparison.json` byte-equal `bt.leaderboard_csv` / `bt.comparison_json`; add the routes to the 423 list

### Implementation for User Story 3

- [X] T066 [US3] Implement `compare_kpis`, `leaderboard_table`, `sharpe_ranking`, `overlay_series` and `leaderboard_view` in `src/app/views.py` (contracts/views.md View shapes: LeaderboardView)
- [X] T067 [US3] Refactor the compare helpers in `src/app/streamlit_app.py` (`overlay_chart`, `sharpe_chart`, `leaderboard_table`, `compare_kpis`, `render_leaderboard`) to use the views; `tests/app/test_streamlit_app.py` stays green
- [X] T068 [US3] Add the `comparison` job kind to `JobManager` in `src/api/jobs.py`, calling `backtesting.run_comparison` with the run store as reusable runs and storing the `ComparisonRun` under its `comparison_id` (data-model.md Job.kind, Job.result_id)
- [X] T069 [US3] Implement `src/api/routes/comparisons.py` (`/estimate`, `POST /api/comparisons`, `/leaderboard`, `/leaderboard.csv`, `/comparison.json`) with the leaderboards LRU keyed by `(comparison_id, knobs)` (data-model.md Stores); register it; regenerate fixtures and OpenAPI types
- [X] T070 [P] [US3] Implement `web/src/components/compare/ModelPicker.tsx` (multi-select chips, classifiers offered but not preselected) and `CompareEstimate.tsx` (fits, reused models, slow warning)
- [X] T071 [P] [US3] Implement `web/src/components/compare/SharpeBars.tsx` (SVG bars, best on top, reference rows grey, keyboard-focusable bars with labels) and `LeaderboardTable.tsx` (on `DataTable`: best row highlight, references muted, expandable notes) and `web/src/components/charts/EquityOverlay.tsx`
- [X] T072 [US3] Implement `web/src/pages/ComparePage.tsx`: empty state (also on a 404 after a server restart), stale badge "press Compare models to update" when the inputs differ from the shown comparison (FR-008), picker, estimate, Run/Stop with progress (shared `RunControls`), KPI strip, net/gross toggle (re-query `basis` only), Sharpe bars, leaderboard, overlay, failed-model warnings, reused-run notes, CSV/JSON downloads
- [X] T073 [P] [US3] Write `web/src/pages/ComparePage.test.tsx`: compare disabled without models; estimate shows reuse; basis toggle issues only a leaderboard request; failed-model warning shown

**Checkpoint**: quickstart rows 15–17 pass; US1 and US2 still pass.

---

## Phase 6: User Story 4 - Presentation-grade polish (Priority: P4)

**Goal**: motion, skeletons, light theme, responsive drawer, accessibility, single-address serving.

**Independent Test**: go through US1–US3 using only the keyboard, in both themes, at 1280×720 and
768 px width; axe reports no serious or critical issues.

### Tests for User Story 4 (write first, see them fail)

- [X] T074 [P] [US4] Write `tests/api/test_static.py`: with a temporary `web/dist/index.html`, `create_app()` serves it at `/` and for unknown non-`/api` paths (SPA fallback), and `/api/*` 404s stay JSON (FR-027)
- [X] T075 [P] [US4] Write `web/src/test/a11y.test.tsx`: `vitest-axe` on every page component with fixture data in both themes, no violations
- [X] T076 [P] [US4] Write `web/e2e/demo.spec.ts` (Playwright against an API started on fixture data with `INFO7374_CONFIG_DIR` and the fake fetcher): Overview → quick start → run → backtest → compare; Stop mid-run; reload mid-run reattaches; `@axe-core/playwright` finds no serious/critical issues per page and theme; 768 px viewport has no horizontal overflow; timing checks on a 5-year daily fixture: a field error appears < 0.5 s after the edit (SC-003) and a backtest knob change updates the page < 1 s (SC-005)

### Implementation for User Story 4

- [X] T077 [P] [US4] Add count-up to `KpiCard.tsx` and route transitions in `web/src/components/layout/AppShell.tsx` with Motion (≤ 600 ms and ≤ 200 ms), disabled under `prefers-reduced-motion` (contracts/ui.md Visual system)
- [X] T078 [P] [US4] Add skeleton placeholders for the Overview cards, KPI strip, charts and tables in `web/src/components/feedback/Skeleton.tsx`, and an `EmptyState`/`ErrorState` pair with a next-step action used by every page
- [X] T079 [P] [US4] Finish the light theme: every chart re-applies palette and grid colours on theme change; persisted choice applied before first paint (inline script in `web/index.html`) (FR-023)
- [X] T080 [P] [US4] Responsive pass: input rail becomes a toggleable drawer below 1280 px, KPI strip wraps, tables scroll inside their card, no horizontal page overflow at 768 px (FR-025)
- [X] T081 [US4] Accessibility pass: visible focus rings, skip-to-content link, chart `aria-label` summaries, live region for job progress, fix every finding from T075/T076 (FR-026)
- [X] T082 [US4] Implement `python -m src.api` in `src/api/__main__.py` (Uvicorn on `ApiSettings.host`/`port`) and the `web/dist` static mount with SPA fallback in `src/api/main.py` (research.md R9)

**Checkpoint**: quickstart rows 18–21 pass; all stories pass.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [X] T083 Delete the Streamlit helpers made redundant by T039/T058/T067 from `src/app/streamlit_app.py` and drop parity assertions that compared against them, keeping the view-vs-formatter parity tests
- [X] T084 [P] Update `CLAUDE.md` (Project Goal UI line, App layer with `src/api/` and `web/`, Technology Stack, Common Commands, Directory Structure, roadmap row 013 status) and add a `web/README.md` with the scripts
- [X] T085 [P] Record a short design note with screenshots of each page in both themes under `docs/ui/` for the report
- [X] T086 Run the full gates: `pytest`, `pytest tests/app` (Streamlit AppTest page tests), `npm --prefix web run typecheck`, `lint`, `test`, `build`, and `e2e`; then walk through every row of `specs/013-react-frontend/quickstart.md` manually and note the results in the PR

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)**: none.
- **Foundational (Phase 2)**: after Setup; blocks every story.
- **US1 (Phase 3)**: after Foundational. MVP.
- **US2 (Phase 4)**: after Foundational; its page needs a finished run, so it is demoed after US1's run flow exists (server tasks T055–T059 can start right after Phase 2).
- **US3 (Phase 5)**: after Foundational; needs `JobManager` (T041) and the knobs panel (T060).
- **US4 (Phase 6)**: after the pages it polishes (US1–US3).
- **Polish (Phase 7)**: last.

### Within each story

- Tests first and failing; views before the Streamlit refactor; views before routes; routes before fixture export; fixtures before web tests.
- Each Streamlit refactor task must leave `tests/app/test_streamlit_app.py` green before the next starts.

### Parallel opportunities

- Setup: T003–T007 in parallel after T001–T002.
- Foundational tests T008–T016 in parallel; T017–T019 in parallel; web T026–T028 in parallel with server T020–T025.
- US1: tests T032–T037 in parallel; T040 alongside T038/T041; web T044–T047 and T051 in parallel once T043 exists; web tests T052–T054 in parallel.
- US2 server (T055–T059) can run in parallel with US1 web work.
- US3: T070/T071 in parallel; T064/T065 in parallel.
- US4: T074–T080 mostly in parallel (different files).

## Parallel Example: User Story 1

```bash
# Tests first, together:
Task: "T032 forecast parity in tests/app/test_views.py"
Task: "T033 overview figures and holdout leakage in tests/app/test_overview.py"
Task: "T034 JobManager state machine in tests/api/test_jobs.py"
Task: "T035 run endpoints in tests/api/test_runs.py"

# Web components, together, after T043 exports fixtures:
Task: "T044 useJob hook in web/src/api/useJob.ts"
Task: "T045 input controls in web/src/components/inputs/"
Task: "T047 KPI strip and DataTable in web/src/components/"
Task: "T051 Overview page in web/src/pages/OverviewPage.tsx"
```

## Implementation Strategy

### MVP first (US1)

1. Phases 1–2: view layer, settings, API factory, meta/validate, web shell.
2. Phase 3: Overview + Forecast with jobs. **Stop and validate**: SC-002 parity on the three reference scenarios, Stop, reload. This is already a stronger demo than Streamlit.

### Incremental delivery

3. US2 Backtest → validate → demo.
4. US3 Compare → validate → demo.
5. US4 polish → full gates and quickstart → PR.

Commit after each task or logical group, keeping `pytest` green at every commit so `main` stays runnable when merged.
