# Research: Trading-Terminal Web Front End (013)

Each entry records the decision, why it was chosen and what else was considered. Library versions
are pinned when the lockfiles are created (`requirements.txt`, `web/package-lock.json`); the plan
names major versions only.

## R1. Single source of numbers: a framework-free view layer

**Decision**: Add `src/app/views.py` (no Streamlit, no Plotly) that turns service results into
JSON-ready *view models*: KPI cards, tables, chart series, header chips, notices and notes. Every
numeric cell carries both its raw value and its display text, produced by pure formatters that move
from `src/app/theme.py` to a new `src/app/formatting.py` (`num`, `pct`, `fixed`, `count`,
`pp_delta`, `ratio_delta`, `diff_delta`; `theme.py` re-imports them so its public names stay).
The Streamlit page is refactored to build its tables, KPIs and derived series from the same view
functions, and the API returns them unchanged.

Value-computing helpers that move out of `streamlit_app.py`:

| Today in `streamlit_app.py` | Moves to | Why it counts as a figure |
|---|---|---|
| `metrics_table`, classifier score table | `views.forecast_view` / `views.classification_view` | selects and labels metrics |
| `forecast_kpis`, `backtest_kpis`, `compare_kpis` (values and deltas) | `views.*_kpis` | deltas are differences (pp, ratios) |
| `anchored_equity`, drawdown in `drawdown_chart` | `views.equity_series`, `views.drawdown_series` | drawdown is `eq / cummax − 1` |
| `summary_display`, `settings_line` | `views.backtest_view` | measure table and description line |
| `leaderboard_table` (best row), `overlay_chart` series, `sharpe_chart` order | `views.leaderboard_view` | best-Sharpe choice and ranking |
| `MODEL_NOTES`, `HOW_TO_READ`, labels | `src/app/copy.py` | shared text, served by `/api/meta` |

**Rationale**: FR-019/FR-020 and constitution §I ("both UIs MUST produce identical numbers") are
only testable if one function produces each figure. Sending display text from the server makes
SC-002 ("equal to the last displayed digit") a string comparison rather than a rounding argument.
The browser still gets raw values for charts, sorting and tooltips.

**Alternatives considered**: (a) Format in TypeScript: two formatter implementations would drift
(`%.4g` vs `toPrecision`, thousands separators, `n/a`), breaking SC-002. (b) Keep helpers in the
Streamlit page and duplicate them in the API: violates FR-020.

## R2. Background jobs and cancellation

**Decision**: An in-process `JobManager` (`src/api/jobs.py`) with one worker thread
(`concurrent.futures.ThreadPoolExecutor(max_workers=1)`). A job wraps `service.run` or
`backtesting.run_comparison` and passes an `on_fold` callback that (1) records progress and
(2) raises `JobCancelled` when the job's cancel flag is set. `JobCancelled` subclasses
`BaseException`, which `service.run` deliberately does not catch (it already relies on this for
Streamlit's Stop), so no result is stored. Results are stored only by the worker after the run
returns (the existing `store_run` contract).

Stop semantics: `DELETE /api/jobs/{id}` sets the flag and moves the job to `stopping` at once; the
API answers immediately, the page confirms "stopped, nothing saved" (SC-004), and the job becomes
`stopped` when the worker reaches the next fold boundary. A job in `stopping` no longer counts as
the active job (FR-009); a new job queues behind it in the single worker and reports `queued` until
the worker is free.

**Rationale**: Folds are the only cancellation points the existing code offers without touching
models (out of scope). Streamlit's Stop has the same granularity, so behaviour is at parity. A
single worker gives FR-009 for free, keeps `set_seed` and PyTorch global state race-free, and keeps
results deterministic.

**Alternatives considered**: (a) A subprocess per job, killed on Stop: immediate cancellation, but
every job pays PyTorch import time (~2 s), results must be pickled across processes, and test
fakes (`FakeFetcher`, `MODEL_OVERRIDES`) do not cross the process boundary. (b) Celery/RQ with a
broker: far too heavy for a single local user. (c) `asyncio` tasks: the work is CPU-bound and
synchronous; it would block the event loop.

## R3. Progress transport

**Decision**: Server-Sent Events at `GET /api/jobs/{id}/events`, implemented with Starlette's
`StreamingResponse` (`text/event-stream`), sending `progress`, `status` and a 15 s `heartbeat`
comment. Every event carries the full job snapshot, so a reconnecting client needs no replay.
The browser uses `EventSource`, which reconnects on its own; on reconnect and on page load the
client also calls `GET /api/jobs/current` (FR-008a).

**Rationale**: Progress is one-way, server to browser; SSE is plain HTTP, works through the Vite
dev proxy, and needs no extra dependency. Full snapshots make reconnects stateless.

**Alternatives considered**: WebSocket (two-way not needed, more code on both ends); polling every
500 ms (simple and kept as the test fallback, but less smooth for the fold-by-fold bar).

## R4. Server-side caching and identifiers

**Decision**:
- Market data: `functools.lru_cache`-style memo keyed by `(ticker, start, end)` over
  `service.load_data`, guarded by a lock (the overview loads coins concurrently). This sits on top
  of the data layer's disk cache under `data/raw/`, as `st.cache_data` does for Streamlit.
- Runs: a dict `RunRequest → RunResult` (the Streamlit `state.results` equivalent).
- Backtests and leaderboards: bounded LRU keyed by `(RunRequest, BacktestKnobs)` and
  `(ComparisonRequest, BacktestKnobs)`; size from `configs/app.yaml → api.cache`.
- Identifiers: `run_id` and `comparison_id` are the first 16 hex characters of SHA-256 over the
  request's canonical JSON. Identical requests therefore get identical ids (FR-007), and the
  browser can build URLs from them.

**Rationale**: Mirrors the current session-state design exactly, so reuse and "no refit" behave
the same (FR-007, FR-015). In-memory only, per the spec's assumption.

**Alternatives considered**: Persisting results to disk (out of scope; results would outlive
config changes and could go stale silently).

## R5. API framework details

**Decision**: FastAPI with Pydantic v2 schemas in `src/api/schemas.py`; dates as ISO strings;
NaN and infinities serialised as `null` (the view layer already cleans them, as
`backtesting._clean` does). Errors use one envelope `{"error": {"step", "message", "hint",
"issues"}}` built from `UserFacingError` and `ValidationIssue`. Status codes: 200, 202 (job
accepted), 404, 409 (a job is already active), 422 (invalid input or knobs), 423 (holdout locked,
FR-004). Served by Uvicorn. The OpenAPI schema is exported to `web/src/api/openapi.json` and
TypeScript types are generated from it with `openapi-typescript`; a pytest checks the committed
schema matches the app's.

**Rationale**: Pydantic gives request validation and typed responses; generated types keep the
front end honest about the contract.

**Alternatives considered**: Flask (no typed schemas or OpenAPI out of the box); hand-written TS
types (drift).

## R6. Charts

**Decision**: TradingView **Lightweight Charts** (v5) for every time-series chart: forecast vs
actual with interval band, forward forecast, equity, drawdown, exposure, comparison overlay and the
overview sparklines. Stacked panels are synced by subscribing to `timeScale` range changes and
`subscribeCrosshairMove`, and calling `setCrosshairPosition` on the siblings (FR-022). The forecast
interval band is drawn by a small series primitive (the library's documented plugin API) that fills
between the `lower` and `upper` series. The Sharpe ranking and the confusion matrix are plain
React/SVG components (bars and a heat-table), which also makes them easy to make accessible.

**Rationale**: Lightweight Charts is the canvas library behind TradingView's look; it gives the
"professional trading terminal" impression the feature exists for, handles thousands of daily
points smoothly, and has crosshair, zoom and pan built in.

**Alternatives considered**: (a) ECharts: does everything including bars and heatmaps, but looks
like a generic dashboard. (b) Recharts: SVG, slows down at multi-year daily data, no built-in
financial crosshair. (c) Plotly.js (reuse today's figures): heavy bundle and the same look the
professor already saw in Streamlit.

## R7. Front-end stack and design system

**Decision**:
- **Vite + React 19 + TypeScript (strict)**, routes with **React Router**: `/` Overview,
  `/forecast`, `/backtest`, `/compare`. The selected inputs live in the URL query, so a quick-start
  link, a reload and a shared link all reopen the same state.
- **TanStack Query** for server state (meta, validation, results, backtests); a small **Zustand**
  store for UI state (theme, drawer, active job), with the theme persisted to `localStorage`.
- **Tailwind CSS v4** with design tokens as CSS variables (dark default, light alternative),
  **shadcn/ui** components on **Radix** primitives (accessible selects, tabs, dialogs, toggles,
  tooltips), **lucide-react** icons, **Motion** (Framer Motion) for count-up KPIs and page
  transitions, honouring `prefers-reduced-motion` (FR-026).
- Fonts: Inter for text, JetBrains Mono with tabular figures for numbers, bundled locally (no
  external font CDN at runtime).
- Visual language: near-black surfaces with one elevated card level, a single electric accent for
  the selected model, green/red only for gains and losses, model colours fixed by registry key
  (the existing categorical palette, re-validated for both themes with the project's data-viz
  rules), dense mono numerals in KPI strips and tables.

**Rationale**: Radix covers keyboard and screen-reader behaviour (FR-026) without hand-rolling it;
Tailwind tokens make the light theme a variable swap (FR-023); URL state gives reload and quick
start for free.

**Alternatives considered**: MUI or Ant Design (fast, but recognisably "admin template"); Next.js
(server rendering not needed for a local single-user app, and it adds a second server).

## R8. Front-end testing

**Decision**: **Vitest** + **React Testing Library** for components and hooks; **MSW** to mock the
API from fixtures generated by the Python side (`tests/api` writes JSON fixtures of real view
models for a fixture run, so mocks follow the true contract); **vitest-axe** for component
accessibility; **Playwright** with `@axe-core/playwright` for the end-to-end smoke and the SC-008
check against a live API running on fixture data (`INFO7374_CONFIG_DIR` + `FakeFetcher`). Scripts:
`npm run typecheck`, `npm run lint`, `npm test`, `npm run build`, `npm run e2e` (e2e is not in the
default gate because it needs browsers installed).

**Rationale**: Matches constitution v2.2.0 ("typecheck, build and test scripts MUST pass") and
keeps the default gate offline and fast.

**Alternatives considered**: Jest (slower with Vite and ESM); Cypress (heavier than Playwright).

## R9. Serving and start-up

**Decision**: Development uses two commands: `uvicorn src.api.main:app --reload` and
`npm --prefix web run dev` (Vite proxies `/api` to the API). For a demo, `npm --prefix web run
build` writes `web/dist/`, and `python -m src.api` serves the API and the built app from one
address (FastAPI `StaticFiles` with an SPA fallback to `index.html`). Host and port come from
`configs/app.yaml → api`. The API binds to `127.0.0.1` by default (no authentication, FR-027).

**Rationale**: FR-027 (at most two commands; one address for a build). Binding to localhost makes
"no authentication" safe.

## R10. Overview data

**Decision**: `src/app/overview.py: coin_overview(settings, today=None)` loads each in-scope coin
over the default period (`default_dates(settings)`) through the cached `load_data`, and returns
latest close and its date, first close, change `last / first − 1`, and the close series for the
sparkline, downsampled server-side to at most `api.sparkline_points` points (keeping first and
last). A coin that fails returns an error entry instead of raising. Data loading goes through the
normal loader, so the holdout cutoff applies (a leakage test asserts no date ≥ cutoff appears).

**Rationale**: FR-000 requires the server to supply every figure and the holdout to stay locked;
reusing `load_data` reuses the cache and the cleaning.

## R11. Spec adjustments found during planning

- **SC-004** said "the run ends and the page confirms within 3 seconds". With fold-boundary
  cancellation (R2) the page confirms within 3 seconds and nothing is saved, but computation stops
  at the end of the current fold. The spec is updated to say so.
- **FR-018** omitted two exports the Streamlit Forecast tab already has: forecasts/predictions
  (CSV) and the run report (JSON). They are added for parity.

## R12. Changes made during implementation

- **TypeScript 5.9, not 7.** The Vite template ships TypeScript 7 (native compiler), which has no JS API;
  `openapi-typescript` needs it, so the project pins `typescript ~5.9`.
- **oxlint instead of ESLint.** The template's oxlint runs the React, jsx-a11y, TypeScript and Vitest
  rule sets much faster; `prefer-tag-over-role` (valid ARIA such as `role="status"`) and the fast-refresh
  export rule are off.
- **`httpx2`.** Starlette 1.x's test client uses `httpx2`; `requirements.txt` lists it instead of `httpx`.
- **shadcn/ui-style components written directly on Radix** (`web/src/components/ui/`), without the
  shadcn CLI, to keep the dependency list short.
- **View types in TypeScript are hand-written** (`web/src/api/types.ts`) because view payloads are plain
  dicts in OpenAPI; `web/src/test/fixtures.ts` makes the real exported payloads type-check against them.
- **Backtest knobs are shared through the URL query** (carried by the navigation) instead of a separate
  store, so Backtest and Compare always use one set of knobs and a link reproduces the view.
