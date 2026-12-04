# Implementation Plan: Trading-Terminal Web Front End

**Branch**: `013-react-frontend` | **Date**: 2026-12-03 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/013-react-frontend/spec.md`

## Summary

Build a React single-page app in `web/` that becomes the primary UI, served by a FastAPI adapter in
`src/api/` over the existing service layer. Three design choices carry the feature:

1. **One source of numbers.** A new framework-free view layer (`src/app/views.py`, with formatters
   moved to `src/app/formatting.py` and texts to `src/app/copy.py`) builds every KPI, table and
   chart series, with raw values *and* display text. The API returns these views unchanged, and the
   Streamlit page is refactored to use them, so both UIs show identical digits (FR-019–FR-021,
   SC-002).
2. **Background jobs that survive the browser.** One worker thread runs forecasts and comparisons;
   `on_fold` reports progress and raises a `BaseException` to cancel at fold boundaries; progress
   streams over SSE; `/api/jobs/current` lets a reloaded page reattach (FR-005–FR-009, FR-008a).
3. **Trading-terminal presentation.** TradingView Lightweight Charts for synced financial panels,
   Tailwind + shadcn/ui (Radix) for an accessible dark/light design system, Motion for count-up KPIs
   and transitions, and an Overview landing page with coin cards (FR-000, FR-022–FR-026).

## Technical Context

**Language/Version**: Python 3.11+ (API, view layer); TypeScript 5 (strict) on Node 22 LTS (web)

**Primary Dependencies**: FastAPI, Pydantic v2, Uvicorn, httpx (tests); React 19, Vite, React
Router, TanStack Query, Zustand, Tailwind CSS v4, shadcn/ui + Radix, lucide-react, Motion,
Lightweight Charts v5; existing pandas/NumPy/arch/statsmodels/PyTorch stack unchanged

**Storage**: In-memory stores in the API process (runs, comparisons, LRU backtests and data);
existing disk cache under `data/raw/` for downloads. Nothing new on disk.

**Testing**: pytest (`tests/api/`, `tests/app/test_views.py`, `tests/app/test_overview.py`,
updated `tests/app/test_streamlit_app.py`); Vitest + React Testing Library + MSW + vitest-axe;
Playwright + `@axe-core/playwright` (optional e2e)

**Target Platform**: Local machine (macOS/Linux/Windows), API bound to 127.0.0.1; current Chrome,
Firefox, Safari, Edge; 768 px and wider

**Project Type**: Web application (Python API + SPA) inside the existing single repository

**Performance Goals**: Field validation shown < 0.5 s after an edit (SC-003); backtest knob change
< 1 s for a 5-year daily run (SC-005); Stop confirmed < 3 s (SC-004); charts pan/zoom smoothly over
~2,000 daily points

**Constraints**: No figure computed in the browser; holdout refused (423) outside `dev`; one active
job; at most two start commands; no external CDN at runtime; offline test suites

**Scale/Scope**: One user; 5 coins, 6 selectable models, 4 pages; ~22 API endpoints; ~40 React
components

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.* Constitution v2.2.0.

| Principle | Check | Status |
|---|---|---|
| I. Guideline Fidelity | UI offers asset, start, end, model, target and shows forecasts, metrics, backtests (FR-001, FR-011–FR-017). API is a thin adapter over `service.py`/`backtesting.py` (http_api.md). Both UIs refuse outside `dev` (FR-004). Per-fold progress and cancel (FR-005/006). Streamlit kept (FR-021). | Pass |
| II. Leakage & Holdout | No new splitting or fitting code. Every data/fit endpoint calls `ensure_dev_mode`; the Overview loads through `load_series`, so the cutoff applies; leakage test asserts no overview date ≥ cutoff and 423 under `final_eval`. | Pass |
| III. Unified Interface | Models reached only via the registry through the service layer; classifier views use the declared classifier result types. | Pass |
| IV. Costs | Knobs validated by existing `validate_knobs` (cost > 0); every backtest view shows gross and net; settings line states the cost. | Pass |
| V. Reproducibility & Config | New settings in `configs/app.yaml → api` (config_schema.md); single worker keeps seeding deterministic; no literals for host, port, cache sizes or heartbeat. | Pass |
| VI. Code Organization | Logic in `src/app/views.py`, `src/app/overview.py`, `src/api/`; `web/` presentation only (ui.md rule). | Pass |
| VII. Tests | `tests/api/` mirrors `src/api/`; `tests/app/test_views.py`, `test_overview.py`; leakage test for overview; front-end typecheck, build and tests gate merges when `web/` changes. | Pass |
| Tech & Data Constraints | FastAPI, Pydantic, Node/Vite/React/TS listed in v2.2.0; lockfile committed; server-side data cache (R4). | Pass |

Post-design re-check (after Phase 1): still Pass. The refactor of `streamlit_app.py` moves helpers
without changing figures; `tests/app/test_streamlit_app.py` and the new parity tests guard that.

## Project Structure

### Documentation (this feature)

```text
specs/013-react-frontend/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── http_api.md
│   ├── views.md
│   ├── ui.md
│   └── config_schema.md
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
src/
├── app/
│   ├── formatting.py      # NEW: pure formatters moved from theme.py
│   ├── copy.py            # NEW: labels, notes, help texts moved from streamlit_app.py
│   ├── views.py           # NEW: view models (KPIs, tables, series) for both UIs
│   ├── overview.py        # NEW: coin overview cards
│   ├── settings.py        # + ApiSettings (configs/app.yaml → api)
│   ├── theme.py           # imports formatters from formatting.py
│   └── streamlit_app.py   # refactored to use views.py / copy.py (behaviour unchanged)
└── api/                   # NEW
    ├── __init__.py
    ├── __main__.py        # python -m src.api (serves API + web/dist)
    ├── main.py            # create_app(), routers, error handlers, static mount
    ├── schemas.py         # Pydantic wire types
    ├── state.py           # AppState: stores and caches
    ├── jobs.py            # JobManager, JobCancelled, SSE event stream
    └── routes/
        ├── meta.py        # /meta, /validate, /backtest/validate
        ├── overview.py    # /overview
        ├── runs.py        # /runs, backtests, exports
        ├── comparisons.py # /comparisons, leaderboard, exports
        └── jobs.py        # /jobs

web/                       # NEW: Vite + React + TypeScript
├── package.json, package-lock.json, vite.config.ts, tsconfig.json, index.html
├── src/
│   ├── main.tsx, App.tsx, routes.tsx
│   ├── api/               # openapi.json, generated types, client, query hooks, SSE hook
│   ├── state/             # Zustand: theme, drawer, active job
│   ├── theme/             # tokens.css (dark/light), palette by registry key
│   ├── components/        # ui/ (shadcn), charts/, kpi/, tables/, layout/, feedback/
│   ├── pages/             # Overview, Forecast, Backtest, Compare
│   └── test/              # fixtures (generated by tests/api), MSW handlers, setup
└── e2e/                   # Playwright specs

tests/
├── api/                   # NEW: test_meta, test_runs, test_jobs, test_backtests,
│                          #      test_comparisons, test_overview_api, test_holdout, test_openapi
└── app/
    ├── test_views.py      # NEW: parity and JSON-safety
    ├── test_overview.py   # NEW: figures + holdout leakage
    ├── test_formatting.py # NEW (theme tests keep passing)
    └── test_settings.py   # + api block
```

**Structure Decision**: Keep the single repository and the existing `src/` package; add `src/api/`
as a sibling of `src/app/` (it imports `src.app`, never the reverse) and the SPA in a top-level
`web/` directory with its own toolchain, as constitution v2.2.0 lays out. No `backend/`/`frontend/`
split, so imports, tests and configs stay where they are.

## Delivery phases (map to spec user stories)

| Phase | Story | Server | Web | Demo |
|---|---|---|---|---|
| 0 | Foundation | `formatting.py`, `copy.py`, `views.py` skeleton, Streamlit refactor, `ApiSettings`, app factory, error envelope, `/meta`, `/validate` | Vite scaffold, tokens, layout shell, API client + generated types, test setup | Empty shell with live inputs and validation |
| 1 | US1 (P1) | `JobManager`, SSE, `/runs`, `/jobs`, forecast/classification views, `/overview`, run exports | Overview, Forecast page, job pill, progress/Stop, reattach | Overview → run → results |
| 2 | US2 (P2) | backtest views and endpoints, knob validation, ledger/summary exports | Backtest settings, synced panels, summary | Trade the forecast |
| 3 | US3 (P3) | comparison estimate/run, leaderboard views, exports | Compare page | Leaderboard |
| 4 | US4 (P4) | `python -m src.api` static serving | Motion, skeletons, light theme, drawer, a11y pass, e2e | Polished demo |

Each phase leaves `main`-ready code: the Streamlit app and the offline pytest suite pass throughout.

## Risks

| Risk | Mitigation |
|---|---|
| Streamlit refactor changes a figure | Parity tests compare new view output with the old helpers before the old helpers are deleted; AppTest suite stays green |
| Interval band in Lightweight Charts | Series primitive from the documented plugin API; fallback: dashed lower/upper lines |
| Long folds make Stop feel slow | Optimistic "stopped" confirmation; job leaves the active slot at once (R2) |
| Generated TS types drift from the API | `test_openapi` compares the committed schema with `app.openapi()` |
| PyTorch in a worker thread | Single worker; torch thread count unchanged; covered by a tiny-model job test |

## Complexity Tracking

No constitution violations. One deliberate extra component, noted for reviewers:

| Addition | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| View layer returning display text as well as values | SC-002 requires identical digits in two UIs | Formatting in TypeScript would duplicate the formatters and drift |
