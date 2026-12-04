# Contract: HTTP API (`src/api/`)

Base path `/api`. JSON in and out unless noted. Dates are ISO `YYYY-MM-DD`; missing or non-finite
numbers are `null`. The API is a thin adapter: each handler validates the wire shape, calls one
service/backtesting/views/overview function and serialises its result. No handler computes a figure.

## Error envelope

```json
{"error": {"step": "input", "message": "End date must be after the start date.",
           "hint": null, "issues": [{"field": "dates", "message": "…"}]}}
```

| Status | When |
|---|---|
| 400 | malformed body or query (wrong types, unknown enum) — Pydantic |
| 404 | unknown `run_id`, `comparison_id` or `job_id` |
| 409 | a job is already active; body adds `"active_job": Job` |
| 422 | `validate_request` / `validate_comparison` / `validate_knobs` issues; `issues` filled |
| 423 | `holdout.mode` is not `dev` (FR-004); `step: "config"` |
| 502 | a data-provider failure inside a request (`step: "data"`) |
| 500 | unexpected error, converted with `to_user_error` |

Every endpoint that loads data, fits, backtests or compares calls `service.ensure_dev_mode()` first
and maps its error to 423. `GET /api/meta` never refuses; it reports `holdout.locked`.

## Shared wire types

```text
RunRequestIn   {ticker, start, end, model, target, horizon, scheme}
ComparisonIn   {ticker, start, end, target, horizon, scheme, models: [key, …]}
KnobsQuery     ?signal_mode=&dead_band=&fill=&cost_per_side=&min_confidence=   (fractions, not %)
               missing params → backtest.yaml defaults (default_knobs())
Job            {job_id, kind, status, stage, progress:{done,total,label,fold}, request, result_id,
                error, created_at, started_at, finished_at}
```

## Endpoints

### Meta and validation

| Method & path | Returns | Calls |
|---|---|---|
| `GET /api/meta` | Meta (data-model.md) | `load_app_settings`, `list_assets`, `registry.selectable`, `copy` |
| `POST /api/validate` body `RunRequestIn` | `{issues: [{field,message}], folds: int\|null, folds_text, slow_warning: str\|null}` | `validate_request`, `estimate_folds` |
| `POST /api/comparisons/estimate` body `ComparisonIn` | `{issues, n_fits, reused: [key], slow: [key], text, slow_warning}` | `validate_comparison`, `estimate_comparison` with the run store |
| `GET /api/backtest/validate` + `KnobsQuery` | `{issues}` | `validate_knobs` |

`/api/validate` never downloads data (FR-002).

### Overview

| Method & path | Returns |
|---|---|
| `GET /api/overview` | `{period:{start,end}, coins: [CoinOverview]}` — one entry per in-scope coin; per-coin failure → that entry's `error` set, status still 200 |

### Runs

| Method & path | Returns |
|---|---|
| `POST /api/runs` body `RunRequestIn` | 200 `{result_id, job: null}` if the result exists (FR-007); else 202 `{result_id, job: Job}` (the same job again if this request is already running); 409 if another job is active; 422 issues; 423 locked |
| `GET /api/runs/{run_id}` | `{request, kind, view: ForecastView \| ClassificationView}` |
| `GET /api/runs/{run_id}/forecasts.csv` | `text/csv` — `report.forecasts_csv` |
| `GET /api/runs/{run_id}/report.json` | `application/json` — `report.report_json` |

### Backtests (no refit, FR-013/FR-015)

| Method & path | Returns |
|---|---|
| `GET /api/runs/{run_id}/backtest` + `KnobsQuery` | `BacktestView`; 422 for knob issues; a `UserFacingError` from the engine (e.g. period too short) → 422 with `step: "backtest"` |
| `GET /api/runs/{run_id}/backtest/ledger.csv` + `KnobsQuery` | `text/csv` — `strategy.ledger_csv` |
| `GET /api/runs/{run_id}/backtest/summary.json` + `KnobsQuery` | `application/json` — `strategy.summary_json` |

### Comparisons

| Method & path | Returns |
|---|---|
| `POST /api/comparisons` body `ComparisonIn` | 200 `{result_id, job: null}` if done; 202 `{result_id, job}`; 409; 422; 423 |
| `GET /api/comparisons/{comparison_id}/leaderboard` + `KnobsQuery` + `basis=net\|gross` | `LeaderboardView` |
| `GET /api/comparisons/{comparison_id}/leaderboard.csv` + `KnobsQuery` | `bt.leaderboard_csv` |
| `GET /api/comparisons/{comparison_id}/comparison.json` + `KnobsQuery` | `bt.comparison_json` |

`basis` only selects which view to return from the cached `Leaderboard`; it never recomputes
(spec 013 US3 scenario 4).

### Jobs

| Method & path | Returns |
|---|---|
| `GET /api/jobs/current` | `{job: Job \| null}` — the active job, else the most recent one (FR-008a) |
| `GET /api/jobs/{job_id}` | `Job` |
| `GET /api/jobs/{job_id}/events` | `text/event-stream`; events below; closes after a terminal status |
| `DELETE /api/jobs/{job_id}` | 202 `Job` with `status: "stopping"` (or `stopped` if it was `queued`); 200 unchanged if already terminal |

SSE events (each `data:` is a full `Job` snapshot):

```text
event: progress     — after each fold
event: status       — on every status or stage change
: heartbeat         — comment line every api.sse_heartbeat_s seconds
```

## Static app

When `web/dist/index.html` exists, `python -m src.api` also serves `web/dist/` at `/`, with any
non-`/api` path falling back to `index.html` (client-side routes).

## Contract tests (`tests/api/`)

- holdout locked → 423 on every mutating/data endpoint; `/api/meta` reports `locked: true`.
- `/api/validate` makes no fetcher call (FakeFetcher call count stays 0).
- `POST /api/runs` twice with the same body → second returns 200 and `job: null`; one fit only.
- second `POST` while a job is active → 409 with `active_job`.
- cancel mid-run → status `stopping` then `stopped`; run store unchanged; next run starts.
- reload simulation: new client calls `/api/jobs/current` during and after a run.
- parity: for a fixture run, `GET /api/runs/{id}` view equals `views.forecast_view(result)`, and
  every displayed `text` equals the Streamlit page's formatter output for the same cell.
- exports byte-identical to the service functions.
- OpenAPI schema equals the committed `web/src/api/openapi.json`.
