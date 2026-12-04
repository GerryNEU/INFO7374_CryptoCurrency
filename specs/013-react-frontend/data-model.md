# Data Model: Trading-Terminal Web Front End (013)

The feature adds no financial entities. It reuses the existing service entities
(`RunRequest`, `RunResult`, `BacktestKnobs`, `ComparisonRequest`, `ComparisonRun`, `Leaderboard`;
see `specs/006-streamlit-forecast-ui/data-model.md` and `specs/008-ui-backtest-comparison/data-model.md`)
and adds three groups: jobs, view models and the coin overview. Wire formats are in
[contracts/http_api.md](contracts/http_api.md); view-model shapes in
[contracts/views.md](contracts/views.md).

## Reused service entities (unchanged)

| Entity | Module | Identity | Notes |
|---|---|---|---|
| `RunRequest` | `src/app/service.py` | all 7 fields (frozen, hashable) | classifiers force `target="direction"` |
| `RunResult` | `src/app/service.py` | its `request` | `kind` = `forecaster` / `classifier` |
| `BacktestKnobs` | `src/app/backtesting.py` | all fields | validated by `validate_knobs` (cost > 0, bounds) |
| `ComparisonRequest` | `src/app/backtesting.py` | all fields; models ordered | `matching_run` maps a model to a `RunRequest` |
| `ComparisonRun` / `Leaderboard` | `src/app/backtesting.py` | request (+ knobs) | `reused`, `failed`, `notes` |

## New: identifiers

- **`run_id`** = first 16 hex chars of `sha256(canonical_json(RunRequest))`, where canonical JSON
  has sorted keys and ISO dates. Same request → same id.
- **`comparison_id`** = same over `ComparisonRequest` (models in their canonical order).
- **`job_id`** = random UUID4 hex; one per accepted job, never reused.

## New: Job (`src/api/jobs.py`)

| Field | Type | Rule |
|---|---|---|
| `job_id` | str | UUID4 hex |
| `kind` | `"run"` \| `"comparison"` | |
| `request` | `RunRequest` \| `ComparisonRequest` | the inputs, returned so a reloaded page can restore them |
| `result_id` | str | `run_id` or `comparison_id` the job will produce |
| `status` | enum | see state machine |
| `progress` | `{done:int, total:int\|null, label:str\|null, fold:int\|null}` | updated from `on_fold`; `total` null until known |
| `stage` | `"queued"`\|`"data"`\|`"fit"`\|`"forecast"`\|`"backtest"` | coarse step for the bar text |
| `error` | `UserFacingError` view \| null | set when `failed` |
| `created_at`, `started_at`, `finished_at` | ISO datetime \| null | |

State machine:

```text
queued ──start──▶ running ──returns──▶ finished      (result stored, then status set)
  │                  │ ──raises──────▶ failed        (nothing stored)
  │                  └─cancel────────▶ stopping ──next fold──▶ stopped  (nothing stored)
  └──────cancel─────────────────────────────────────────────▶ stopped
```

Rules:
- At most one job is *active* (`queued` or `running`). `stopping` is not active (R2). A new request
  while one is active → 409 with the active job.
- The result is written to the run/comparison store **before** status becomes `finished`, so a
  client that sees `finished` can always fetch the result.
- `JobManager` keeps the last `api.job_history` jobs (config) so `GET /api/jobs/current` can return
  the most recent finished job after a reload (FR-008a). `current` = the active job, else the most
  recent job of any status.
- A request whose result already exists is not queued: `POST /api/runs` returns 200 with
  `run_id` and no job (FR-007). For comparisons, models with reusable runs are passed to
  `run_comparison` via its existing `runs` argument.

## New: Stores (`src/api/state.py`)

| Store | Key | Value | Bound |
|---|---|---|---|
| data | `(ticker, start, end)` | `(DataFrame, QualityReport)` | `api.cache.data_entries` (LRU) |
| runs | `run_id` | `RunResult` | unbounded for the process life (as Streamlit session) |
| comparisons | `comparison_id` | `ComparisonRun` | unbounded |
| backtests | `(run_id, knobs)` | `BacktestResult` \| `UserFacingError` | `api.cache.backtest_entries` (LRU) |
| leaderboards | `(comparison_id, knobs)` | `Leaderboard` \| `UserFacingError` | `api.cache.backtest_entries` (LRU) |

All stores live in one `AppState` object created by the app factory, so tests get a fresh state per
app instance.

## New: View models (`src/app/views.py`)

Plain dicts/lists of JSON types (no NaN: `null`). Full shapes in [contracts/views.md](contracts/views.md).

- **Cell**: `{value: number|string|null, text: string, tone: "pos"|"neg"|"muted"|null}` — `text`
  from `src/app/formatting.py`; `tone` from the existing sign rules (`sign_color`) and muted rows.
- **Table**: `{columns: [{key, label, align}], rows: [{key, label, cells: {colKey: Cell},
  highlight: bool, muted: bool}]}`.
- **Kpi**: `{key, label, value: Cell, delta: {text, direction: "up"|"down"|"same"|null,
  good: bool|null}|null, help}` — mirrors `st.metric` value, delta, `delta_color` and arrow.
- **Series**: `{key, label, kind: "line"|"area"|"step"|"band"|"marker", points: [[iso_date,
  number|null]] | band: [[iso_date, lower, upper]], color_key}` — `color_key` is a registry key or a
  reference key (`actual`, `naive (baseline)`, `buy_and_hold`), never a colour, so themes choose
  colours.
- **ForecastView**, **ClassificationView**, **BacktestView**, **LeaderboardView**: compositions of
  header chips, notices, KPIs, tables and series (see contracts).

## New: Coin overview (`src/app/overview.py`)

| Field | Type | Rule |
|---|---|---|
| `ticker`, `name` | str | in-scope assets from `list_assets()` |
| `latest_close`, `latest_date` | Cell, ISO date | last cleaned close in the default period; `latest_date` < holdout cutoff |
| `first_close` | Cell | first close in the period |
| `change` | Cell | `latest / first − 1`, formatted with `pct(signed=True)` |
| `period` | `{start, end}` | `default_dates(settings)` (end clipped by the loader) |
| `sparkline` | `[[iso_date, close]]` | ≤ `api.sparkline_points` points, first and last kept |
| `error` | error view \| null | set instead of figures when the coin's data cannot be loaded |

## New: Meta (`/api/meta`)

Built from config and registry only (no data access): assets, selectable models (key, label, kind,
note, slow), targets, horizons, schemes with labels, default inputs (`default_dates`), backtest knob
defaults, bounds and steps (`backtest_ui`), signal and fill labels, the fixed backtest settings line,
`how_to_read` texts, holdout `{mode, cutoff, locked}`, and the API version.

## Configuration additions (`configs/app.yaml → api`)

See [contracts/config_schema.md](contracts/config_schema.md).
