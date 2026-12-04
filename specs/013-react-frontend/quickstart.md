# Quickstart: Trading-Terminal Web Front End (013)

How to run and check the feature end to end. Contracts: [http_api](contracts/http_api.md),
[views](contracts/views.md), [ui](contracts/ui.md), [config](contracts/config_schema.md).

## Prerequisites

- Python 3.11+ virtualenv in `.venv/` with `requirements.txt` installed (adds FastAPI, Uvicorn, httpx).
- Node 22 LTS and npm (`node -v` ≥ 22).
- `configs/data.yaml → holdout.mode: dev`.

```bash
source .venv/bin/activate
uv pip install -r requirements.txt
npm --prefix web ci
```

## Run (development: two commands)

```bash
uvicorn src.api.main:app --reload          # API on http://127.0.0.1:8000 (docs at /docs)
npm --prefix web run dev                   # app on http://localhost:5173, /api proxied
```

## Run (demo: one address)

```bash
npm --prefix web run build                 # writes web/dist/
python -m src.api                          # API + built app on http://127.0.0.1:8000
```

The Streamlit fallback still runs on its own: `streamlit run src/app/streamlit_app.py`.

## Automated checks

```bash
pytest                                     # offline suite incl. tests/api and tests/app/test_views.py
npm --prefix web run typecheck
npm --prefix web run lint
npm --prefix web test                      # Vitest + RTL + vitest-axe
npm --prefix web run build
npm --prefix web run e2e                   # optional: Playwright against a fixture-data API
```

## Manual validation scenarios

| # | Do | Expect | Spec |
|---|---|---|---|
| 1 | Open the app | Overview with five coin cards (close, change, sparkline); no date ≥ holdout cutoff | FR-000 |
| 2 | Quick start on Bitcoin | Forecast page with BTC-USD and default inputs | US1 #2 |
| 3 | Set end before start | Error under the dates, Run disabled, no download in the API log | FR-002 |
| 4 | Pick LSTM, walk-forward | Fold estimate and slow-model warning | FR-003 |
| 5 | Run GARCH, BTC-USD, h = 1, walk-forward | Progress per fold; chart, KPIs, metrics, forward forecast, data quality | FR-005, FR-011 |
| 6 | Same run in Streamlit | Every metric text identical | SC-002 |
| 7 | Run again unchanged | Instant result, no progress bar | FR-007 |
| 8 | Change horizon | Stale badge on the result | FR-008 |
| 9 | Run LSTM, Stop after 2 folds | "Stopped — nothing saved" within 3 s; previous result kept | FR-006, SC-004 |
| 10 | Run LSTM, reload the tab mid-run | Page reattaches to progress and Stop; result shown when done | FR-008a |
| 11 | Pick `rnn_dir` and run | Scores, confusion matrix, no price chart; target shown as ignored | FR-012 |
| 12 | Backtest page, change cost to 0.2% | Only the backtest updates (< 1 s), no fold progress | FR-015, SC-005 |
| 13 | Enter cost 0 | Field error, backtest not recomputed | FR-014 |
| 14 | Zoom the equity panel | Drawdown and exposure follow; crosshair synced | FR-022 |
| 15 | Compare GARCH + Kalman after 5 | Estimate says GARCH reused; leaderboard, Sharpe bars, overlay | FR-016, FR-017 |
| 16 | Switch net ↔ gross | Table and bars change instantly, no job | US3 #4 |
| 17 | Download all six exports | Files equal the Streamlit downloads byte for byte | FR-018 |
| 18 | Set `holdout.mode: final_eval`, restart API | Locked error, Run disabled; `POST /api/runs` → 423 | FR-004 |
| 19 | Toggle light theme, reload | Light theme kept, charts light | FR-023 |
| 20 | Window 768 px wide | Input rail becomes a drawer; no horizontal overflow | FR-025 |
| 21 | Keyboard only, both themes | Everything reachable with visible focus; axe: no serious/critical | FR-026, SC-008 |
