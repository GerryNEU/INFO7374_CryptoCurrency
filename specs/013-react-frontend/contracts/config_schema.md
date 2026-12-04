# Contract: configuration additions (`configs/app.yaml → api`)

New block; every key is required when the block is present. Parsed by
`src/app/settings.py: load_app_settings()` into `AppSettings.api` (`ApiSettings`), validated with the
existing `_int` / `_positive` helpers. Literal values in code are not allowed (constitution §V).

```yaml
api:                          # spec 013: FastAPI server for the React front end
  host: 127.0.0.1             # local only: there is no authentication
  port: 8000
  cors_origins: ["http://localhost:5173"]   # Vite dev server; the built app is same-origin
  job_history: 20             # finished jobs kept for /api/jobs/current after a reload
  sse_heartbeat_s: 15
  sparkline_points: 120       # overview sparkline length after downsampling (>= 2)
  cache:
    data_entries: 32          # (ticker, start, end) market-data frames kept in memory
    backtest_entries: 256     # (run or comparison, knobs) backtests and leaderboards
```

Validation errors raise `ConfigError` naming the dotted key (`api.cache.data_entries must be an
integer >= 1`). `tests/app/test_settings.py` covers each key; `tests/conftest.py` writes the block
into the temporary config.

`requirements.txt` adds `fastapi`, `uvicorn[standard]` and `httpx` (FastAPI's `TestClient`).
`web/package.json` pins the front-end dependencies listed in research.md R7–R8.
