# Crypto Forecast Lab — web UI

React front end for the INFO7374 forecasting project (spec `specs/013-react-frontend`). It talks only to
the FastAPI adapter in `src/api/`; every number it shows is the server's display text from
`src/app/views.py`, the same code the Streamlit fallback uses.

## Run

```bash
npm ci                                  # once
# terminal 1 (repo root): the API
uvicorn src.api.main:app --reload       # http://127.0.0.1:8000, docs at /docs
# terminal 2: the app with hot reload (proxies /api to the API)
npm run dev                             # http://localhost:5173
```

Demo on one address: `npm run build`, then from the repo root `python -m src.api`.
Without network or real data: `python -m tests.api.e2e_server --port 8765` (synthetic prices, tiny nets).

## Scripts

| Script | What it does |
|---|---|
| `npm run typecheck` | TypeScript (strict) |
| `npm run lint` | oxlint with React, jsx-a11y and Vitest rules, warnings fail |
| `npm test` | Vitest + Testing Library + MSW on real API fixtures, vitest-axe on every page in both themes |
| `npm run build` | production build to `dist/` |
| `npm run e2e` | Playwright against `tests/api/e2e_server.py` serving `dist/` (run `npx playwright install chromium` once) |
| `npm run gen:api` | regenerate `src/api/schema.d.ts` from `src/api/openapi.json` |

After changing the API, run `python -m src.api.openapi && npm run gen:api`; after changing a view shape,
`python -m tests.api.export_fixtures` (pytest checks both are current).

## Layout

```
src/api/          client, query hooks, job context (SSE progress, Stop, reattach), types, generated schema
src/components/   ui primitives (Radix), layout, inputs, run controls, KPI, tables, charts, overview, backtest, compare
src/pages/        Overview, Forecast, Backtest, Compare (lazy-loaded routes)
src/state/        URL-backed inputs, UI store (theme), shown results, toasts
src/theme/        design tokens (dark/light) and the validated series palette
src/test/         MSW handlers, fixtures (exported by tests/api), chart mock, a11y tests
e2e/              Playwright demo flow, Stop/reload, 768 px layout, axe with colour contrast
```
