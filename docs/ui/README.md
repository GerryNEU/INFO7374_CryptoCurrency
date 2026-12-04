# Web UI (feature 013)

The primary front end of the project: a React single-page app (`web/`) over a FastAPI adapter
(`src/api/`). The Streamlit app (`src/app/streamlit_app.py`) stays as a fallback; both read their
figures from the same view layer (`src/app/views.py`), and a test runs the Streamlit page and checks
that it shows exactly the KPI texts the API returns.

Screenshots were taken on synthetic data (`python -m tests.api.e2e_server`) with tiny networks, so the
numbers are illustrative only.

| Page | Dark | Light |
|---|---|---|
| Overview: coin cards, period change, quick start | ![](overview-dark.png) | ![](overview-light.png) |
| Forecast: KPIs vs naive, actual vs forecast with interval band, range presets, crosshair | ![](forecast-dark.png) | ![](forecast-light.png) |
| Direction classifier: scores, confusion matrix | ![](classifier-dark.png) | |
| Backtest: net/gross/buy-and-hold equity, drawdown, exposure panels synced on time and crosshair | ![](backtest-dark.png) | |
| Compare: Sharpe ranking, net equity overlay, sortable leaderboard | ![](compare-dark.png) | ![](compare-light.png) |
| Tablet (768 px): inputs in a drawer, tables scroll inside their cards | ![](tablet-forecast.png) | ![](tablet-drawer.png) |

## Design decisions

- **Trading-terminal look.** Near-black surfaces with one raised level, a single accent, green and red
  only for gains and losses, tabular monospace figures, TradingView Lightweight Charts.
- **Colour follows the entity.** Each model keeps one colour on every page (registry order); reference
  series (actual, naive, buy-and-hold) use neutral inks. The palette passes the data-viz validator in
  both modes (adjacent CVD ΔE ≥ 10.1, normal-vision ΔE ≥ 20.5); text tokens meet WCAG AA (≥ 4.5:1).
- **No figure computed in the browser.** Tables and KPIs show the server's text verbatim; charts only
  scale and format raw values for tooltips and axes.
- **Runs survive the browser.** Forecasts and comparisons run as server jobs; progress streams over
  server-sent events; Stop confirms at once and takes effect at the next fold; a reload reattaches.
- **Accessible by default.** Radix primitives, a skip link, focus rings, live progress, chart text
  summaries, real tables, reduced-motion support; axe runs on every page in both themes (Vitest and
  Playwright, the latter with colour contrast).
