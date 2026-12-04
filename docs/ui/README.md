# Web UI (feature 013)

The primary front end of the project: a React single-page app (`web/`) over a FastAPI adapter
(`src/api/`). The Streamlit app (`src/app/streamlit_app.py`) stays as a fallback; both read their
figures from the same view layer (`src/app/views.py`), and a test runs the Streamlit page and checks
that it shows exactly the KPI texts the API returns.

Screenshots are taken on live Yahoo Finance data in development mode and are embedded in the final
report (section 8).

| Page | Screenshot |
|---|---|
| Overview: lead story, markets-at-a-glance box, coin panels, feature columns | ![](real/overview.png) |
| Forecast: KPIs vs naive, actual vs forecast with interval band, range presets, crosshair | ![](real/forecast.png) |
| Forecast, night edition | ![](real/forecast-night.png) |
| Direction classifier: scores, confusion matrix | ![](real/classifier.png) |
| Backtest: net/gross/buy-and-hold equity, drawdown, exposure panels synced on time and crosshair | ![](real/backtest.png) |
| Compare: Sharpe ranking, net equity overlay, sortable leaderboard | ![](real/compare.png) |
| Models: guideline equations, implementation notes, live settings | ![](real/models.png) |
| Findings: frozen holdout answers, equity, tables, provenance | ![](real/findings.png) |

## Design decisions

- **Financial-broadsheet style.** Paper-white pages, a centred serif masthead with a date line, a
  small-caps section nav between rules, serif headlines and decks (Source Serif 4), Inter with tabular
  figures for data, printed panels (hairline frame, strong top rule, square corners, no shadows), ink
  primary buttons, a "markets at a glance" data box. It is inspired by financial newspapers; it uses no
  newspaper's name, logo or licensed typefaces. A night edition is one click away.
- **Colour follows the entity.** Each model keeps one colour on every page (registry order); reference
  series (actual, naive, buy-and-hold) use neutral inks. The print palette passes the data-viz validator
  in both modes (adjacent CVD ΔE ≥ 9.8, normal-vision ΔE ≥ 18.5); text tokens meet WCAG AA (≥ 4.5:1).
- **No figure computed in the browser.** Tables and KPIs show the server's text verbatim; charts only
  scale and format raw values for tooltips and axes.
- **Runs survive the browser.** Forecasts and comparisons run as server jobs; progress streams over
  server-sent events; Stop confirms at once and takes effect at the next fold; a reload reattaches.
- **Accessible by default.** Radix primitives, a skip link, focus rings, live progress, chart text
  summaries, real tables, reduced-motion support; axe runs on every page in both editions (Vitest and
  Playwright, the latter with colour contrast).
