# Contract: Web UI (`web/`)

The browser displays view models from the API. It may parse dates, map `color_key` to theme
colours, sort tables by raw `value`, and validate input shape for usability, but it never computes a
figure shown as a result (FR-019). Displayed numbers are the server's `text`.

## Routes and URL state

| Route | Page | URL query |
|---|---|---|
| `/` | Overview | — |
| `/forecast` | Forecast | `ticker, start, end, model, target, horizon, scheme` |
| `/backtest` | Backtest | run inputs + `signal_mode, dead_band, fill, cost_per_side, min_confidence` |
| `/compare` | Compare models | run inputs (minus model) + `models` (comma list) + knobs + `basis` |

Missing query values fall back to `/api/meta` defaults. Quick-start on an Overview card navigates to
`/forecast?ticker=<coin>` with the other defaults. Reload restores the page from the URL plus
`GET /api/jobs/current`.

## Layout

```text
┌ Top bar: product mark · Overview / Forecast / Backtest / Compare · job pill · theme toggle ┐
├ Input rail (≥1280 px fixed, <1280 px drawer) ─┬─ Workspace ─────────────────────────────────┤
│ Coin · Dates · Model (+note) · Target         │ Header chips · notices                     │
│ Horizon · Scheme · fold estimate · warnings   │ KPI strip (count-up)                       │
│ [Run] / [Stop]                                │ Main chart (crosshair, zoom, pan)          │
│ Backtest settings (Backtest/Compare routes)   │ Tables · secondary charts · exports        │
└───────────────────────────────────────────────┴────────────────────────────────────────────┘
```

The job pill (top bar) shows the active job's progress from any page and links to it.

## Components (by page)

- **Overview**: `CoinCard` × 5 (name, ticker, latest close, signed change with tone, sparkline,
  Quick start); per-card skeleton and per-card error.
- **Forecast**: `RunHeader`, `HoldoutNotice`, `KpiStrip`, `ForecastChart` (actual, forecast, band,
  naive toggle), `MetricsTable`, `ForwardPanel` (text + mini chart), `HowToRead`, `ReportDrawer`
  (JSON viewer), `DataQuality`, `Notes`, `ExportButtons`. Classifier: `ScoresTable`,
  `ConfusionMatrix`, `CollapseWarning`, no chart.
- **Backtest**: `BacktestSettings` (segmented signal & fill, numeric dead band, cost, min
  confidence with bounds/steps from meta, Reset), `KpiStrip`, `SyncedPanels` (equity / drawdown /
  exposure share time range and crosshair), `SummaryTable`, `SettingsLine`, exports.
- **Compare**: `ModelPicker` (multi-select chips), `CompareEstimate`, Run/Stop, `KpiStrip`,
  `BasisToggle`, `SharpeBars`, `LeaderboardTable` (sortable, best row highlighted, references muted,
  expandable notes), `EquityOverlay`, failed/reused notices, exports.

## Behaviour rules

| Rule | Spec |
|---|---|
| Validation call debounced 250 ms after the last edit; errors render under the field they name (`field` → control map identical to the Streamlit `slots`) | FR-002, SC-003 |
| Run disabled while issues exist, while `holdout.locked`, or while a job is active (button shows Stop instead) | FR-004, FR-009 |
| Result marked stale (badge + dimmed workspace) when URL inputs ≠ shown result's request | FR-008 |
| Knob edits re-query the backtest/leaderboard (debounced 250 ms); never call `/api/runs` | FR-015 |
| Stop → optimistic "Stopped — nothing saved" toast as soon as the 202 arrives | SC-004 |
| SSE lost → "Connection lost, reconnecting…" banner; on reconnect fetch `/api/jobs/current` | edge case |
| Non-finite values arrive as `text: "n/a"` / gaps in series; never drawn as 0 | edge case |

## Visual system

Financial-broadsheet style (changed on 2026-12-04 at the user's request; the original dark
"trading terminal" design is in git history).

- Tokens (CSS variables) in `web/src/theme/tokens.css`: `bg`, `surface`, `surface-raised`, `border`,
  `rule`, `ink`, `ink-muted`, `accent` (ink, for primary actions), `accent-contrast`, `accent-ink`
  (link blue), `pos`, `neg`, `warn`; paper (default, light) and night (dark) sets. Charts read the same
  tokens; the model series palette is keyed by registry key plus reference keys.
- Type: Source Serif 4 for the masthead, headlines, decks and section titles; Inter (tabular figures)
  for UI and data; small-caps sans section labels.
- Shape: printed panels (hairline frame, 2 px top rule, 2 px corners, no shadows); double rule above the
  footer; masthead with date line and a sticky section nav between rules.
- No third-party newspaper name, logo or licensed typeface is used.
- Motion: KPI count-up ≤ 600 ms, page fade ≤ 200 ms, skeleton shimmer; all disabled under
  `prefers-reduced-motion`; every navigation starts at the top of the page.
- Accessibility: Radix primitives for every interactive control; visible focus ring; WCAG 2.1 AA
  contrast for text in both themes; charts have a text summary (`aria-label` with range and last
  values) and tables are real `<table>` elements.

## Front-end tests (`web/src/**/*.test.tsx`, `web/e2e/`)

- Components render fixture view models (generated by `tests/api`) and show `text` verbatim.
- Field errors appear under the right control; Run disabled states.
- Stale badge appears when an input changes after a result.
- Theme toggle persists across reload; charts switch palette.
- `vitest-axe` on every page component in both themes.
- e2e (Playwright, live API on fixture data): Overview → quick start → run → backtest → compare;
  stop mid-run; reload mid-run reattaches; `@axe-core/playwright` reports no serious/critical issues.
