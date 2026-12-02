# Contract: Streamlit page (`src/app/streamlit_app.py`)

> Extended by spec 008 ([contracts/ui.md](../../008-ui-backtest-comparison/contracts/ui.md)): the main area
> is now the tabs Forecast | Backtest | Compare models. The content below is the Forecast tab. A
> "Backtest settings" sidebar expander sits below Run.

Entry point: `streamlit run src/app/streamlit_app.py`. The page holds no forecasting logic; it calls
[app_service.md](./app_service.md) only.

## Layout

**Sidebar (inputs, top to bottom)**

| Widget | Key | Values | Default |
|--------|-----|--------|---------|
| Asset select | `asset` | 11 assets as "Name (TICKER)", grouped order from `assets.yaml` | `default_asset` |
| Start date | `start` | any date | `default_dates()[0]` |
| End date | `end` | any date (inclusive) | `default_dates()[1]` |
| Model select | `model` | `registry.selectable()` labels | first entry (GARCH) |
| Target radio | `target` | Price / Log return | Log return |
| Horizon select | `horizon` | `allowed_horizons` | `experiment.horizon` |
| Scheme radio | `scheme` | Walk-forward / Quick (single split) | `default_scheme` |
| Run button | `run` | disabled while validation issues exist or a run is in progress | — |
| Stop button | `stop` | shown only while running | — |

Validation issues appear directly under the input they belong to (FR-008). Before a walk-forward
run, a caption shows "N folds × 2 models" and, for `slow_models`, a warning that the run may take
a minute or more (FR-015a).

**Main area (after a successful run)**

1. Header line: asset, model, target, horizon, scheme, actual date range (ui-polish: a short
   subheader plus a row of chips), followed by KPI cards (RMSE and MAE vs naive, directional
   accuracy, test rows).
2. Scored chart (Plotly): actual line, forecast line, shaded `lower..upper` band when present,
   naive baseline as a thin dashed line (toggle). Units follow the target (FR-017, FR-018).
3. Metrics table: model and naive rows, RMSE, MAE, MAPE (price only), directional accuracy, ratio
   to baseline (FR-019).
4. "Forecast past the end date (unscored)" box: target date, value, interval; a small separate
   chart of the last 60 actuals plus the single forward point with its interval. No metrics here
   (FR-013).
5. Report block (expander, collapsed by default since ui-polish): every RunReport field (FR-020).
6. Downloads: "Forecasts (CSV)", "Report (JSON)" (FR-021).
7. Data-quality expander: rows used, corrected spikes, dropped rows, holdout truncation (FR-022).
8. Notes: captured model warnings.

## Behaviour

- Nothing is fitted until Run (FR-009). Changing inputs after a run keeps the last result visible
  and marks it "results are for the previous selections".
- While running: `st.progress` with "fold d / t (label)" per fold (FR-015); Stop interrupts at the
  next fold boundary; then the page shows "Run stopped — no results were saved" above the previous
  result (FR-015b).
- A request already in `session_state["results"]` is shown immediately with no refit (FR-014a).
- `load_data` is wrapped in `st.cache_data` (constitution).
- In `final_eval` mode the page shows a blocking notice and disables Run (research R8).
- Errors render with `st.error(f"{step}: {message}")` plus the hint; no `st.exception`, no
  traceback (FR-023).
