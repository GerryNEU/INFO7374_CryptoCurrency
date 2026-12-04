# Contract: View layer (`src/app/views.py`, `src/app/formatting.py`, `src/app/copy.py`)

Framework-free (no `streamlit`, no `plotly` import; a test enforces it). Inputs are existing service
results; outputs are JSON-ready dicts (see data-model.md *View models*). Both front ends consume
these functions: the API returns them as-is, the Streamlit page reads their raw values and texts to
fill its widgets. Adding this layer changes no figure.

## `formatting.py` (moved from `theme.py`, behaviour unchanged)

`finite(x)`, `num(x, digits=4)`, `pct(x, digits=1, signed=False)`, `fixed(digits)`, `count(x)`,
`pp_delta(a, b, against, digits=1)`, `ratio_delta(ratio, against, digits=1)`,
`diff_delta(a, b, against, digits=2)`, `same_as(against)`, `tone(x) -> "pos"|"neg"|None`.
`theme.py` imports these names so existing callers and `tests/app/test_theme.py` keep working.

## `copy.py`

`TARGET_LABELS`, `SHOWN_TARGETS`, `SCHEME_LABELS`, `METRIC_LABELS`, `SIGNAL_LABELS`, `FILL_LABELS`,
`SUMMARY_COLUMNS`, `MODEL_NOTES`, `HOW_TO_READ`, `CLASS_SCORE_LABELS`, `CLASS_NAMES`, `STALE`,
holdout and empty-state messages — moved verbatim from `streamlit_app.py`.

## Builders

```python
cell(value, fmt, *, tone=None) -> Cell
table(df, *, cols=None, rows=None, signed_cols=(), signed_rows=(), highlight=None, muted=()) -> Table
    # same arguments as theme.table, returns a Table instead of a Styler

header(result) -> {title, chips: [str]}
holdout_notice(request, quality) -> str | None

forecast_kpis(result) -> [Kpi]             # RMSE, MAE, Directional accuracy, Test rows
forecast_view(result) -> ForecastView
classification_view(result) -> ClassificationView

equity_series(b, prices) -> DataFrame      # anchored_equity, moved
drawdown_series(b, prices) -> DataFrame    # eq / eq.cummax() - 1 on [Strategy net, Buy-and-hold]
backtest_kpis(b) -> [Kpi]                  # Net total return, Net Sharpe, Max drawdown, Hit rate, Costs paid
summary_table(b) -> Table                  # summary_display, moved
settings_line(b) -> str                    # moved
backtest_view(result, b, prices, knobs) -> BacktestView

compare_kpis(lb) -> [Kpi]
leaderboard_table(lb, basis) -> Table      # best row = max Sharpe excluding buy-and-hold
sharpe_ranking(lb, basis) -> [{key, label, value: Cell, reference: bool}]   # sorted best first
overlay_series(lb, prices) -> [Series]     # net equity per label + buy-and-hold
leaderboard_view(run, lb, prices, basis) -> LeaderboardView
```

## View shapes

```text
ForecastView {
  kind: "forecaster", header, holdout_notice, kpis: [Kpi], how_to_read: [str],
  chart: {target, y_format: "pct"|"price", series: [actual, forecast, naive(hidden), band?]},
  metrics: Table,
  forward: {target_date, origin_date, y_pred: Cell, lower: Cell|null, upper: Cell|null,
            text, fit_text, tail: Series, marker: Series},
  report: object, data_quality: {summary_text, corrected: Table|null, dropped: Table|null},
  notes: [str]
}
ClassificationView {
  kind: "classifier", header, band_text, holdout_notice, info_text, collapse_warning: str|null,
  kpis: [Kpi], scores: Table, confusion: {labels:[down,flat,up], counts:[[int]], max:int},
  report: object, notes: [str]
}
BacktestView {
  header, kpis: [Kpi], how_to_read, equity: [Series], drawdown: [Series], exposure: Series,
  summary: Table, settings_line, notes: [str]
}
LeaderboardView {
  header, chips, kpis: [Kpi], how_to_read, basis, caption, sharpe: [...], table: Table,
  overlay: [Series], failed: [{key,label,message}], reused: [label], notes: [str]
}
```

`Kpi.delta.good` encodes `st.metric`'s `delta_color`: `inverse` metrics (RMSE, MAE) are good when
the delta is negative; `same as …` deltas have `direction: "same"` and `good: null`.

## Parity tests (`tests/app/test_views.py`)

- For fixture runs (forecaster walk-forward, forecaster quick split, classifier) every `Cell.text`
  equals what the Streamlit page displays for that cell (same formatter, same value), and every
  KPI value/delta text equals the arguments the page passes to `st.metric`.
- `equity_series`, `drawdown_series` equal the previous page helpers on the fixture backtest.
- `leaderboard_table(lb, basis)` best row equals the previous `leaderboard_table` highlight.
- No `NaN`/`inf` anywhere in a serialised view (`json.dumps(view, allow_nan=False)` succeeds).
- Module imports neither `streamlit` nor `plotly`.
