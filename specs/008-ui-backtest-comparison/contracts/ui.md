# Contract: Streamlit page additions (`src/app/streamlit_app.py`)

This extends [006 ui.md](../../006-streamlit-forecast-ui/contracts/ui.md). Everything in that
contract stays valid. The page still holds no logic: it calls `src/app/service.py` and
`src/app/backtesting.py`.

## Sidebar: "Backtest settings" expander (below Run)

| Widget | Key | Values | Default |
|--------|-----|--------|---------|
| Signal mode radio | `bt_signal_mode` | Long / short · Long only | `backtest.yaml` |
| Dead band number (%) | `bt_dead_band` | 0 … `max_dead_band`·100, step `dead_band_step`·100 | `backtest.yaml`·100 |
| Fill radio | `bt_fill` | Next close · Next open | `backtest.yaml` |
| Cost per side number (%) | `bt_cost` | > 0 … `max_cost_per_side`·100, step `cost_step`·100 | `backtest.yaml`·100 |
| Reset button | `bt_reset` | `on_click` writes the `default_knobs()` values to the four keys | — |

- An invalid value shows `st.error` under the widget. `state.knobs` keeps the last valid knobs, and
  results keep using them (US3 scenario 4).
- A caption shows the fixed settings: missing-forecast policy and risk-free rate.

## Main area: `st.tabs(["Forecast", "Backtest", "Compare models"])`

**Forecast tab**: the 006 content, unchanged (`render_result`).

**Backtest tab** (needs `state.current`; otherwise it shows an info box saying "Run a forecast first")

1. Header: asset · model · target · h · scheme · backtest period (n days).
2. Equity chart (`key="bt_equity"`): `equity_net`, `equity_gross` and `bh_equity_net`. The ledger's
   `cumprod(1 + r)` starts at `1 + r₀`, so each series gets an anchor point of 1.0 at the price row
   before `description.start`. All three lines therefore start at 1.0 on the same date. The drawdown
   chart uses the same anchored series.
3. Drawdown chart (`key="bt_drawdown"`): net strategy and buy-and-hold.
4. Exposure chart (`key="bt_position"`): `position` as a step line in [−1, 1].
5. Summary table (`key="bt_summary"`): measure rows, columns Strategy net / Strategy gross /
   Buy-and-hold net / Buy-and-hold gross. NaN is shown as "n/a".
6. Settings line: `str(BacktestDescription)`, plus the counts of missing-forecast, undefined-return
   and open-fallback days. Notes from the description follow.
7. Downloads: "Ledger (CSV)" (`dl_bt_csv`) and "Backtest summary (JSON)" (`dl_bt_json`).
8. If the sidebar inputs differ from `state.current`, a caption says "Results are for the previous
   selections; press Run to update them" (006 behaviour).
9. On a `UserFacingError("backtest")`, the tab shows `show_error` and stays usable. The Forecast tab
   is untouched.

**Compare models tab**

1. Model multiselect (`cmp_models`): every `registry.selectable()` model is listed, all selected by
   default.
2. A caption with `estimate_comparison`: "About N fits (M models × F folds + naive); K reused". If
   it includes a slow model with walk-forward, the tab shows the 006 duration warning.
3. A "Compare models" button (`cmp_run`). It is disabled when validation finds issues, in
   `final_eval`, or while running.
4. While running: `st.progress` text "fold d / t (label)" and a Stop button (`cmp_stop`). When
   stopped, it shows "Comparison stopped — no results were saved."
5. Result (`state.current_comparison`):
   - a header with asset · target · h · scheme · evaluation (walk-forward, never the holdout) · the
     common period and day count. The constitution requires this for reported forecast metrics;
   - a Net/Gross radio (`cmp_basis`), net by default;
   - the leaderboard dataframe (`key="cmp_table"`), sortable by column, default order net Sharpe;
   - the overlay chart (`key="cmp_equity"`) with one net-equity line per row plus buy-and-hold;
   - failed models as `st.warning` lines;
   - a reuse caption;
   - downloads: "Leaderboard (CSV)" (`dl_cmp_csv`) and "Comparison (JSON)" (`dl_cmp_json`).
6. When the inputs differ from the shown comparison, a caption says "Results are for the previous
   selections".

## Behaviour

- Only Run and Compare fit models. A settings change recomputes only backtests and leaderboards,
  which are cached per `(request, knobs)`.
- Run and Compare share the `running` and `stopped` flags, so only one fit job runs at a time.
- In `final_eval`, both buttons are disabled and the 006 blocking notice is shown (FR-023).
