# Data Model: Backtest Engine (007)

Formulas are in [research.md](./research.md) (R2–R10); this file fixes names, types and validation.

## BacktestSettings (`configs/backtest.yaml`, frozen dataclass)

| Field | Type | Rule | Default |
|---|---|---|---|
| `cost_per_side` | float | `>= 0` | `0.001` |
| `signal_mode` | str | `long_short` \| `long_only` | `long_short` |
| `dead_band` | float | `>= 0`, log-return units | `0.0` |
| `fill` | str | `close_next` \| `open_next` | `close_next` |
| `missing_forecast` | str | `flat` \| `hold` | `flat` |
| `risk_free_rate` | float | annual, any real | `0.0` |
| `min_days` | int | `>= 2` | `60` |
| `annualization` | dict[str, int] | keys ⊇ every `calendar` used in `assets.yaml`; values `>= 1` | `{7d: 365, weekday: 252}` |

Unknown or missing keys raise `ConfigError("backtest.yaml: <key>: <reason>")`, as in `app.yaml`.
`with_overrides(**kw)` returns a validated copy (used by tests and later by the 008 UI).

## Forecast input

- **WalkForwardResult** (existing, 002): `records` (`fold, y_true, y_pred, [sigma, lower, upper],
  scored`, DatetimeIndex = target dates) and `description` (`asset, model, target, horizon,
  fold_spec, evaluation, ...`). `final_evaluation` returns the same type.
- **Price frame** (existing, 001 `load_series`): DatetimeIndex on the asset calendar with `close`
  and, new in this feature, `open_raw` (R7). Must contain every forecast target date and the decision
  row `d − h` of the first forecast; otherwise `BacktestError`.

## Ledger (`BacktestResult.ledger`, DataFrame, one row per backtest day)

| Column | Meaning |
|---|---|
| `close`, `open` | prices used (`open` NaN under `close_next`) |
| `forecast` | `y_pred` decided on this row (NaN if none) |
| `implied_move` | log-return implied move (R2) |
| `signal` | `s_k` after mode, band and missing policy |
| `position` | exposure held over this day's return (`P_t`; for open fill the exposure after the open, `E_t`), in `[−1, 1]` |
| `trade` | signed net exposure change over the row (exposure after the row's last fill − exposure before its first) |
| `traded` | absolute exposure traded on the row; equals `|trade|` except on an open-fill day with both an open trade and a forced close exit |
| `gross_return` | `g_t` |
| `cost` | `c · traded · (1 + g_t)` |
| `net_return` | `g_t − cost` |
| `equity_gross`, `equity_net` | cumulative products from 1 |
| `bh_position`, `bh_gross_return`, `bh_cost`, `bh_net_return`, `bh_equity_gross`, `bh_equity_net` | benchmark |
| `flag_missing_forecast`, `flag_undefined_return`, `flag_open_fallback` | bool |

Invariants (tested): `net_return == gross_return − cost`; `equity_net == cumprod(1 + net_return)`;
`|position| <= 1`; with `cost_per_side = 0`, net == gross; `trade` sums to 0 over the span (flat at
both ends).

## PerformanceSummary (`BacktestResult.summary`, DataFrame)

Index = measures; columns = `strategy_net`, `strategy_gross`, `buy_hold_net`, `buy_hold_gross`.
Measures: `total_return, annual_return, annual_vol, sharpe, max_drawdown, calmar, turnover,
n_rebalance_days, exposure_share, mean_abs_exposure, hit_rate, total_cost, n_days`. Undefined →
NaN. Turnover/exposure/hit rate are identical in gross and net columns.

## BacktestDescription (frozen dataclass)

`asset, model, target, horizon, start, end, n_days, validation_scheme, evaluation, fold_spec,
signal_mode, dead_band, fill, missing_forecast, cost_per_side, risk_free_rate, annualization_factor,
calendar, n_missing_forecast_days, n_undefined_return_days, n_open_fallback_days, notes`.
`notes` holds the "open prices are not spike-corrected" line under `open_next`. `to_dict()` gives
JSON-ready values; `__str__` a one-line label, as `RunDescription` does.

## BacktestResult (frozen dataclass)

`description: BacktestDescription`, `ledger: DataFrame`, `summary: DataFrame`.

## BacktestComparison (frozen dataclass)

`table: DataFrame` (rows = model labels incl. naive baseline, then `buy_and_hold`; columns =
`<measure>_net`, `<measure>_gross` for the headline measures), `results: dict[str, BacktestResult]`,
`baseline_label: str`.

## Errors

- `BacktestError(ValueError)`: inputs inconsistent (missing dates, mixed horizons, fewer than
  `min_days`, non-price-frame input).
- `ConfigError` (existing): bad `backtest.yaml`, or unmapped calendar.
