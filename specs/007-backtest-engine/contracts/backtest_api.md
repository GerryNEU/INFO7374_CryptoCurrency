# Contract: `src/strategy` public API (007)

Consumers: 008 (UI tab, leaderboard), 009 (report), notebooks. All functions are pure: no network,
no file reads besides `configs/backtest.yaml` and `configs/assets.yaml`, no global state.

```python
from src.strategy import (
    BacktestSettings, load_backtest_settings,
    run_backtest, backtest, backtest_comparison,
    BacktestResult, BacktestComparison, BacktestDescription, BacktestError,
    ledger_csv, summary_json,
)
```

## `load_backtest_settings(config_dir=None) -> BacktestSettings`
Reads `backtest.yaml` from `resolve_config_dir(config_dir)`; validates against
[config_schema.md](./config_schema.md) and checks every `assets.yaml` calendar is mapped.
Raises `ConfigError`.

## `run_backtest(forecast, prices, *, asset, target, horizon, settings=None, meta=None) -> BacktestResult`
Low-level entry used by tests.
- `forecast`: `pd.Series` of `y_pred` indexed by target date (subset of `prices.index`).
- `prices`: frame with `close` (and `open_raw` when `settings.fill == "open_next"`).
- `target`: `"price"` | `"log_return"`; `horizon >= 1`.
- `meta`: optional mapping for description fields not derivable here (`model`,
  `validation_scheme`, `evaluation`, `fold_spec`); defaults `"unknown"`.
- Raises `BacktestError` on unknown dates, decision row before `prices` start, fewer than
  `settings.min_days` days, or missing `open_raw` under `open_next`.

## `backtest(result: WalkForwardResult, prices, *, settings=None) -> BacktestResult`
Takes `records["y_pred"]` and fills `meta` from `result.description`
(`model`, `fold_spec["scheme"]`, `evaluation`). Accepts walk-forward and final-holdout results alike.

## `backtest_comparison(comparison: ComparisonResult, prices, *, settings=None) -> BacktestComparison`
Backtests every entry in `comparison.results` (naive baseline included) with the same settings.
Raises `BacktestError` if horizons or backtest spans differ. `table` row for each label equals the
single-model `backtest()` summary (tested); last row is `buy_and_hold`.

## Exports
- `ledger_csv(result) -> str`: ledger with a leading `date` column (ISO), full float precision.
- `summary_json(result) -> str`: `{"description": {...}, "summary": {measure: {column: value}}}`,
  NaN as `null`.
Re-reading both reproduces the ledger and summary exactly (round-trip test).

## Guarantees (tested)
1. **No look-ahead**: for any row *t*, changing prices at rows `> t` and forecasts **decided** at
   rows `>= t` (target rows `>= t + h`) leaves `position`, `trade`, `gross_return`, `cost`,
   `net_return` and equity at every row `<= t` unchanged. (A decision made at *t* first trades at
   *t + 1*; spec FR-007.) Covered for h ∈ {1, 5, 10} and both fills.
2. **Costs**: `cost == c · |trade| · (1 + gross_return)`; zero cost ⇒ net == gross.
3. **Annualization**: factor = `settings.annualization[asset.calendar]`.
4. **Determinism**: identical inputs ⇒ identical outputs.
