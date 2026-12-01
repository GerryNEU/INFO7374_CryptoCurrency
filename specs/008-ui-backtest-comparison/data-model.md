# Data Model: UI Backtest Tab and Model Leaderboard (008)

All entities live in `src/app/backtesting.py` unless noted otherwise. They reuse 006
(`RunRequest`, `RunResult`, `ValidationIssue`, `UserFacingError`), 007 (`BacktestSettings`,
`BacktestResult`, `BacktestComparison`) and 002 (`ComparisonResult`, `WalkForwardResult`,
`FoldPlan`).

## BacktestKnobs (frozen, hashable)

These are the trading-rule settings the user can change. One instance is shared by both tabs
(FR-021).

| Field | Type | Default | Validation |
|-------|------|---------|------------|
| `signal_mode` | str | `backtest.yaml signal_mode` | one of `SIGNAL_MODES` (`long_short`, `long_only`) |
| `dead_band` | float (fraction) | `backtest.yaml dead_band` | `0 ≤ x ≤ backtest_ui.max_dead_band` |
| `fill` | str | `backtest.yaml fill` | one of `FILLS` (`close_next`, `open_next`) |
| `cost_per_side` | float (fraction) | `backtest.yaml cost_per_side` | `0 < x ≤ backtest_ui.max_cost_per_side` (FR-007) |

- `default_knobs() -> BacktestKnobs`: built from the configuration. The reset button restores it.
- `validate_knobs(k) -> list[ValidationIssue]`: `field` is one of the four names.
- `to_settings(k) -> BacktestSettings`: calls `load_backtest_settings().with_overrides(...)`. The
  other fields (`missing_forecast`, `risk_free_rate`, `min_days`, `annualization`) stay as
  configured.

## BacktestUiSettings (`src/app/settings.py`, part of `AppSettings`)

| Field | Type | Meaning |
|-------|------|---------|
| `max_cost_per_side` | float | Upper bound for the cost input (fraction) |
| `cost_step` | float | Widget step (fraction) |
| `max_dead_band` | float | Upper bound for the dead-band input (fraction) |
| `dead_band_step` | float | Widget step (fraction) |

These are read from `configs/app.yaml → backtest_ui` (see [contracts/config_schema.md](./contracts/config_schema.md)).

## ScoredForecast (006, extended)

It gains one trailing optional field: `comparison: ComparisonResult | None = None`. This is the
`compare_models` result that `run_scored` already builds (model plus naive on `plan`). Reuse needs
it (FR-010a). The existing fields don't change.

## ComparisonRequest (frozen, hashable)

| Field | Type | Rule |
|-------|------|------|
| `ticker`, `start`, `end`, `target`, `horizon`, `scheme` | as in `RunRequest` | same normalisation (alias → canonical ticker, ISO dates) |
| `models` | `tuple[str, ...]` | non-empty subset of `registry.selectable()` keys, stored in registry order (deduplicated) |

- `validate_comparison(creq) -> list[ValidationIssue]`: runs the `RunRequest` checks for each field
  and adds `models` when the tuple is empty or holds an unknown or non-selectable key.
- `matching_run(creq, model) -> RunRequest`: returns the `RunRequest` with `model` set, used for
  reuse lookup.

## ComparisonRun (frozen)

This is the output of `run_comparison`, cached by `ComparisonRequest`.

| Field | Type | Meaning |
|-------|------|---------|
| `request` | ComparisonRequest | |
| `result` | `ComparisonResult` | naive plus every model that succeeded, on one `plan`; `table` comes from `comparison_table` |
| `failed` | `dict[str, str]` | model key → user-facing reason (FR-018) |
| `reused` | `tuple[str, ...]` | models whose forecasts came from a stored single-model run |
| `notes` | `tuple[str, ...]` | captured `UserWarning` texts, deduplicated |

**Invariants**
- `BASELINE_LABEL` is always in `result.results`.
- At least one chosen model is in `result.results`.
- Every result shares `result.plan`.

## Leaderboard (frozen)

This is the output of `leaderboard(run, prices, knobs)`, cached by `(ComparisonRequest, BacktestKnobs)`.

| Field | Type | Meaning |
|-------|------|---------|
| `request` | ComparisonRequest | the comparison the board belongs to (header and JSON export) |
| `table` | DataFrame | Index `label` holds **keys**: chosen model registry keys, `BASELINE_LABEL`, `buy_and_hold`. Display labels appear only in `measure_view` and the CSV `display` column. Columns: `{m}_net`, `{m}_gross` for every `TABLE_MEASURES` entry, `n_days`, `rmse, mae, mape, dir_acc, rmse_ratio` (NaN for buy-and-hold), `note`. Default order: `sharpe_net` descending, NaN last. |
| `backtests` | `BacktestComparison` | the 007 object (per-label `BacktestResult`, used for the equity overlay) |
| `period` | `(Timestamp, Timestamp, int)` | common backtest start, end and day count (FR-011, SC-005) |
| `knobs` | BacktestKnobs | the settings used |
| `description` | dict | the shared `BacktestDescription` fields (asset, target, horizon, scheme, signal mode, band, fill, missing policy, cost, risk-free rate, annualization factor, calendar) |
| `failed` | dict[str, str] | copied from `ComparisonRun` |

## Session state (page)

| Key | Type | Lifetime |
|-----|------|----------|
| `results` | `dict[RunRequest, RunResult]` | 006; unchanged |
| `backtests` | `dict[tuple[RunRequest, BacktestKnobs], BacktestResult \| UserFacingError]` | session |
| `comparisons` | `dict[ComparisonRequest, ComparisonRun]` | session; written only after `run_comparison` returns (FR-017) |
| `leaderboards` | `dict[tuple[ComparisonRequest, BacktestKnobs], Leaderboard \| UserFacingError]` | session |
| `current_comparison` | `ComparisonRequest \| None` | the comparison being shown |
| `knobs` | `BacktestKnobs` | the last *valid* knobs; an invalid input leaves it unchanged |

## State transitions (comparison)

```text
idle ──Compare──▶ running ──returns──▶ stored (comparisons[creq] = run; current_comparison = creq)
                     │
                     ├─ Stop / widget change ──▶ stopped (nothing stored; "Comparison stopped" notice)
                     └─ whole failure ─────────▶ error (UserFacingError shown; nothing stored)
```
