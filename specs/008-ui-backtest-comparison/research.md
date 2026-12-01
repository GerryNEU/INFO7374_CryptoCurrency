# Research: UI Backtest Tab and Model Leaderboard (008)

Technical Context had no open questions. The decisions below settle the design points that the spec
leaves to the plan.

## R1. Layout: tabs in the main area

- **Decision**: The main area becomes `st.tabs(["Forecast", "Backtest", "Compare models"])`. The
  Forecast tab holds the existing 006 content unchanged. The trading-rule settings sit in a sidebar
  expander, "Backtest settings", under the 006 inputs.
- **Rationale**: Tabs keep 006's view intact (FR-001). The roadmap calls this "a backtest tab".
  Sidebar settings make it obvious that one panel drives both tabs (clarification 4). Streamlit runs
  every tab's body on each rerun, so the backtest exists as soon as the run does: one click on the
  tab shows it (SC-001).
- **Alternatives**: Separate pages (`pages/`) lose the shared sidebar state and need multipage
  plumbing. Stacked sections make the page very long. A compute-on-button backtest adds a needless
  click.

## R2. Single-model backtest uses `run_backtest`, not `backtest`

- **Decision**: `backtest_run(result, prices, knobs)` calls
  `run_backtest(result.scored.records["y_pred"], prices, asset, target, horizon, settings, meta)`.
  `meta` carries `validation_scheme = RunRequest.scheme` (`walk_forward` / `quick_split`) and the
  006 run's `evaluation` and `fold_spec`.
- **Rationale**: `backtest(WalkForwardResult)` takes its scheme from `fold_spec["scheme"]`. For a
  quick split that is `expanding`, which would mislabel the result. The constitution requires the
  validation scheme to be reported correctly. `records["y_pred"]` is exactly the series that
  `backtest()` would use.
- **Alternatives**: Patching the description after the fact (the dataclass is frozen and the copy
  is error-prone). Changing the 007 engine (out of scope).

## R3. Prices passed to the engine

- **Decision**: `prices` is the cleaned frame from the page's cached `load_data(ticker, start, end)`.
  This is the same frame the run used. It has `close`, and `open_raw` for the open fill.
- **Rationale**: FR-002 (same data) and FR-023 (`load_series` already cuts at the holdout). No new
  data path. Because of `st.cache_data`, the page doesn't download again.

## R4. Comparison runs models one at a time on a shared plan

- **Decision**: `run_comparison` builds the plan once, with `make_folds(df.index,
  make_fold_spec(h, **_fold_overrides(...)))`. It then calls `walk_forward(model, df, plan=plan,
  label=...)` for the naive baseline first and then for each chosen model, catching `Exception`
  per model. The table comes from `comparison_table(results)`, which is extracted from
  `compare_models` as a pure refactor. The result is a `validation.ComparisonResult`, so
  `strategy.backtest_comparison` can consume it unchanged.
- **Rationale**:
  - `compare_models` aborts on the first failure, but FR-018 needs the other models to survive.
  - Reuse (FR-010a) needs a per-model skip.
  - Running naive first means a broken data setup fails fast, before any slow fit.
  - Catching only `Exception` lets Streamlit's stop/rerun exceptions pass through, as `service.run`
    already does (FR-017).
- **Alternatives**: Wrapping `compare_models` in a retry loop (wasted fits). A `skip_errors` flag on
  `compare_models` (changes a merged API that 002 tests pin).
- **Whole-comparison failure**: data loading fails, the naive baseline fails, or every chosen model
  fails. Then a `UserFacingError` is raised and nothing is stored.

## R5. Reuse of a finished single-model run (FR-010a)

- **Decision**: `ScoredForecast` gets an optional field `comparison: ComparisonResult | None = None`.
  `run_scored` already builds it, so this costs nothing. `run_comparison(..., runs=state.results)`
  looks for a `RunRequest` with the same ticker, dates, target, horizon and scheme for each chosen
  model. It takes that run's `WalkForwardResult` (and its naive) only when `scored.plan == plan`
  (folds tuple, spec and n_rows equal).
- **Rationale**: Comparing plans exactly is what makes reuse safe: same rows, same folds, same seed
  path. A trailing default field keeps existing positional constructions working
  (`tests/app/test_report.py`).
- **Model overrides**: the session uses one `MODEL_OVERRIDES` mapping for both paths, so a
  reusable run was fit with the same hyperparameters.

## R6. Leaderboard = `backtest_comparison` plus forecast metrics plus notes

- **Decision**: `leaderboard(cmp_result, prices, knobs)` calls `backtest_comparison` and joins the
  forecast columns from `cmp_result.table` (`rmse, mae, mape, dir_acc, rmse_ratio`) by label. It
  adds a `note` column: the naive row gets the note for the current target (clarification 3),
  buy-and-hold gets "benchmark", and model rows are empty. Failed models are not rows; they are
  listed separately in `failed`. The default
  order is `sharpe_net` descending with NaN last. The view toggles between `_net` and `_gross`
  columns. `st.dataframe` provides click-to-sort (FR-014).
- **Rationale**: This reuses 007's span check (SC-005) and measures (SC-003) as they are.
- **Naive notes**: price target → "never trades: forecast equals today's price, so the implied move
  is 0". log return → "momentum: trades the sign of the last h-day return".

## R7. Trading-rule knobs and validation

- **Decision**: a frozen, hashable `BacktestKnobs(signal_mode, dead_band, fill, cost_per_side)`.
  - `default_knobs()` reads `backtest.yaml`.
  - `validate_knobs()` returns `ValidationIssue`s for `cost_per_side <= 0`,
    `cost_per_side > backtest_ui.max_cost_per_side`, `dead_band < 0` and
    `dead_band > backtest_ui.max_dead_band`.
  - `to_settings(knobs)` calls `BacktestSettings.with_overrides`. `missing_forecast`, `risk_free_rate`
    and `min_days` stay as configured.
  - Widgets show cost and dead band in **percent**. The service converts.
- **Rationale**: FR-007 and FR-020. The constitution requires bounds and steps to be configured,
  not literals. `with_overrides` already exists for this purpose. On an invalid value the last
  valid result stays shown (US3 scenario 4).

## R8. Session state and cache keys

- **Decision**:
  - `state.backtests: dict[(RunRequest, BacktestKnobs), BacktestResult | UserFacingError]`
  - `state.comparisons: dict[ComparisonRequest, ComparisonRun]`
  - `state.leaderboards: dict[(ComparisonRequest, BacktestKnobs), Leaderboard | UserFacingError]`

  Backtest refusals (for example too few days) are cached as the error, so they aren't recomputed
  on every rerun.
- **Rationale**: FR-022 (reuse identical inputs and settings). Only forecasts are expensive.
  Backtests are cheap but cached anyway, to keep reruns snappy.

## R9. Progress, stop and fit estimate for the comparison

- **Decision**: `estimate_comparison(creq, settings, runs)` returns `(n_folds, n_fits, reused)`.
  That is the folds from `estimate_folds`, times (chosen models not reused + 1 for naive unless it
  is reused). The page shows "About N fits" and, when a `slow_models` member is included with
  walk-forward, the 006 duration warning. Progress uses an `on_fold` callback, re-based across
  models as `compare_models` does. The text is "model k / m (label) · fold d / t". Stop reuses 006's
  `running`/`stopped` pattern: the comparison result is written to state only after
  `run_comparison` returns.

## R10. Exports

- **Decision**:
  - Backtest: `ledger_csv` and `summary_json` from 007, used as they are (FR-009).
  - Comparison: `leaderboard_csv(lb)`, with every net and gross column, the forecast metrics and
    the notes.
  - `comparison_json(lb)`: `{request, settings (BacktestDescription fields shared by all rows),
    period, rows: {label: {measures…}}, failed: {label: reason}}`, with NaN written as null
    (FR-019, SC-006).
