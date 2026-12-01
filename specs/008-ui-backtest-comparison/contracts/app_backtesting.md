# Contract: `src/app/backtesting.py` (service API, no Streamlit)

This module never imports Streamlit. It reaches models only through `src.models.registry`, and
backtests only through `src.strategy`. It loads no data: callers pass the `prices` frame (the cached
`load_data` output). Every failure the user should see is raised as `UserFacingError`, with
`step` ∈ {`config`, `input`, `fit`, `backtest`}. `config` covers `ensure_dev_mode` (holdout
unlocked) and configuration errors, as in `service.run`.

## Knobs

```python
default_knobs() -> BacktestKnobs
validate_knobs(knobs: BacktestKnobs, *, settings: AppSettings | None = None) -> list[ValidationIssue]
to_settings(knobs: BacktestKnobs) -> BacktestSettings          # raises UserFacingError("input") if invalid
```

## Single-model backtest (US1)

```python
backtest_run(result: RunResult, prices: pd.DataFrame, knobs: BacktestKnobs) -> BacktestResult
```

- The forecast is `result.scored.records["y_pred"]`. `asset`, `target` and `horizon` come from
  `result.request`. `meta = {"model": request.model, "validation_scheme": request.scheme,
  "evaluation": scored.description.evaluation, "fold_spec": scored.description.fold_spec}`.
- No model is fitted (FR-002). It is checked with a model whose `fit` raises.
- `BacktestError` → `UserFacingError("backtest", <cause> + fix hint)`. For too few days, the hint
  is "choose a longer date range or the walk-forward scheme" (FR-008).

## Comparison (US2)

```python
validate_comparison(creq: ComparisonRequest, *, settings: AppSettings | None = None) -> list[ValidationIssue]
estimate_comparison(creq, *, settings=None, runs: Mapping[RunRequest, RunResult] = {}) -> ComparisonEstimate
    # ComparisonEstimate(n_folds: int | None, n_fits: int | None, reused: tuple[str, ...], slow: tuple[str, ...])
run_comparison(creq: ComparisonRequest, df: pd.DataFrame, *, on_fold: OnFold | None = None,
               settings: AppSettings | None = None, model_overrides: ModelOverrides | None = None,
               runs: Mapping[RunRequest, RunResult] = {}) -> ComparisonRun
```

`run_comparison` works in this order:

1. `ensure_dev_mode()`. If it fails, raise `UserFacingError("config")`. Then run
   `validate_comparison`. An issue raises `UserFacingError("input")`.
2. `plan = make_folds(df.index, make_fold_spec(h, **_fold_overrides(...)))`. The plan is built
   exactly as `run_scored` builds it.
3. Reuse: for each chosen model `m`, if `runs[matching_run(creq, m)]` exists and its
   `scored.plan == plan` and `scored.comparison` is set, take its `WalkForwardResult` for `m`. The
   naive result is taken from the first reused run.
4. Naive (when not reused): `walk_forward(NaiveForecaster(target, h), df, plan=plan, label=BASELINE_LABEL)`.
   If it fails, the whole comparison raises `UserFacingError("fit")`.
5. Each remaining model, in registry order: `walk_forward(registry.build(m, target, h, **overrides[m]),
   df, plan=plan, label=m)`. An `Exception` adds an entry `failed[m] = to_user_error(exc).message`.
   A `BaseException` (stop or rerun) propagates and nothing is returned.
6. No chosen model succeeded → `UserFacingError("fit", "every model failed: …")`.
7. `ComparisonResult(table=comparison_table(results), results, plan, BASELINE_LABEL)`.

`on_fold` gets `FoldProgress(label, fold, done, total)`, with `done` and `total` counted across all
fits actually run. Reused models are excluded, and so is the naive baseline when it is reused. So
`total == estimate_comparison(...).n_fits`, where
`n_fits = n_folds × (chosen models not reused + (0 if naive reused else 1))`.

## Leaderboard (US2/US3)

```python
leaderboard(run: ComparisonRun, prices: pd.DataFrame, knobs: BacktestKnobs) -> Leaderboard
NAIVE_NOTES: Mapping[str, str]            # target -> note (research R6)
measure_view(lb: Leaderboard, basis: Literal["net", "gross"]) -> pd.DataFrame   # display columns only
```

- `backtest_comparison(run.result, prices, settings=to_settings(knobs))`, then the forecast metrics
  are joined from `run.result.table` and the notes are added. `Leaderboard.table` is indexed by
  **keys**: registry keys, `BASELINE_LABEL` and `buy_and_hold`. Display labels are applied only by
  `measure_view` and `leaderboard_csv`, in a `display` column. A `BacktestError` raises
  `UserFacingError("backtest")`.
- Invariant (FR-021): for each model label, the leaderboard's `*_net` and `*_gross` values equal
  `backtest_run` on a matching stored run with the same knobs.

## Exports

```python
leaderboard_csv(lb: Leaderboard) -> str      # one row per label: every column plus period_start, period_end (ISO dates)
comparison_json(lb: Leaderboard) -> str      # {request, settings, period, rows, failed}; NaN -> null
```

The single backtest reuses `src.strategy.ledger_csv` and `summary_json` as they are.

## `src/validation/compare.py` (refactor)

```python
comparison_table(results: Mapping[str, WalkForwardResult], baseline_label: str = BASELINE_LABEL) -> pd.DataFrame
```

This is the table code that is currently inline in `compare_models`, moved out. `compare_models`
calls it, and its output must not change (test: equal frames).
