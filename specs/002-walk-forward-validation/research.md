# Phase 0 Research: Walk-Forward Validation with Purge Gap

Each entry is recorded as **Decision**, then **Rationale**, then **Alternatives considered**.
Nothing in this feature needs a new dependency. Every decision builds on the feature-001 code in
`src/models/base.py`, `src/config.py`, `src/data/holdout.py` and `src/data/loader.py`.

## R1. Fold arithmetic (positions, not dates)

- **Decision**: folds are computed on integer row positions `0..n-1` of the input frame. A fold
  is then given dates by looking those positions up in the frame's index. For fold `k`
  (0-based), with `g` = purge gap, `s` = step, `m` = test size:

  | Scheme | train | purge | test |
  |---|---|---|---|
  | expanding (min train `T`) | `[0, T + k·s)` | `[T + k·s, T + k·s + g)` | `[T + k·s + g, min(T + k·s + g + m, n))` |
  | rolling (window `W`) | `[k·s, k·s + W)` | `[k·s + W, k·s + W + g)` | `[k·s + W + g, min(k·s + W + g + m, n))` |

  Folds are generated while the test start is `< n`. The last fold is kept when its test length
  is at least `ceil(min_last_test_fraction · m)`. Otherwise it is dropped and recorded in
  `FoldPlan.dropped_last`.

  Check against spec US1 scenario 1 (n = 1000, T = 500, m = s = 50, g = 1): the test starts are
  501, 551, …, 951. Fold 9 has test `[951, 1000)`, which is 49 rows. 49 ≥ ceil(0.5 · 50) = 25,
  so it is kept and there are 10 folds.
- **Rationale**: the spec counts every size in rows of the series' own calendar (Edge Cases:
  Calendar). Position arithmetic gives that directly for BTC (7-day) and FX (weekday) series,
  with no calendar logic. It also makes the ordering invariant of FR-002 easy to prove.
- **Alternatives considered**: date-based windows (e.g. "365 days") were rejected. They give
  different row counts for 7-day and weekday assets, and they contradict the spec's row-count
  rule. scikit-learn's `TimeSeriesSplit` was rejected. It has a `gap` but no rolling-window
  start, no minimum last window and no fold cap, and it would add a dependency for about
  30 lines of arithmetic.

## R2. What the model sees: fit frame and forecast frame

- **Decision**: for each fold the runner calls:
  - `model.fit(df.iloc[train])`
  - `model.predict(df.iloc[purge.start : test.stop])`, which is the purge rows followed by the
    test rows.

  The first `g` forecast rows (the purge rows) are discarded. Only the test rows are kept and
  scored (FR-004). Both frames are deep copies, so a model cannot change the caller's frame.
- **Rationale**: the feature-001 contract allows the forecast for row *i* of `test_df` to use
  rows at positions `≤ i − h`. Because `g ≥ h`, the first test row (position `g`) may use purge
  rows only. This matches the clarified rule that purge rows are observed history (spec
  Clarifications, FR-004). Rows after the fold's test window are never passed to the model, so
  a model cannot see them through the runner.
- **Alternatives considered**:
  - Passing only the test rows was rejected. The model would lose the purge rows it is allowed
    to see, and the naive baseline would fall back to a stale training value for the first `h`
    test rows.
  - Passing the full series and masking it was rejected. It hands future rows to the model and
    relies on the model behaving well.

## R3. A fresh model per fold

- **Decision**: the public functions accept a **model template**, which is an *unfitted*
  `BaseForecaster` instance. The runner calls `copy.deepcopy(template)` for each fold. A fitted
  template is rejected with `ValueError`.
- **Rationale**: FR-007 requires a fresh, unfitted instance per fold. The template's
  constructor arguments (target, horizon, hyperparameters) already describe the model
  completely. Deep-copying an unfitted object is cheap, and it means no factory boilerplate in
  notebooks or the UI.
- **Alternatives considered**: a zero-argument factory callable is more flexible but makes
  every caller write a lambda. Reconstructing with `type(m)(m.target, m.horizon, **m.hyperparams)`
  was rejected because it breaks for any model whose constructor takes other arguments.

## R4. Where preprocessing is fitted (FR-008)

- **Decision**: the runner fits **no** transforms. Each model fits its own data-dependent
  preprocessing (e.g. `StandardScaler`) inside `fit(train_df)`, which by R2 holds only the
  fold's training rows. The runner tests prove this with a spy model that records the index of
  every frame passed to `fit` and `predict`.
- **Rationale**: with this design, a transform can only ever be fitted on training rows.
  Fitting it in the runner would mean a second preprocessing API next to the model contract,
  which Constitution III forbids for consumers.
- **Alternatives considered**: a `preprocess=` pipeline argument on the runner was rejected.
  It duplicates the model's own responsibility and adds a second place where a transform could
  be fitted on the wrong window.

## R5. Walk-forward leakage check (FR-018, SC-002)

- **Decision**: `check_walk_forward_leakage(template, df, *, fold=None, prepare=None,
  seed=None, overrides...)` (the full signature is in contracts/validation_api.md):
  1. Builds the fold plan from the unperturbed `df` and picks fold `k` (by default the middle
     fold that has at least one later row).
  2. Runs walk-forward on `prepare(df)`, where `prepare` defaults to the identity.
  3. Perturbs every numeric value in rows after fold `k`'s test window. The noise is seeded from
     config and scaled by `|value| + 1`, the same as `check_conformance`, so every value
     changes, including zeros.
  4. Runs walk-forward on `prepare(perturbed)` with the **same fold plan**.
  5. Raises `AssertionError` if any forecast for folds `0..k` differs by more than 1e-12. The
     message names the fold, the date and both values.

  `prepare` is the hook for whole-series feature building, which is where real walk-forward
  leakage comes from. A leaky test case uses a centred rolling mean, or a feature built with
  `shift(-1)`, inside `prepare`, plus a model that reads that feature. That case must fail in
  100% of seeded trials. The naive baseline with the identity `prepare` must pass.
- **Rationale**: R2 already stops a model from reading rows after its fold through the
  runner. The leaks that remain are (a) runner bugs, such as a wrong slice or fitting on the
  full frame, and (b) feature engineering applied to the whole series before folding. The check
  catches both, because it compares forecasts from the full pipeline.
- **Alternatives considered**: perturbing only inside the runner, with no `prepare` hook, was
  rejected. A runner that slices correctly would always pass, so a deliberately leaky model
  could not be made to fail and SC-002 would test nothing.

## R6. Directional accuracy reference value (FR-012)

- **Decision**:
  - **Price targets.** The reference is `close` at position `t − h` of the **full input
    frame**. That row is in the purge gap, or in the training window when `h = g`.
    `forecast change = y_pred − ref` and `actual change = y_true − ref`.
  - **Log-return targets.** The change is the value itself: `sign(y_pred)` against
    `sign(y_true)`.

  A row is excluded from directional accuracy (and counted in `n_dir_excluded`) when any of
  these values is missing or either change is exactly `0.0`. Directional accuracy is `NaN`
  (shown as N/A) when no rows remain.
- **Rationale**: this implements the clarified rule that a zero forecast change is excluded,
  not counted as wrong. The naive price baseline then reports N/A, not a misleading 0%. The
  reference row is always at or before the forecast origin, so it is known when the forecast is
  made.
- **Alternatives considered**: using the previous test row as the reference was rejected. For
  `h > 1` it is not known at the forecast origin.

## R7. Metric definitions and pooling

- **Decision**:
  - `rmse = sqrt(mean(e²))` and `mae = mean(|e|)`, where `e = y_pred − y_true`.
  - `mape = 100 · mean(|e| / y_true)`, reported in percent, over rows with `y_true > 0`. The
    excluded count goes in `n_mape_excluded`. MAPE is computed for price targets only.
  - `dir_acc` is a fraction in [0, 1], following R6.

  The functions are plain NumPy over aligned arrays, so the SC-005 fixtures can be checked by
  hand to 1e-9.

  The **pooled** aggregate applies the same functions to the concatenation of all scored rows.
  `mean_of_folds` is the unweighted mean of the per-fold values, with NaN folds skipped, and it
  is labelled as a mean (FR-013).
- **Rationale**: percent MAPE is the convention in the course and in most forecasting reports.
  Pooled RMSE weights every scored row equally, which is fairer than averaging folds of
  different lengths. Both values are reported, as the spec requires.
- **Alternatives considered**: computing `y_true ≠ 0` with `|y_true|` in the denominator was
  rejected. A negative price, such as CL=F on 2020-04-20, has no meaningful percentage error.

## R8. Missing actual values and missing forecasts

- **Decision**:
  - **Missing actual** (`y_true` is NaN). The row is kept in `records` with `scored=False`, it
    is left out of every metric, and it is counted in `n_unscored` for its fold.
  - **Missing forecast** (`y_pred` is NaN on any test row). The run raises
    `WalkForwardError`, naming the model label, the fold number, the fold's test date range and
    the number of NaN forecasts (spec Clarifications).
  - **An exception raised by `fit` or `predict`.** It is wrapped in `WalkForwardError` with the
    same context and chained with `from exc`.

  No partial result is returned when an error is raised.
- **Rationale**: this follows the spec's Edge Cases and the clarified answers exactly. Raising
  an error stops a model from looking better by silently skipping hard rows. It also means all
  models in a comparison are scored on the same dates, which SC-006 requires.

## R9. Configuration (FR-017)

- **Decision**: add a new required file, `configs/validation.yaml`. It is parsed into a frozen
  `ValidationCfg` dataclass, which becomes `Config.validation`. The full schema is in
  [contracts/config_schema.md](./contracts/config_schema.md).

  `step: null` resolves to `test_size`, and `purge_gap: null` resolves to the model's
  horizon, which is normally `experiment.horizon`. `min_last_test_fraction: 0.5` encodes "half the test size". The final-evaluation run
  log path lives here too.

  The public functions accept keyword overrides for every fold setting. The merged `FoldSpec`
  is validated once, and the checks are:
  - `purge_gap ≥ horizon`;
  - every size ≥ 1;
  - `0 < fraction ≤ 1`;
  - `max_folds ≥ 1`.
- **Rationale**:
  - A separate file keeps validation settings beside `experiment.yaml` (seed, horizon) without
    overloading it.
  - `null` meaning "derive from another config value" is a documented config convention, not a
    hard-coded default in logic.
  - `tests/conftest.py`'s `TmpConfig` copies the whole `configs/` directory, so tests pick up
    the new file automatically. Only the log path needs redirecting.
- **Alternatives considered**: putting the settings in `experiment.yaml` was rejected because
  that file is shared with every model. Storing an absolute minimum last window (15 rows) was
  rejected because it would not scale when `test_size` is overridden, as spec US1 scenario 1
  shows.

## R10. Final holdout evaluation (FR-019 – FR-022)

- **Decision**: `final_evaluation(template, ticker, start, end, *, factors=None,
  price_source="corrected", fetcher=None, purge_gap=None)` runs these steps (the full signature
  is in contracts/validation_api.md):
  1. Calls `load_config()` and raises `HoldoutModeError` **before** any data is loaded or any
     model is built if `holdout.mode != "final_eval"`. This satisfies FR-019 and SC-007.
  2. Loads the data with `load_series`, or with `build_panel` when `factors` is given. In
     `final_eval` mode the data layer already returns rows on or after the cutoff and logs the
     access.
  3. Splits the data into development rows (`index < cutoff`) and holdout rows
     (`index ≥ cutoff`, `≤ end`). An empty holdout, or fewer development rows than `g + 1`,
     raises `WalkForwardError`.
  4. Fits once on the development rows minus their last `g` rows. Predicts on the last `g`
     development rows plus the holdout rows, and discards the purge forecasts.
  5. Scores the holdout rows with the metrics from R7. The result is one "fold" labelled
     `evaluation="final_holdout"`.
  6. Reads the JSON-lines run log at `validation.final_eval_log`. If an entry already exists
     for the same `(asset, model, target, horizon)`, issues a `HoldoutReuseWarning`. Then
     appends an entry with the timestamp, asset, model, target, horizon, the settings
     (`start`, `end`, `purge_gap`, cutoff, hyperparameters, seed) and the aggregate metrics.
- **Rationale**: final evaluation loads its own data, unlike walk-forward, which takes a frame.
  That is the only way to guarantee the mode check happens before any load (FR-019). A JSON
  lines log mirrors the holdout access log from feature 001 (R7 there), so both logs can be
  read the same way.
- **Alternatives considered**:
  - Taking a preloaded frame was rejected because it cannot prove that nothing was loaded in
    dev mode.
  - Making a repeat run a hard block was rejected. The spec says it is a warning only (FR-021).

## R11. Comparison (FR-014, FR-015, SC-006)

- **Decision**: `compare_models(models, df, *, asset, overrides...)` accepts a list or a
  `{label: template}` mapping.
  - **Labels.** For a list, each label is the model's `name`. A repeated name gets the suffix
    `#2`, `#3`, and so on. Duplicate mapping labels cannot occur.
  - **Checks.** All templates must share one `target` and one `horizon`. Otherwise a
    `ValueError` lists each label with its target and horizon.
  - **Baseline.** The runner always adds `NaiveForecaster(target, horizon)` under the label
    `naive (baseline)`. It is added even if the caller also passes a naive model, so the output
    has N + 1 rows.
  - **Folds.** One `FoldPlan` is built and shared by all runs.
  - **Output.** The comparison table has one row per label with the pooled metrics plus
    `rmse_ratio` and `mae_ratio`, which are each model's value divided by the baseline's value
    on the same scored rows.
- **Rationale**: because missing forecasts raise errors (R8) and the fold plan is shared,
  every model is scored on exactly the same dates. The ratios are therefore like for like. The
  baseline's ratio is exactly 1.0, which the US3 independent test checks.

## R12. Performance (SC-004)

- **Decision**: no per-row Python loops. Slicing uses `iloc`, and metrics are vectorised NumPy.
  `records` is built by concatenating one frame per fold at the end. The expected cost of the
  naive baseline over about 110 folds of about 3.6k BTC rows is well under 1 s. A test using a
  synthetic 3,650-row series asserts that the run takes under 5 s.
- **Rationale**: the cost is dominated by model fits. Naive fits in O(1), so the runner's
  overhead is what SC-004 measures.
