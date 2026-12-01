# Feature Specification: Walk-Forward Validation with Purge Gap

**Feature Branch**: `002-walk-forward-validation`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: "walk-forward 滚动验证，训练集与测试集之间留隔离间隔" (walk-forward rolling validation with a purge gap between the training set and the test set)

## Clarifications

### Session 2026-12-01

- Q: Is the one-time final evaluation on the locked holdout in scope for this feature?
  → A: Yes. A frozen model is trained on all development data, then scored once on the holdout.
  This runs only in final-evaluation mode, and every run is recorded (US4, FR-019 to FR-022).
- Q: May purge-gap rows be passed to the model as already-observed history when it forecasts the
  test window?
  → A: Yes. Purge rows are never used for fitting and never scored. They are passed to the model
  as observed history when it forecasts (FR-004).
- Q: When a model forecasts exactly zero change, how does directional accuracy treat that row?
  → A: The row is excluded from directional accuracy and the exclusion is counted. If no rows
  remain, directional accuracy is reported as undefined (N/A) (FR-012, Edge Cases).
- Q: If a model returns a missing (NaN) forecast for some test rows without raising an error,
  what happens?
  → A: It is treated as a failed forecast. The run stops with an error naming the model, the
  fold, its date range and the number of missing forecasts (FR-009, Edge Cases).
- Q: What happens if a comparison is given models with different targets (price and log return)?
  → A: It is rejected. All models in one comparison share one target, and the naive baseline is
  built for that target. A mix is rejected with an error listing each model's target (FR-014).

## User Scenarios & Testing *(mandatory)*

The primary user is the researcher comparing the four forecasting models (GARCH, Kalman, RNN,
LSTM). Secondary consumers are the backtester and the UI, which will display
out-of-sample results produced here. This feature builds on feature 001: the data panel and the
unified model contract.

### User Story 1 - Generate leakage-safe walk-forward folds (Priority: P1)

The researcher picks a dated series, either a clean series or a panel, together with a validation
scheme. The system produces an ordered list of folds. Each fold has three parts, which are always
in time order and never overlap:

- a training window;
- a purge gap of at least the forecast horizon;
- a test window.

**Why this priority**: every other part of this feature depends on correct folds. Constitution
Principle II requires a purge gap of at least the horizon, and that rule is non-negotiable.

**Independent Test**: generate folds for a series of known length with given settings. Check the
following:

- the fold count and the boundaries of every fold;
- every training row is earlier than every gap row, and every gap row is earlier than every test
  row;
- each gap is at least the horizon long;
- test windows do not overlap when the step equals the test size.

**Acceptance Scenarios**:

1. **Given** 1,000 daily rows, an expanding scheme, a minimum training size of 500, a test size
   of 50, a horizon of 1 and the default purge gap, **When** folds are generated, **Then** there
   are 10 folds: 9 full folds plus a final 49-row fold, which is kept because 49 is at least the
   25-row minimum. Each fold's training window starts at row 0. Exactly 1 purge row separates
   training from testing. Consecutive test windows follow each other without overlap.
2. **Given** the same series with a rolling scheme and a training window of 500 rows, **When**
   folds are generated, **Then** every training window has exactly 500 rows, and each window
   starts one step later than the previous one.
3. **Given** a configured purge gap smaller than the horizon, **When** folds are requested,
   **Then** the request is rejected with an error stating both values.
4. **Given** a series too short to fit even one complete fold, **When** folds are requested,
   **Then** a clear error says how many rows are needed and how many are available.

---

### User Story 2 - Run a model through walk-forward and get out-of-sample metrics (Priority: P1)

The researcher runs any model that follows the unified contract through the folds. For every fold
the model is refit on that fold's training window only, and then forecasts its test window. The
system returns three things:

- the stitched out-of-sample forecasts, each labelled with its fold;
- per-fold error metrics;
- aggregate error metrics.

**Why this priority**: this is the core deliverable. It produces the out-of-sample evidence used
to compare models, and the constitution requires results to be reported this way.

**Independent Test**: run the naive reference model through walk-forward on a fixture series and
check the following:

- every test row has exactly one forecast;
- forecasts equal what the naive rule implies;
- the metrics match values computed by hand.

**Acceptance Scenarios**:

1. **Given** a model, a series and fold settings, **When** walk-forward runs, **Then** the model
   is fitted once per fold, and each fit sees only that fold's training rows.
2. **Given** the run has finished, **When** the results are inspected, **Then** each scored date
   appears once with its forecast, its actual value and its fold number.
3. **Given** a price target, **When** metrics are computed, **Then** RMSE, MAE, MAPE and
   directional accuracy are reported per fold and in aggregate.
4. **Given** a log-return target, **When** metrics are computed, **Then** RMSE, MAE and
   directional accuracy are reported, and MAPE is omitted.
5. **Given** a completed run, **When** its results are reported, **Then** they state the asset,
   the date range, the target, the horizon, the validation scheme and the fold settings, and they
   say whether they are walk-forward or final-holdout results.

---

### User Story 3 - Compare several models on identical folds against a baseline (Priority: P2)

The researcher runs several models on exactly the same folds and gets one comparison table. The
naive baseline is always included, and every model's error is also shown relative to it.

**Why this priority**: fair comparison across GARCH, Kalman, RNN and LSTM is the project's
analytical goal. Without a baseline, an error number cannot be interpreted.

**Independent Test**: compare two simple models on one fixture. Check that both use identical
fold boundaries, that the naive baseline is present, and that the relative error of the baseline
against itself is exactly 1.

**Acceptance Scenarios**:

1. **Given** a list of models, **When** a comparison runs, **Then** every model is evaluated on
   the same folds, and the table has one row per model with aggregate metrics.
2. **Given** a comparison table, **When** it is read, **Then** each model has RMSE and MAE ratios
   relative to the naive baseline. A ratio below 1 means the model beats the baseline.

---

### User Story 4 - One-time final evaluation on the locked holdout (Priority: P3)

After the models and their settings are frozen, the researcher switches the configuration to
final-evaluation mode and runs one final evaluation. Each model is trained once on all
development data before the holdout cutoff, minus the purge gap. It is then scored on the locked
6-month holdout, with the same metrics and the same report format as walk-forward.

**Why this priority**: the constitution requires that holdout performance be measured once,
after model selection. This story is needed only at the end of the project. All earlier work
uses walk-forward results.

**Independent Test**: use a temporary configuration in final-evaluation mode and synthetic data
that spans the cutoff. Check the following:

- the model is fitted once, on rows that end a purge gap before the cutoff;
- every holdout row is scored;
- the result is labelled as a final-holdout evaluation;
- the run is recorded.

In development mode, check that the same request is rejected.

**Acceptance Scenarios**:

1. **Given** development mode, **When** a final evaluation is requested, **Then** it is rejected
   with an error explaining that final-evaluation mode must be enabled in configuration.
2. **Given** final-evaluation mode, **When** a final evaluation runs, **Then** the model is
   trained on rows dated before the cutoff, minus the purge gap. The purge rows serve as observed
   history, and every holdout row in the requested range is scored.
3. **Given** a completed final evaluation, **When** its result is inspected, **Then** the run
   description says "final holdout" and includes every reporting field from FR-016.
4. **Given** a final evaluation was already recorded for the same asset, model, target and
   horizon, **When** another one runs, **Then** it still runs, but it warns that the holdout has
   already been used, and both runs are recorded.

---

### Edge Cases

- **Short last test window**: the last test window can be shorter than the configured test size.
  It is kept only if it reaches a configurable minimum length (default: half the test size).
  Otherwise it is dropped, and the drop is reported in the run description.
- **Missing actual values**: test rows whose actual target value is missing are forecast but not
  scored. The number of unscored rows is reported for each fold.
- **Undefined direction**: when the actual change or the forecast change is exactly zero, or
  either value is missing, the row is excluded from directional accuracy. The exclusion count is
  reported. If no rows remain, as for the naive baseline on a price target, directional accuracy
  is reported as undefined (N/A), not as 0%.
- **Undefined MAPE**: for price targets, MAPE excludes rows whose actual price is zero or
  negative, such as CL=F on 2020-04-20. The exclusion count is reported.
- **Failed fit or forecast**: if a model fails to fit or forecast in one fold, the run stops with
  an error naming the model, the fold and its date range. A missing (NaN) forecast for any test
  row counts as a failed forecast, and the error also states how many forecasts are missing. No
  partial aggregate is reported as if it were complete.
- **Holdout**: folds can never contain holdout rows during development, because the data layer
  never returns them. A series that reaches into the holdout is impossible in dev mode.
- **Calendar**: all window sizes are counted in rows of the series' own calendar. That is 7 days
  a week for BTC and weekdays for FX and futures.
- **Too many folds**: configurations that would produce more than a configurable maximum number
  of folds (default 500) are rejected, to avoid runaway refits of slow models.

## Requirements *(mandatory)*

### Functional Requirements

**Fold generation**

- **FR-001**: The system MUST generate walk-forward folds from a dated, time-ordered series using
  these settings:
  - scheme: `expanding` or `rolling`;
  - minimum training size (expanding) or training window size (rolling);
  - test size;
  - step size, which defaults to the test size;
  - purge gap;
  - forecast horizon.

  All sizes are counted in rows.
- **FR-002**: Every fold MUST satisfy `last training row < first purge row ≤ last purge row <
  first test row`, and the three parts MUST NOT overlap. Folds MUST be returned in chronological
  order.
- **FR-003**: The purge gap MUST be at least the forecast horizon. The default purge gap equals
  the horizon. A smaller configured value MUST be rejected with an error that states both values
  (Constitution II).
- **FR-004**: Purge-gap rows MUST NOT be used to fit the model, and MUST NOT be scored.
  - They MUST be passed to the model, together with the test rows, as already-observed history
    when it forecasts the test window.
  - Forecasts the model makes for purge rows MUST be discarded.
  - The feature-001 information-set rule still applies to every scored test row.
- **FR-005**: Training data MUST end before the purge gap of its own fold. No fold's training
  window may include any row from its own purge gap or test window.
- **FR-006**: The system MUST handle the last short test window as described in Edge Cases, and
  MUST reject configurations that produce zero folds or more than the maximum fold count, with a
  descriptive error.

**Running models**

- **FR-007**: For each fold, the system MUST create a fresh, unfitted instance of the model, fit
  it on that fold's training rows only, and forecast that fold's test rows through the unified
  model contract from feature 001. A fitted model state MUST NOT carry over from one fold to the
  next.
- **FR-008**: Any data-dependent preprocessing, such as scaling, MUST be fitted within each fold's
  training window only. The runner MUST NOT fit any transform on data outside the training window.
- **FR-009**: The run MUST produce one out-of-sample record per scored test row. Each record holds
  the date, the fold number, the actual value, the forecast, and any optional uncertainty columns
  the model provides. Every test row MUST have a non-missing forecast. Otherwise the fold has
  failed (see Edge Cases).
- **FR-010**: The runner MUST set the experiment seed from configuration before each fold's fit,
  so that repeated runs give identical results (Constitution V).

**Metrics**

- **FR-011**: The system MUST compute these metrics for each fold and in aggregate over all scored
  rows:
  - RMSE and MAE;
  - MAPE, for price targets only;
  - directional accuracy.
- **FR-012**: Directional accuracy MUST compare the sign of the forecast change with the sign of
  the actual change, both measured from the last value known at the forecast origin.
  - For price targets, both changes are measured from the price at *t − horizon*.
  - For log-return targets, the change is the sign of the return itself.
  - Rows where either change is exactly zero are excluded and counted. If no rows remain, the
    metric is undefined (N/A).
- **FR-013**: Aggregate metrics MUST be computed over all scored rows pooled together. The mean of
  the per-fold metrics MUST also be reported, labelled as such.

**Comparison and reporting**

- **FR-014**: The system MUST evaluate several models on identical folds in one comparison run.
  The naive baseline model MUST always be included.
  - All models in a comparison MUST share one target, and the naive baseline MUST be built for
    that target.
  - A request that mixes targets MUST be rejected with an error that lists each model's target.
- **FR-015**: The comparison output MUST report, for each model, its RMSE and MAE as ratios to the
  naive baseline's values on the same rows.
- **FR-016**: Every result MUST carry a description of the run with these fields:
  - asset;
  - date range;
  - target;
  - horizon;
  - scheme and fold settings;
  - number of folds;
  - seed;
  - evaluation kind: walk-forward or final holdout.

  This follows the constitution's quality gate on reporting.
- **FR-017**: All fold and metric settings MUST come from configuration, a new validation section,
  with optional per-call overrides. No defaults may be hard-coded in logic (Constitution V).

**Leakage verification**

- **FR-018**: The system MUST provide a check that runs any model through walk-forward on a
  series. It then perturbs every row after a chosen fold's test window and confirms that the
  fold's forecasts are unchanged. This is the walk-forward counterpart of the feature-001
  perturbation test.

**Final holdout evaluation (Constitution II)**

- **FR-019**: The system MUST provide a final holdout evaluation that runs only when the
  configured holdout mode is final-evaluation. In development mode, a request MUST be rejected
  before any data is loaded or any model is fitted.
- **FR-020**: A final evaluation has three parts:
  - **Fit.** The model is fitted once, on all development rows dated before
    `cutoff − purge gap`, counted in rows. No minimum or maximum training-window setting applies.
  - **History.** The purge rows are passed to the model as observed history (FR-004).
  - **Scoring.** Every holdout row in the requested range is scored, using the metrics in FR-011
    to FR-013.
  - **Empty holdout.** If the requested range contains no holdout rows, for example because the
    end date is before the cutoff, the request MUST be rejected with an error before any model is
    fitted.
- **FR-021**: Every final evaluation MUST be recorded in a persistent run log, alongside the data
  layer's holdout access log. Each entry holds:
  - the timestamp;
  - the asset;
  - the model;
  - the target;
  - the horizon;
  - the settings;
  - the aggregate metrics.

  If an entry already exists for the same asset, model, target and horizon, the run MUST still
  proceed, but it MUST issue a warning that the holdout has already been used.
- **FR-022**: The result of a final evaluation MUST be labelled "final holdout". It MUST NOT be
  mixed with walk-forward results in the same table unless each row is labelled.

### Key Entities

- **Fold Spec**: the validation settings, which are the scheme, the training size or window, the
  test size, the step, the purge gap, the horizon, the minimum size of the last window and the
  maximum fold count.
- **Fold**: a fold number plus the row ranges and date ranges of its training window, purge gap
  and test window.
- **Out-of-Sample Record**: the date, the fold, the actual value, the forecast and the optional
  uncertainty columns.
- **Fold Metrics**: the metrics for one fold, with its counts of scored rows, unscored rows, rows
  excluded from directional accuracy and rows excluded from MAPE.
- **Walk-Forward Result**: the run description, the folds, the out-of-sample records, the
  per-fold metrics, the pooled aggregate metrics and the mean of the per-fold metrics.
- **Comparison Result**: one shared target, one aggregate row per model, plus the ratios to the baseline, all on
  shared folds.
- **Final Evaluation Record**: a persistent log entry for each final holdout evaluation. It holds
  the timestamp, the asset, the model, the target, the horizon, the settings and the metrics.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For 100% of generated folds, automated checks confirm three things:
  - the training rows, purge rows and test rows are in strict time order and do not overlap;
  - every purge gap is at least the horizon long;
  - no test date is scored twice when the step equals the test size.
- **SC-002**: The walk-forward leakage check (FR-018) passes for the naive baseline. It fails for
  a deliberately leaky model in 100% of trials.
- **SC-003**: Two runs with the same data, model, settings and seed give identical forecasts and
  metrics.
- **SC-004**: A walk-forward run of the naive baseline over about 10 years of daily BTC data with
  30-row test windows completes in under 5 seconds. That is roughly 110 folds, not counting data
  download.
- **SC-005**: Metrics computed by the system match hand-computed reference values on a fixed
  fixture, to within 1e-9.
- **SC-006**: A comparison of N models produces exactly N + 1 rows, the extra one being the
  baseline. Every row covers the same scored dates.
- **SC-007**: In development mode, 100% of final-evaluation requests are rejected, with no data
  loaded and no model fitted. In final-evaluation mode, 100% of runs leave a record in the run
  log.

## Assumptions

- **Defaults**: the default scheme is `expanding`. Other defaults are:
  - minimum training size: 365 rows;
  - rolling training window: 365 rows;
  - test size: 30 rows;
  - step: 30 rows;
  - purge gap: the horizon;
  - minimum last window: half the test size, which is 15 rows at the default test size;
  - maximum folds: 500.

  All of these are configurable.
- **Refit per fold**: walk-forward refits every fold. Strategies that reuse a fit across folds,
  for example to speed up LSTM training, are out of scope.
- **Forecast index**: within a test window, forecasts follow the feature-001 information-set rule.
  A forecast for test row *t* uses only rows up to *t − horizon*. The model does not refit inside
  a window.
- **Input data**: the input series comes from the feature-001 data layer, so the holdout lock
  already applies in development mode.
- **Persistence**: results are returned in memory as tables. Saving results to disk and showing
  them in the UI belong to later features (backtesting and UI).
- **Final-evaluation log**: the run log sits next to the holdout access log in the data
  directory, so it is not committed to version control. The researcher is responsible for running
  the final evaluation once, after freezing the models. The warning in FR-021 is a safeguard, not
  a hard block.
- **Out of scope**: trading signals and backtest returns, which belong to the backtesting feature.
  Hyperparameter search across folds, nested cross-validation and combinatorial purged
  cross-validation are also out of scope.
