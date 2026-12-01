# Feature Specification: Streamlit Forecast UI

**Feature Branch**: `006-streamlit-forecast-ui`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (empty; taken from roadmap row 006 in `CLAUDE.md`) "User picks asset,
dates, model and target. Shows the forecast chart, metrics and report metadata. Builds the model
registry. Adds `CNY=X` to `assets.yaml`."

## Clarifications

### Session 2026-12-01

- Q: How should the UI produce its out-of-sample forecasts? → A: Walk-forward (feature 002 folds)
  by default, with a "quick" option that uses a single chronological train/test split. The report
  block names the scheme used.
- Q: Should the UI also forecast past the chosen end date? → A: Yes. Show the scored out-of-sample
  forecasts and, separately, a clearly labelled forward forecast from a model fit on the whole
  selected range, never past the holdout cutoff.
- Q: For h = 5 or 10, is the forecast past the end date one point h days ahead or a path for days
  1..h? → A: One point, h trading days after the last date used, with its interval.
- Q: What happens when RNN or LSTM is run with the walk-forward scheme (many slow fits)? → A: Allow
  it; before running, show the fold count and a warning; show per-fold progress; let the user stop
  the run. A stopped run shows no partial metrics.
- Q: Is a finished result reused only within the current app session or also after a restart? →
  A: Current session only; a restart recomputes. Downloaded data stay cached on disk as before.
- Q: What format do the result downloads use? → A: The forecast table as CSV and the report
  metadata as JSON.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Run one forecast and see how it did (Priority: P1)

A student, grader or analyst opens the app and picks an asset from the guideline universe, a start
date, an end date, one of the four models (GARCH, Kalman Filter, RNN, LSTM) and a target (price or
log return). They press a single "Run" control. The app downloads (or reuses) the daily data,
produces out-of-sample forecasts for the selected period, and shows a chart of actual versus
forecast values together with the error metrics for that run.

**Why this priority**: This is the guideline's required functionality. Without it the project fails
its core grading criterion; every other story builds on it.

**Independent Test**: Launch the app offline against fixture data, choose BTC-USD, a two-year range,
the Kalman Filter and the log-return target, press Run, and confirm that a chart with actual and
forecast series and a metrics table appear.

**Acceptance Scenarios**:

1. **Given** the app is open, **When** the user selects BTC-USD, 2021-01-01 to 2025-12-31, LSTM and
   price, and presses Run, **Then** the app shows a chart of actual and forecast prices for the
   evaluated period and a table with RMSE, MAE, MAPE and directional accuracy.
2. **Given** the same selections with the log-return target, **When** the user presses Run,
   **Then** the chart and metrics are in log-return units, and MAPE is omitted or flagged as
   undefined where returns are near zero.
3. **Given** a model that produces uncertainty bands (GARCH, Kalman, RNN, LSTM), **When** the run
   finishes, **Then** the chart shows the forecast interval around the forecast line.
4. **Given** the user has not pressed Run, **When** they change a selection, **Then** no model is
   trained; work starts only on Run.
5. **Given** the default evaluation scheme (walk-forward), **When** the user switches to the
   quick scheme and presses Run, **Then** the model is fit once on the chronological training part
   and scored on the test part, and the report block says "single split".
6. **Given** a finished run, **When** the user looks below the scored chart, **Then** a separate,
   clearly labelled single forecast for the date h trading days after the last date used is shown, with
   its interval where the model provides one, and with no metrics (no actuals exist yet).
7. **Given** any of the 11 assets, **When** the user runs any of the four models with either target,
   **Then** the run completes or shows a clear, specific error message; it never shows a raw
   traceback.

---

### User Story 2 - Trust the result: baseline and report metadata (Priority: P2)

Next to every result, the user sees how the model compares with the naive baseline on the same
evaluation periods, and a report block that states exactly what was run: asset, date range actually
used, target, horizon, evaluation scheme, number of folds or test size, seed, and whether the
numbers are development (walk-forward) results or final-holdout results.

**Why this priority**: The constitution requires every reported metric to carry this metadata.
Without a baseline, a grader cannot tell whether a model adds value over "tomorrow equals today".

**Independent Test**: Run any model and check that the metrics table has a naive-baseline row and
that the report block lists every required field with values that match the selections.

**Acceptance Scenarios**:

1. **Given** a finished run, **When** the user looks at the metrics, **Then** a naive-baseline row
   computed on the same periods is shown beside the selected model.
2. **Given** a finished run, **When** the user reads the report block, **Then** it states asset,
   requested and actual date range, target, horizon, evaluation scheme and its settings, seed and
   evaluation mode (development).
3. **Given** a finished run, **When** the user asks to download the results, **Then** they receive
   the forecast table as a CSV file and the report metadata as a JSON file.

---

### User Story 3 - Understand the data behind the forecast (Priority: P3)

The user can see the data-quality notes for the series they loaded: how many rows were used, which
one-day spikes were corrected, which rows were dropped, and whether the requested range was cut at
the holdout cutoff.

**Why this priority**: Helpful for interpretation and for the report, but forecasts are usable
without it.

**Independent Test**: Load a fixture series that contains a known reversing spike and confirm that
the data panel lists the corrected date and reason.

**Acceptance Scenarios**:

1. **Given** a run whose requested end date is on or after the holdout cutoff, **When** the run
   finishes, **Then** the app states that the data were cut at the day before the cutoff and shows
   the actual last date used.
2. **Given** a series with corrected spikes, **When** the user opens the data panel, **Then** each
   correction is listed with its date and rule.

---

### Edge Cases

- **Start date on or after the holdout cutoff**: the app refuses the run with a message explaining
  that the final holdout is locked in development mode; nothing is downloaded.
- **End date on or after the holdout cutoff**: the range is cut to the day before the cutoff, and
  the app says so (User Story 3, scenario 1).
- **Start date after end date, or the same day**: the Run control is disabled and the problem is
  shown next to the date inputs.
- **Range too short for the model or evaluation scheme** (for example, less than the minimum
  training size plus one test period): the app shows the minimum number of trading days needed for
  that asset and model instead of failing inside the model.
- **Weekday-calendar assets** (FX, futures) have fewer rows than BTC for the same dates; minimums
  and annualization follow each asset's own calendar.
- **Network unavailable or the provider returns no data**: cached data are used if they cover the
  range; otherwise the app shows a clear "data unavailable" message.
- **A model fails to fit** (for example, an optimizer that does not converge or a training run that
  diverges): the app shows which model failed and why, and keeps the previous result visible.
- **Long-running neural models**: for RNN or LSTM with the walk-forward scheme, the app shows the
  number of folds and a warning before the run, shows per-fold progress during it, and lets the user
  stop it. A stopped run shows no partial metrics and leaves the previous result visible.
- **Forward forecast when the range was cut at the holdout cutoff**: the forecast starts after
  the last date actually used (the day before the cutoff), the app says so, and no holdout actuals
  are shown or used.
- **Quick split leaves too few test rows for the horizon**: the app shows the minimum range needed
  instead of running.
- **Repeated identical runs**: the same selections give identical results (fixed seed), and data
  are not downloaded again.

## Requirements *(mandatory)*

### Functional Requirements

**Inputs**

- **FR-001**: Users MUST be able to choose the asset from every ticker in the asset universe
  configuration (the 10 guideline assets plus USD/CNY `CNY=X`), shown by name and ticker.
- **FR-002**: The asset universe MUST include USD/CNY (`CNY=X`) as an FX asset on the weekday
  calendar.
- **FR-003**: Users MUST be able to choose a start date and an end date. The end date is inclusive
  from the user's point of view.
- **FR-004**: Users MUST be able to choose the model from GARCH, Kalman Filter, RNN and LSTM.
- **FR-005**: Users MUST be able to choose the target: price or log return.
- **FR-006**: Users MUST be able to choose the forecast horizon from 1, 5 and 10 trading days,
  defaulting to the horizon in the experiment configuration.
- **FR-007**: Model hyperparameters, seed, fold settings and holdout cutoff MUST come from the
  project configuration; the app MUST NOT offer controls that override them.
- **FR-008**: Validation of the inputs (date order, holdout start, minimum length) MUST happen
  before any download or training, with the message shown next to the offending input.

**Running**

- **FR-009**: A model run MUST start only when the user presses Run.
- **FR-010**: The app MUST obtain every model through a single model registry that maps each
  displayed model name to its forecaster, so adding a model needs no change to the page logic.
- **FR-011**: The registry MUST expose the naive baseline alongside the four models.
- **FR-012**: Scored forecasts MUST be produced out of sample. Users MUST be able to choose the
  evaluation scheme: walk-forward (the project's fold settings, one fresh fit per fold, with the
  configured purge gap; the default) or quick (one chronological train/test split, with the test
  share and a purge gap of at least the horizon taken from configuration).
- **FR-012a**: The naive baseline MUST be scored on exactly the same test periods as the selected
  model under either scheme.
- **FR-013**: After each run, the app MUST also show one forecast for the date h trading days after
  the last date used (a single point, not a path), from the selected model fit on the whole selected range. It MUST be labelled
  as unscored, MUST be visually separate from the scored forecasts, MUST NOT be included in any
  metric, and MUST use no data on or after the holdout cutoff in development mode.
- **FR-014**: Downloaded data MUST be cached so that changing a non-data input (model, target,
  horizon, scheme) does not download again.
- **FR-014a**: A finished result MUST be reused when the user repeats a run with identical
  selections in the same app session. Results MUST NOT be persisted across app restarts; after a
  restart, a run recomputes from the cached data.
- **FR-015**: The app MUST show progress while a run is in progress; under the walk-forward scheme,
  progress MUST be reported per fold (folds completed out of total).
- **FR-015a**: Before a walk-forward run, the app MUST show the number of folds it will fit, and for
  RNN and LSTM a warning that the run may take several minutes.
- **FR-015b**: Users MUST be able to stop a run in progress. A stopped run MUST NOT display or
  export partial metrics, and the last completed result MUST stay visible.
- **FR-016**: The app MUST never read data on or after the holdout cutoff while the project is in
  development mode, and MUST NOT offer a control to change that mode.

**Results**

- **FR-017**: The app MUST show a chart of actual versus forecast values for the evaluated period,
  in the units of the chosen target.
- **FR-018**: When the model provides a forecast interval, the chart MUST show it.
- **FR-019**: The app MUST show RMSE, MAE, MAPE (price target only) and directional accuracy for
  the selected model and for the naive baseline on the same periods.
- **FR-020**: The app MUST show a report block with asset, requested and actual date range, target,
  horizon, evaluation scheme and settings, seed and evaluation mode; for the forward forecast it
  MUST also state the fit range and the date forecast.
- **FR-021**: Users MUST be able to download the forecast table as CSV (one row per date: date,
  actual, forecast, interval bounds where available, and a flag marking the unscored forward
  forecast row) and the report metadata, including the metrics, as JSON.
- **FR-022**: The app MUST show the data-quality notes for the loaded series: rows used, corrected
  spikes, dropped rows and holdout truncation.
- **FR-023**: Every failure (data, input, model) MUST be shown as a plain-language message naming
  the failing step; raw tracebacks MUST NOT be shown.

### Key Entities

- **Run request**: the user's selections — asset, start date, end date, model, target, horizon.
- **Model registry entry**: a displayed model name, the forecaster it builds, and the targets it
  supports.
- **Run request** also carries the evaluation scheme (walk-forward or quick).
- **Run result**: the scored out-of-sample forecasts (date, actual, forecast, optional interval),
  the metrics for the model and the baseline, the report metadata and the data-quality notes.
- **Forward forecast**: the unscored single forecast h trading days ahead (date, forecast, optional
  interval), the
  fit range it came from, and the model that produced it.
- **Asset**: ticker, display name, asset class and trading calendar, as configured.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All 88 combinations of 11 assets × 4 models × 2 targets complete or show a specific,
  plain-language error on fixture data; none shows a raw traceback.
- **SC-002**: A first-time user can go from opening the app to seeing a forecast chart and metrics
  in under 1 minute for GARCH or Kalman on a five-year BTC range with the walk-forward scheme, and
  for any model with the quick scheme.
- **SC-003**: Changing only the model or target reuses the downloaded data: no second download
  happens in 100% of such changes.
- **SC-004**: Two runs with identical selections give identical forecasts and metrics.
- **SC-005**: Every displayed result has a report block with all fields in FR-020; a reviewer can
  reproduce the run from that block alone.
- **SC-006**: No run in development mode ever displays or uses data (prices, returns or actual
  values) dated on or after the holdout cutoff. The only such date that may appear is the target
  date of the unscored forward forecast (FR-013), which has no actual value.

## Assumptions

- The app is a single-user local tool started from the command line; there is no login, no
  multi-user state and no deployment target.
- Multi-model leaderboards, backtests and equity curves are out of scope; they belong to features
  007 and 008. This feature compares one model with the naive baseline.
- Final-holdout evaluation is not run from the UI. It stays a deliberate, logged step outside the
  app.
- The cleaned (spike-corrected) price series is used by default, as in the data layer.
- The direction classifier (feature 010) is out of scope.
- Factor columns (DXY, VIX, S&P 500, ETH) are not used by the four models and are not shown.
- Horizons other than 1, 5 and 10 are out of scope because the models were validated on those.
