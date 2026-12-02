# Feature Specification: BTC Analysis Notebooks, Frozen-Model Holdout Run and Final Report

**Feature Branch**: `009-btc-analysis-report`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (empty; taken from roadmap row 009 in `CLAUDE.md`) "BTC EDA and
diagnostics notebooks (ADF, Ljung-Box), the frozen-model holdout run and the final report. Imports
from `src/` only."

## Clarifications

### Session 2026-12-01

- Q: Should the report's development comparison use the full 24-combination grid or a reduced one?
  → A: All four models × both targets at horizon 1; horizons 5 and 10 only for GARCH, Kalman and
  the naive baseline (RNN/LSTM at h=5/10 optional).
- Q: Can the holdout step run more than once for the same frozen manifest? → A: One completed run
  per manifest; later calls reload its saved results without reading holdout data, unless a re-run
  is explicitly forced, which is logged and flagged in the report.
- Q: What should the EDA and comparison notebooks do in final-evaluation mode? → A: Refuse to run,
  with a message to switch `holdout.mode` back to `dev`.
- Q: Which start date do the model comparison and the frozen models use? → A: EDA on full BTC
  history (from 2014-09-17); comparison and frozen models start 2018-01-01, set in configuration.
- Q: Which outputs are committed to git? → A: Report figures and tables, frozen manifest(s), saved
  holdout results and holdout run records are committed; raw and cached market data stay ignored.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Understand Bitcoin's statistical behaviour before modelling (Priority: P1)

The project author (and later the grader) opens a Bitcoin exploratory analysis notebook. Using only
**development data** (every bar before the locked holdout cutoff), it shows:

- the BTC-USD close price (linear and log scale) and its daily log returns over the analysis range;
- summary statistics of log returns: count, mean, standard deviation, annualized volatility (from
  the asset's own calendar), skewness, excess kurtosis, minimum, maximum and a normality test;
- a return histogram against a normal curve with the same mean and variance, and a quantile plot;
- **stationarity tests** (Augmented Dickey-Fuller, plus a complementary test whose null is
  stationarity) on log price and on log returns, each with its statistic, p-value, lag choice and a
  one-line plain-language verdict at the configured significance level;
- **autocorrelation diagnostics**: ACF/PACF plots of returns and of squared returns, and
  **Ljung-Box** tests on returns and on squared returns at several configured lags;
- an ARCH effect test on returns and a rolling-volatility chart that makes volatility clustering
  visible;
- a short written interpretation tying each finding to a modelling choice (for example: price is
  non-stationary and returns are stationary, so models forecast returns; squared returns are
  autocorrelated, so a GARCH model is justified).

The notebook only calls analysis functions that live in the project's source code; it computes no
statistic of its own.

**Why this priority**: The guideline grades the analysis of the asset, and every later modelling
and reporting decision rests on these findings. It needs no model and no holdout access, so it can
be delivered first and on its own.

**Independent Test**: Run the notebook top to bottom with `holdout.mode: dev`. Check that it
finishes without errors, that the last date in every table and chart is before the holdout cutoff,
and that each test result shown matches the value returned by the corresponding source function
for the same data.

**Acceptance Scenarios**:

1. **Given** cached BTC-USD data and `holdout.mode: dev`, **When** the EDA notebook runs, **Then**
   every chart and table covers only dates before the holdout cutoff and the notebook states the
   date range, the price source (corrected or raw) and the number of observations.
2. **Given** the log-price and log-return series, **When** the stationarity tests run, **Then** each
   result shows the test name, statistic, p-value, lags used, significance level and a verdict
   ("stationary" / "non-stationary") consistent with the p-value.
3. **Given** the returns, **When** the Ljung-Box tests run on returns and on squared returns,
   **Then** a table lists, for each configured lag, the statistic, p-value and whether the
   no-autocorrelation null is rejected.
4. **Given** a known synthetic process (white noise, a random walk, a simulated GARCH(1,1)),
   **When** the same analysis functions run on it, **Then** they reach the expected verdicts (white
   noise: no autocorrelation, stationary; random walk: non-stationary; GARCH: no autocorrelation in
   returns but autocorrelation in squared returns).

---

### User Story 2 - Compare all models on development data and freeze the final configuration (Priority: P2)

The author opens a model-comparison notebook. On BTC-USD development data it runs the project's
walk-forward validation (feature 002) for **GARCH, Kalman Filter, RNN and LSTM** plus the naive
baseline, for **both targets** (price and log return) at **horizon 1**, and additionally for GARCH,
Kalman and the naive baseline at **horizons 5 and 10** (RNN/LSTM at horizons 5 and 10 are optional
because of their refit cost). For each combination it shows:

- the forecast metric leaderboard (RMSE, MAE, MAPE where defined, directional accuracy), with the
  naive baseline always present;
- the backtest leaderboard (feature 007) net and gross of the configured transaction costs, with
  buy-and-hold for reference;
- a forecast-versus-actual chart and an equity-curve chart for a chosen model.

It also shows **model diagnostics** fitted on development data: Ljung-Box on GARCH standardized
residuals and squared standardized residuals (to show whether GARCH has absorbed the volatility
clustering), the fitted GARCH parameters under both initial-variance options, and Ljung-Box plus a
normality check on the Kalman filter's standardized innovations.

When the author is satisfied, they **freeze** the final configuration: a single recorded manifest
listing, for every model that will be evaluated on the holdout, its full settings, target, horizon,
the seed, the development date range, the validation settings, the backtest settings and the code
version. Freezing happens before any holdout data is read.

**Why this priority**: The holdout run (US3) is only meaningful for configurations chosen without
seeing the holdout, and the report (US4) needs the development-period comparison as its main body
of evidence.

**Independent Test**: Run the comparison notebook with `holdout.mode: dev` on a short date range.
Check that every combination in the configured grid appears in the leaderboard (or is listed as
failed with a reason), that no result date reaches the holdout cutoff, and that freezing writes a
manifest that can be read back and compared with the current configuration.

**Acceptance Scenarios**:

1. **Given** `holdout.mode: dev`, **When** the comparison runs, **Then** each leaderboard states the
   asset, date range, target, horizon, validation scheme, that the metrics come from walk-forward,
   and the cost assumption for the backtest columns.
2. **Given** one model fails on some fold, **When** the comparison runs, **Then** that model is
   reported as failed with its error and every other model's results are still shown.
3. **Given** a fitted GARCH model, **When** the residual diagnostics run, **Then** the notebook shows
   Ljung-Box results on standardized residuals and on their squares, and the fitted parameters for
   both `init_variance` options side by side.
4. **Given** a completed comparison, **When** the author freezes the configuration, **Then** a
   manifest is recorded with a timestamp and a fingerprint of its content, and a later freeze with
   different content is recorded as a new version rather than silently overwriting the old one.

---

### User Story 3 - Run the frozen models once on the locked holdout (Priority: P3)

After freezing, the author deliberately switches the configuration to final-evaluation mode and
opens the holdout notebook. For every model in the frozen manifest it fits the model once on the
development data and scores it on the holdout period (from the cutoff to the latest available
bar), using the project's final evaluation (feature 002) and backtest (feature 007). It shows:

- the holdout forecast metrics next to the same model's walk-forward metrics from US2;
- the holdout backtest, gross and net, against buy-and-hold over the same days;
- a forecast-versus-actual chart over the holdout.

Each run is recorded in the project's access logs. When finished, the author switches the
configuration back to development mode.

**Why this priority**: The holdout gives the only unbiased estimate of performance once models are
chosen. It depends on US2's frozen manifest, so it comes after it.

**Independent Test**: Using fixture data and a temporary configuration, freeze a manifest, switch
to final-evaluation mode, run the holdout step and check that results cover only dates on or after
the cutoff, that the run is logged, and that the step refuses to run in development mode or when
the current settings differ from the frozen manifest.

**Acceptance Scenarios**:

1. **Given** `holdout.mode: dev`, **When** the holdout step is started, **Then** it refuses with a
   message explaining that final-evaluation mode is required, and no holdout data is read.
2. **Given** final-evaluation mode and no frozen manifest, **When** the holdout step is started,
   **Then** it refuses and asks for the configuration to be frozen first.
3. **Given** final-evaluation mode and a frozen manifest whose content no longer matches the current
   model, validation or backtest settings, **When** the holdout step is started, **Then** it refuses
   and names the settings that differ.
4. **Given** final-evaluation mode and a matching manifest, **When** the holdout step runs, **Then**
   every frozen model is scored on the holdout, each result is labelled as coming from the final
   holdout, and the run (time, manifest fingerprint, models) is recorded.
5. **Given** a completed holdout run is already saved for this manifest, **When** the step is run
   again without forcing, **Then** it reloads the saved results, reads no holdout data and fits no
   model.
6. **Given** a completed holdout run is already saved for this manifest, **When** the author
   explicitly forces a re-run, **Then** the models are re-evaluated, the forced run is recorded, and
   the results and the report flag that the holdout was evaluated more than once for this manifest
   and show the run count.

---

### User Story 4 - Read a self-contained final report (Priority: P4)

The grader opens the final project report in `docs/`. It explains the project and its findings in
one place:

- the goal, the asset universe and the data conventions (daily closes, end date exclusive, log
  returns, holdout cutoff);
- the BTC exploratory findings from US1, with their key charts and test tables;
- the four model families with their equations as given in the guideline, and the project's
  documented decisions: GARCH initial variance `ω/(1−α−β)` versus the guideline's `ω/(1−α)` and why
  they differ; GARCH's price path being a drift line by construction; RNN/LSTM predicting returns
  internally for the price target; filtered-only Kalman states;
- the validation method (purged walk-forward, locked holdout) and the backtest rules (signal at day
  t trades at t+1, 0.1% per side costs, annualization by calendar);
- the development-period leaderboards and diagnostics from US2;
- the holdout results from US3, compared with walk-forward, with an honest discussion of whether
  any model beats the naive baseline and buy-and-hold after costs;
- limitations and possible extensions;
- how to reproduce every number (configuration, seed, commands, notebook order).

Every table and chart in the report is generated by the notebooks; none is typed in by hand.

**Why this priority**: It is the deliverable the grader reads, but it can only be finished once
the analysis, comparison and holdout results exist.

**Independent Test**: Read the report and check that every metric table states asset, date range,
target, horizon, validation scheme, cost assumption and walk-forward-or-holdout source; that every
figure it references exists in the repository; and that re-running the notebooks in the stated order
regenerates those figures and tables.

**Acceptance Scenarios**:

1. **Given** completed US1–US3 outputs, **When** the report is read, **Then** each section above is
   present and each figure or table it cites exists and was produced by a notebook.
2. **Given** the report's reproduction section, **When** someone follows it on a fresh checkout with
   the same cached data, **Then** the development-period numbers match those in the report.
3. **Given** the holdout section, **When** it is read, **Then** it states the manifest fingerprint
   the number of recorded holdout runs and whether any re-run was forced.

---

### Edge Cases

- **Holdout leakage through the analysis notebooks**: the EDA and comparison notebooks must never
  read holdout data. If they are run while the mode is final-evaluation, they refuse before loading
  any data, with a message to switch `holdout.mode` back to `dev`.
- **Mode left in final-evaluation after the holdout run**: the app already refuses to start in that
  mode; the holdout notebook ends by reminding the author to switch back, and the report's
  reproduction steps include it.
- **Short holdout for long horizons**: with horizon 10 and a purge gap of at least 10 bars, fewer
  holdout rows are scored; the result states the number of scored rows, and a combination with no
  scorable rows is reported as such instead of failing the whole run.
- **Data unavailable offline**: notebooks use cached data; if a required range is missing from the
  cache and the network is down, they stop with a clear message naming the missing range.
- **Test results at the significance boundary**: verdicts are derived from the p-value and the
  configured level only; a p-value exactly at the level is treated as "not rejected".
- **Statistic undefined**: MAPE on log returns near zero, or a diagnostic on too few observations,
  is shown as "not defined" with a reason rather than as an extreme number.
- **Neural-network nondeterminism**: RNN/LSTM results are seeded from configuration; the report
  notes that results are reproducible on the same hardware and library versions.
- **Long runtimes**: RNN/LSTM refit per fold is the dominant cost, so the default report grid runs
  them at horizon 1 only (16 required combinations); the comparison notebook also allows a smaller
  grid or date range for quick runs, and the report states which grid produced its numbers.

## Requirements *(mandatory)*

### Functional Requirements

**Analysis functions (in project source code)**

- **FR-001**: The system MUST provide reusable functions for: return summary statistics (including
  skewness, excess kurtosis and a normality test), stationarity tests (Augmented Dickey-Fuller and a
  stationarity-null complement), Ljung-Box tests on a series and on its squares at a list of lags,
  an ARCH effect test, and ACF/PACF values. Each returns a structured result (statistic, p-value,
  parameters used, verdict) rather than printed text.
- **FR-002**: Verdicts MUST come from the p-value and a significance level read from configuration;
  lag lists, the rolling-volatility window and other analysis settings MUST also come from
  configuration, not literals in code or notebooks.
- **FR-003**: Annualized statistics MUST use the annualization factor derived from the asset's
  calendar in configuration (BTC: 7-day week).
- **FR-004**: The system MUST provide model diagnostic functions that apply the Ljung-Box and
  normality checks to GARCH standardized residuals and to the Kalman filter's standardized
  innovations, using only the models' public interface and their documented extra methods.

**Notebooks**

- **FR-005**: The project MUST include, in a fixed run order: (1) a BTC exploratory and diagnostics
  notebook (US1), (2) a development-period model comparison and freeze notebook (US2) and (3) a
  holdout evaluation notebook (US3).
- **FR-006**: Notebooks MUST import all logic from project source code and MUST NOT define any
  function, statistic, model or rule that a reported result depends on; they may only load, call,
  display and plot.
- **FR-007**: The EDA and comparison notebooks MUST obtain data only through the project's standard
  loaders and MUST show only dates before the holdout cutoff. They MUST refuse to run, before
  loading any data, when the configuration is in final-evaluation mode, with a message telling the
  author to switch `holdout.mode` back to `dev`. The guard MUST live in project source code so it is
  tested.
- **FR-008**: Every metric table shown in a notebook or the report MUST state the asset, date range,
  target, horizon, validation scheme, whether it comes from walk-forward or the final holdout, and,
  for backtest figures, the cost assumption and both gross and net results.
- **FR-009**: Notebooks MUST save the figures and tables used by the report to a fixed location in
  the repository so the report can reference them.
- **FR-009a**: The report figures and tables, every frozen manifest, the saved holdout results and
  the holdout run records MUST be stored in tracked (not gitignored) locations outside `data/`, so a
  fresh checkout shows them and can reload holdout results without re-running the holdout. Raw and
  cached market data MUST stay gitignored under `data/`.

**Model comparison and freeze**

- **FR-010**: The default comparison grid MUST cover GARCH, Kalman Filter, RNN and LSTM for both
  targets at horizon 1, and GARCH, Kalman Filter and the naive baseline for both targets at horizons
  5 and 10 (16 required combinations, naive baseline always included). RNN and LSTM at horizons 5
  and 10 MAY be added through configuration. The comparison MUST use the project's existing
  walk-forward comparison and backtest comparison.
- **FR-011**: A model that fails MUST be reported with its error without stopping the other models.
- **FR-011a**: The EDA MUST use the configured EDA start date (default 2014-09-17, the full BTC
  history); the development comparison, the frozen manifest and the holdout fit MUST use the
  configured comparison start date (default 2018-01-01).
- **FR-012**: The comparison grid (models, targets, horizons, date range) MUST be configurable so a
  reduced grid can be run quickly; the FR-010 grid is the default for the report.
- **FR-013**: The system MUST provide a freeze step that records a manifest of the final
  configuration: per model its settings, target and horizon, plus the seed, development date range,
  validation settings, backtest settings, price source and code version, with a creation timestamp
  and a content fingerprint.
- **FR-014**: A freeze MUST NOT overwrite an earlier manifest with different content; each distinct
  manifest is kept, and the latest one is the active one.

**Holdout run**

- **FR-015**: The holdout step MUST run only when the configuration is in final-evaluation mode and
  MUST refuse otherwise, reading no holdout data.
- **FR-016**: The holdout step MUST refuse to run without an active frozen manifest, or when the
  current model, validation or backtest settings differ from it, and MUST name the differences.
- **FR-017**: For each frozen model, the holdout step MUST fit once on development data and score
  on the holdout period using the project's existing final evaluation, then backtest those forecasts
  with the configured costs against buy-and-hold.
- **FR-018**: Every holdout run MUST be recorded with its time, the manifest fingerprint, the
  models evaluated and whether it was forced, in addition to the existing holdout access and
  final-evaluation logs; results MUST show the count of recorded runs for the manifest and the
  total number of completed holdout runs across all manifests. A manifest frozen after any
  holdout run had already completed MUST be flagged as "frozen after the holdout had been seen" in
  the results and the report.
- **FR-018a**: The holdout step MUST save the results of a completed run. When a completed run
  already exists for the active manifest, the step MUST reload those saved results without reading
  holdout data or fitting any model, unless the author explicitly forces a re-run. A forced re-run
  MUST be recorded as forced, and the results and the report MUST flag that the holdout was
  evaluated more than once for that manifest. An incomplete (crashed) run does not count as
  completed.
- **FR-019**: Holdout results MUST be shown next to the same configuration's walk-forward results
  from the development period. Saved walk-forward results produced with different settings than the
  frozen manifest MUST NOT be shown as the comparison; the walk-forward columns are then empty with
  a note.

**Report**

- **FR-020**: The project MUST include a final report document in `docs/` covering the sections
  listed in US4, including the GARCH initial-variance discussion, the expected drift-line price
  path for GARCH, the naive-baseline comparison for price targets, filtered-only Kalman states, the
  validation and backtest rules, holdout results, limitations and reproduction steps.
- **FR-021**: The report MUST contain no hand-typed metric (its tables and figures are the FR-009
  outputs) and MUST state the manifest fingerprint used for its holdout section.

**Testing**

- **FR-022**: Every new source module MUST have offline tests on synthetic or fixture data,
  including recovery of expected verdicts on known processes (white noise, random walk, simulated
  GARCH) and leakage tests showing that the analysis and comparison paths cannot reach holdout data
  in development mode, that the EDA/comparison guard refuses in final-evaluation mode before any
  data is loaded (FR-007), and that the holdout step refuses in the cases of FR-015 and FR-016.
- **FR-023**: The notebooks MUST be executable end to end by an automated check (marked as slow or
  network as appropriate) so that a broken notebook is detected.

### Key Entities

- **Analysis settings**: significance level, Ljung-Box lag list, ACF/PACF maximum lag, rolling
  volatility window, EDA start date (default 2014-09-17), comparison start date (default
  2018-01-01), comparison grid (models, targets, horizons). Lives in configuration.
- **Test result**: name of the test, series tested, statistic, p-value, parameters (lags, regression
  type), significance level, verdict.
- **Frozen manifest**: the recorded final configuration (per-model settings, targets, horizons,
  seed, development range, validation/backtest settings, price source, code version), creation time
  and content fingerprint. One manifest is active at a time; earlier ones are kept.
- **Holdout run record**: time, manifest fingerprint, models evaluated, holdout date range, status
  (completed or incomplete), whether it was forced, and a pointer to the saved results. At most one
  unforced completed run exists per manifest.
- **Report artifacts**: the saved figures and tables produced by the notebooks and referenced by the
  report. Committed to git together with manifests, saved holdout results and run records.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All three notebooks run top to bottom without manual edits on a fresh checkout with
  cached data, in the documented order.
- **SC-002**: 100% of dates shown by the EDA and comparison notebooks are before the holdout cutoff,
  verified by an automated check.
- **SC-003**: On synthetic processes at the 5% level, the analysis functions detect a false null in
  at least 95% of repeated simulations (for example, ADF finds white noise stationary, simulated
  GARCH shows autocorrelation in squared returns) and keep a true null in at least 90% (white noise
  not rejected by Ljung-Box, random walk not found stationary by ADF). The 90% bound allows for
  sampling noise (about 3 standard deviations over 200 runs) around the test's nominal 95%.
- **SC-004**: The development comparison reports results (or a stated failure) for 100% of the
  combinations in the configured grid (by default the 16 of FR-010: 4 models × 2 targets at horizon
  1, plus GARCH and Kalman × 2 targets at horizons 5 and 10), each with the naive baseline.
- **SC-005**: The holdout step refuses in 100% of the tested refusal cases (development mode, no
  manifest, settings differing from the manifest) and reads no holdout data when it refuses.
- **SC-006**: Every metric table in the report carries all required labels (asset, date range,
  target, horizon, scheme, walk-forward or holdout source, cost assumption with gross and net for
  backtests), checked by review against FR-008.
- **SC-007**: Re-running the notebooks with the same configuration and cached data reproduces the
  report's development-period metrics exactly for GARCH, Kalman and the naive baseline, and within
  normal floating-point tolerance for RNN/LSTM on the same machine.
- **SC-008**: A reader can find, for each model family, whether it beat the naive baseline on the
  holdout, both on forecast error and on net backtest return, in under 5 minutes of reading.

## Assumptions

- The analysis focuses on BTC-USD as the main asset; the analysis functions work for any configured
  ticker, but the notebooks and report study BTC only.
- The EDA range starts at the earliest BTC-USD daily bar available from Yahoo Finance
  (2014-09-17); the development comparison and the frozen models start at 2018-01-01. Both start
  dates live in configuration, both ranges end at the day before the holdout cutoff (2026-05-31),
  and the report states each range.
- The holdout period is from the configured cutoff (2026-06-01) to the latest available bar at the
  time of the run (about six months as of 2026-12-01).
- All models in the comparison grid are frozen and evaluated on the holdout, rather than only a
  "winner"; this avoids a selection step that the holdout cannot correct for, and the report
  compares them all.
- Default price source is the corrected close (spike-reversal fix), as elsewhere in the project;
  the EDA states how many bars were corrected.
- The report is a Markdown document in `docs/` with figures saved as image files; a PDF export is
  optional and out of scope for the requirements here.
- Switching `holdout.mode` between `dev` and `final_eval` remains a manual configuration edit, as
  required by the constitution; this feature does not add any code path that changes the mode.
- The softmax direction classifier (feature 010) is out of scope; if it is merged first, the report
  may mention it but this feature does not depend on it.
- The UI (features 006 and 008) is unchanged by this feature.
