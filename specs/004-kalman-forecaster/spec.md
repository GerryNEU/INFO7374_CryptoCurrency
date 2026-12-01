# Feature Specification: Kalman Filter Forecaster

**Feature Branch**: `004-kalman-forecaster`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (none typed; taken from roadmap row 004 in `CLAUDE.md`) "Linear Gaussian
state space (local level or local linear trend) for both targets. Filtered only (no smoother). Q/H
by MLE. Exposes standardized innovations. Multi-step h ∈ {1,5,10}. Tests recover known parameters on
a random walk plus noise."

## Clarifications

### Session 2026-12-01

- Q: For the price target, should the filter model the log of the price or the raw price level?
  → A: Log scale by default, raw level as a configuration option. The point forecast is the
  back-transformed median, so intervals are asymmetric in price units (FR-005).
- Q: For the log-return target, should the filter model the return series directly or derive
  returns from a log-price filter? → A: Filter the return series directly with the chosen state
  model (FR-002a).
- Q: If maximum likelihood fails to converge, return forecasts or stop with an error? → A: Keep
  the best estimate, set the convergence flag to false and warn. Raise only if an estimate is
  non-finite or a variance is negative (FR-010).

## User Scenarios & Testing *(mandatory)*

The primary user is the researcher comparing the four forecasting model families (GARCH, Kalman,
RNN, LSTM) on the course asset universe, with Bitcoin as the main asset. Secondary consumers are
the walk-forward validation layer (feature 002), the forecast UI (feature 006) and the backtester
(feature 007). All of them use the forecaster only through the unified model contract from
feature 001. This feature adds the Kalman filter family, the second of the four guideline models.

The guideline defines the model as a linear Gaussian state space:

- measurement `y_t = Z α_t + ε_t`, with `ε_t ~ N(0, H)`;
- transition `α_t = T α_{t-1} + η_t`, with `η_t ~ N(0, Q)`.

### User Story 1 - Forecast either target with a local-level Kalman filter (Priority: P1)

The researcher builds a Kalman forecaster for an asset, a target (price or log return) and a
horizon. They fit it on a training window and ask for forecasts over a test window. The noise
variances `Q` and `H` are estimated from the training window by maximum likelihood. The forecasts
come back in the standard forecast table, with a point forecast, a forecast standard deviation and
prediction-interval bounds. Because the model follows the shared contract, the researcher can
drop it into the walk-forward comparison next to the naive baseline without any adapter code.

**Why this priority**: The guideline requires a Kalman filter model for both targets. Without this
story the feature delivers nothing. A local-level model (random walk plus noise) is the simplest
state space that meets the guideline and is the natural default.

**Independent Test**: Fit the forecaster on a synthetic random-walk-plus-noise series and on a
small fixture of real prices, for each target and for horizons 1, 5 and 10. Run the shared
conformance check (schema, attributes, no input mutation, perturbation leakage test) and a
walk-forward comparison against the naive baseline.

**Acceptance Scenarios**:

1. **Given** an unfitted Kalman forecaster for target "price" and horizon 1, **When** it passes
   through the shared conformance check with a training and a test window, **Then** the check
   passes: the output is indexed like the test window, has `y_pred`, `sigma`, `lower` and `upper`
   and nothing else, and carries the model name, target and horizon.
2. **Given** the same setup for target "log return", **When** the conformance check runs,
   **Then** it passes as well.
3. **Given** a fitted forecaster, **When** the researcher forecasts a test window, **Then** every
   `lower` ≤ `y_pred` ≤ `upper`, every `sigma` is positive, and the interval width follows the
   configured confidence level.
4. **Given** a forecaster that has not been fitted, **When** forecasts are requested, **Then** it
   fails with the shared "not fitted" error.
5. **Given** the Kalman forecaster and the naive baseline, **When** a walk-forward comparison runs
   on a fixture series, **Then** it completes, and every fold reports metrics for both models.

---

### User Story 2 - Trust that forecasts use filtered information only (Priority: P1)

The researcher needs to know that no forecast quietly uses data from the future. A Kalman model
can produce two kinds of state estimate: *filtered* estimates, which use only data up to each
time, and *smoothed* estimates, which use the whole sample, future rows included. Every forecast
this feature produces must come from filtered or predicted states only, never from smoothed
states. An `h`-step forecast for a test row may use the training window and only the test rows at
least `h` rows earlier. The model parameters are fixed at fit time and never re-estimated on test
data.

**Why this priority**: Leakage prevention is a non-negotiable project principle. Smoothed states
are the most likely way for a Kalman model to leak, because the library returns them alongside
the filtered ones and they look better. A leaking model would inflate every metric and backtest
built on it.

**Independent Test**: Perturb or append future test rows and confirm that earlier forecasts,
intervals and innovations stay exactly the same. Confirm that refitting is not triggered by
forecasting.

**Acceptance Scenarios**:

1. **Given** a fitted forecaster with horizon `h` and a test window, **When** every test row from
   position `i − h + 1` onward is replaced with arbitrary values, **Then** the forecast at
   position `i` (point, sigma and interval) is unchanged.
2. **Given** a fitted forecaster, **When** the test window is extended with extra rows at the end,
   **Then** the forecasts for the original rows are unchanged.
3. **Given** a fitted forecaster, **When** it forecasts two different test windows, **Then** its
   estimated parameters are identical before and after both calls.
4. **Given** a training window, **When** its last rows are perturbed versus left alone, **Then**
   the earlier standardized innovations of that window are unchanged (they depend only on the
   past).

---

### User Story 3 - Forecast several steps ahead (Priority: P1)

Planned strategies trade on T+5 and T+10 forecasts. The researcher builds the forecaster with
horizon 1, 5 or 10. The forecast for each test row is the `h`-step-ahead prediction made from the
filtered state `h` rows earlier. Its uncertainty grows with the horizon.

**Why this priority**: The project requires every model to support `horizon ∈ {1, 5, 10}`. Later
strategy features depend on it.

**Independent Test**: Fit the same model with horizons 1, 5 and 10 on one synthetic series, check
conformance for each, and compare forecast spreads.

**Acceptance Scenarios**:

1. **Given** horizon 5, **When** the forecaster runs through the conformance check, **Then** it
   passes, including the perturbation leakage test.
2. **Given** forecasts for the same test row at horizons 1, 5 and 10 with the same fitted
   parameters, **When** their `sigma` values are compared, **Then** sigma does not decrease as the
   horizon grows, and for a model with positive state noise it strictly increases.
3. **Given** horizon 10 and a test window with fewer than 10 rows, **When** forecasts are
   requested, **Then** every row still gets a forecast, made from the end of the training window
   (plus any earlier test rows that are at least 10 rows back).

---

### User Story 4 - Recover known parameters from simulated data (Priority: P2)

The researcher wants evidence that the estimation works, not just that the code runs. They
simulate a random walk plus noise with known `Q` and `H`, fit the model, and check that the
estimates land near the true values. They do the same for a local linear trend with known level,
slope and observation variances.

**Why this priority**: The constitution requires model tests to recover known parameters from
simulated processes. It also gives confidence for the final report. It ranks below P1 because
the forecaster is usable without it, but the feature is not done without it.

**Independent Test**: Simulate with fixed seeds, fit, and compare the estimated variances with
the truth within a stated tolerance.

**Acceptance Scenarios**:

1. **Given** a simulated random walk plus noise of 2,000 observations with known `Q` and `H`
   (signal-to-noise ratio `Q/H` between 0.1 and 10), **When** the local-level model is fitted,
   **Then** each estimated variance is within 25% of its true value.
2. **Given** a simulated local linear trend of 2,000 observations with known variances, **When**
   the local-linear-trend model is fitted, **Then** the level and observation variances are
   within 25% of the truth, and the slope variance is within 50% (slope noise is harder to
   identify).
3. **Given** a pure random walk (`H = 0`), **When** the local-level model is fitted, **Then** the
   estimated `H` is close to zero, and the one-step forecasts are close to the naive
   "tomorrow = today" forecast.

---

### User Story 5 - Choose the state model and settings from configuration (Priority: P2)

The researcher switches between a local-level model and a local-linear-trend model, and adjusts
the interval confidence level, by editing the Kalman model's own configuration file. No code
changes are needed, and every run states which settings it used.

**Why this priority**: The roadmap names both state models, and the constitution requires
hyperparameters to live in configuration. The default (local level) already satisfies the
guideline, so this ranks below the core stories.

**Independent Test**: Load the forecaster from configuration with each state model, fit on the
same series, and confirm that each passes conformance and that the reported settings match the
file.

**Acceptance Scenarios**:

1. **Given** the configuration selects the local linear trend, **When** the forecaster is built
   from configuration, **Then** it fits a model with a level and a slope state, and passes
   conformance for both targets.
2. **Given** an unknown state-model name in configuration, **When** the forecaster is built,
   **Then** it fails with an error listing the allowed names.
3. **Given** a fitted forecaster, **When** the researcher asks for its fitted summary, **Then**
   it reports the state model, the estimated variances, the log-likelihood, whether estimation
   converged, and the training-window size.

---

### User Story 6 - Inspect standardized innovations (Priority: P3)

The researcher asks the fitted forecaster for its one-step standardized innovations, `v_t / √F_t`,
over a training or test window. `v_t` is the one-step prediction error and `F_t` is its variance.
The researcher uses them for diagnostics (are they roughly white noise with unit variance?) and
later features use them for deviation-based signals and gain switching. They come from a separate
method, not from the forecast table, because the contract forbids model-specific forecast columns.

**Why this priority**: Not required for the guideline grade, but cheap to expose now and needed by
planned extensions.

**Independent Test**: On a correctly specified simulated series, check that the innovations have a
mean near 0 and a variance near 1, and that they obey the same no-future-data rule as forecasts.

**Acceptance Scenarios**:

1. **Given** a fitted forecaster and a window, **When** innovations are requested, **Then** the
   result is indexed like the window, with one value per row and a missing value where the
   observation is missing.
2. **Given** a correctly specified simulated series of 2,000 observations, **When** innovations
   are computed on a fresh test window, **Then** their sample mean is within 0.1 of 0 and their
   sample variance is within 0.15 of 1.
3. **Given** a forecast table from this forecaster, **When** its columns are inspected, **Then** it
   contains no innovation column.

---

### Edge Cases

- **Missing observations.** If training or test rows have a missing target (for example the first
  log return, or a gap in the data), the filter treats them as unobserved: it predicts through them
  without an update. Missing training rows do not stop estimation. Missing test rows still get a
  forecast.
- **Purge-gap rows.** Rows between training and the first scored test row are passed in as history
  (feature 002). The forecaster treats every row it is given in the test window as following the
  training window in order. It updates on them and does not score or refit on them.
- **Training window too short.** If the training window has fewer usable observations than the
  configured minimum, fitting fails with an error stating the minimum and the count found.
- **Non-convergence.** If maximum likelihood fails to converge, the forecaster keeps the best
  estimate found, records that estimation did not converge in its fitted summary, and emits a
  warning. It does not fail silently and does not substitute hard-coded variances. If the best
  estimate is non-finite or has a negative variance, fitting fails with an error.
- **Boundary variances.** An estimated variance at or near zero (for example `H ≈ 0` on a pure
  random walk) is a valid result. Forecasts, sigma and intervals must stay finite and positive.
- **Non-positive prices.** When the price target is filtered in log space and the training window
  contains a zero or negative price (for example crude oil on 2020-04-20 with the raw price
  source), fitting fails with an error naming the first such date and pointing to the level-space
  option. In a window being forecast, the price is treated as missing and a warning names the date
  (FR-018).
- **Constant or near-constant series.** A series with zero variance in the training window causes
  fitting to fail with a clear error, instead of returning degenerate or infinite values.
- **Wide price ranges across assets.** The same configuration must work for EUR/USD (around 1) and
  BTC (tens of thousands) without manual rescaling.
- **Horizon longer than the test window.** Every row still gets a forecast (see User Story 3).

## Requirements *(mandatory)*

### Functional Requirements

**Model and contract**

- **FR-001**: The system MUST provide a Kalman filter forecaster that follows the unified model
  contract from feature 001: it is built with a target and a horizon, is fitted on a training
  window, forecasts a test window, and passes the shared conformance check.
- **FR-002**: The forecaster MUST support both targets, price and log return.
- **FR-002a**: For the log-return target, the state model MUST be applied directly to the
  log-return series (the observed `y_t` is the return). Return forecasts MUST NOT be derived from
  a filter on the log price.
- **FR-003**: The forecaster MUST support at least two linear Gaussian state models of the
  guideline's form: a **local level** model (random walk plus noise) and a **local linear trend**
  model (level and slope). Local level MUST be the default.
- **FR-004**: The forecast table MUST contain `y_pred`, `sigma`, `lower` and `upper`, and no other
  columns. `sigma` is the standard deviation of the `h`-step forecast in the target's units, and
  `lower`/`upper` bound a prediction interval at the configured confidence level. The forecast
  uncertainty MUST include both state noise and observation noise.
- **FR-005**: For the price target, the forecaster MUST by default filter the logarithm of the
  price and transform forecasts and interval bounds back to price units. In log space, `y_pred` is
  the back-transformed median of the forecast distribution and `lower`/`upper` are its
  back-transformed quantiles, so intervals are asymmetric in price units. Configuration MUST also
  allow filtering the price level directly, with symmetric intervals.

**Estimation**

- **FR-006**: The noise variances (`H`, and `Q` or its components) MUST be estimated by maximum
  likelihood on the training window only. Fixed variances MUST NOT be used outside tests.
- **FR-007**: The estimated parameters MUST stay fixed after fitting. Forecasting MUST NOT
  re-estimate them, whatever test window is passed in.
- **FR-008**: After fitting, the forecaster MUST expose a fitted summary with the state model, the
  estimated variances, the log-likelihood, a convergence flag and the number of training
  observations used.
- **FR-009**: Fitting MUST fail with a clear error when the training window has fewer usable
  observations than the configured minimum, or has zero variance.
- **FR-010**: When estimation does not converge, the forecaster MUST keep the best estimate,
  set the convergence flag to false, and emit a warning. It MUST raise an error only if an
  estimated parameter is non-finite or a variance is negative.

**Leakage prevention**

- **FR-011**: Every forecast MUST be derived only from filtered or predicted states. Smoothed
  states (which use future observations) MUST NOT be used anywhere in forecasting, intervals or
  innovations.
- **FR-012**: The forecast at test position `i` with horizon `h` MUST depend only on the training
  window and the test rows at positions `≤ i − h`. For `i < h`, it is the forecast made from the
  last available information before the test window, projected the appropriate number of steps.
- **FR-013**: The filter MUST carry its state continuously from the end of the training window
  into the test window. Each test row updates the state as it is observed, using the fixed
  parameters.
- **FR-014**: The tests MUST include dedicated leakage tests: the shared perturbation test for
  horizons 1, 5 and 10; an "append future rows" test; a parameter-immutability test; and a test that
  standardized innovations at a row do not change when later rows are perturbed.

**Multi-step forecasts**

- **FR-015**: The forecaster MUST support horizons 1, 5 and 10. The forecast for a test row MUST be
  the `h`-step-ahead prediction from the filtered state `h` rows earlier.
- **FR-016**: For a fixed fitted model, forecast `sigma` MUST be non-decreasing in the horizon.

**Missing data**

- **FR-017**: Missing target values in either window MUST be treated as unobserved: the filter
  predicts through them without an update, and the corresponding rows still receive forecasts.
- **FR-018**: When filtering in log space, a zero or negative price in the **training** window MUST
  cause an error that names the first offending date and mentions the level-space option. In a
  window being forecast, such a price MUST be treated as a missing observation, and a warning MUST
  name the first offending date. (Raising there would break the shared perturbation test, which
  can push perturbed future prices below zero; treating them as missing cannot affect earlier
  forecasts.)

**Innovations**

- **FR-019**: The fitted forecaster MUST provide a separate method that returns the one-step
  standardized innovations `v_t / √F_t` for a given window, indexed like that window, with a
  missing value for unobserved rows. The innovations MUST NOT appear in the forecast table.
- **FR-020**: Innovations on a test window MUST use the fitted parameters and only data up to and
  including each row (the one-step prediction error at row `t` uses information up to `t − 1`,
  plus the observation at `t`).

**Configuration and reproducibility**

- **FR-021**: All settings for this model MUST live in the model's own configuration file
  (`configs/models/kalman.yaml`), including at least: the state model, the price space (log or
  level), the interval confidence level, the minimum training size and the estimation iteration
  limit. The horizon MUST come from the shared experiment configuration, as for every model.
- **FR-022**: An invalid configuration value (unknown state model, unknown price space, confidence
  level outside (0, 1), non-positive minimum training size) MUST fail with an error naming the
  setting and its allowed values.
- **FR-023**: Results MUST be deterministic: fitting the same configuration on the same data twice
  MUST produce identical parameters and forecasts.
- **FR-024**: This feature MUST NOT modify shared files owned by other features (the model
  registry, shared configs other than its own model file, the UI). Any new dependency MUST be
  justified in the plan.

**Verification on known processes**

- **FR-025**: The tests MUST show that the local-level model recovers known `Q` and `H` from a
  simulated random walk plus noise, and that the local-linear-trend model recovers known variances
  from a simulated local linear trend, within the tolerances in User Story 4.

### Key Entities

- **Kalman forecaster**: A forecasting model of the Kalman family. Attributes: target, horizon,
  state model, price space, confidence level. Follows the unified contract.
- **State model**: The structure of the hidden state and how it evolves. Local level has one state
  (the level). Local linear trend has two (level and slope). Each defines the measurement and
  transition matrices of the guideline's equations.
- **Fitted parameters**: The maximum-likelihood estimates of the observation variance `H` and the
  state noise variances in `Q`, plus the log-likelihood and convergence status. Fixed after
  fitting.
- **Filter state**: The filtered state mean and covariance at the latest observed row, carried from
  the training window into the test window.
- **Forecast table**: The standard output (`y_pred`, `sigma`, `lower`, `upper`) indexed by the test
  window, with model name, target and horizon attached.
- **Standardized innovations**: One value per row of a window, `v_t / √F_t`, used for diagnostics
  and future signals. Returned separately from the forecast table.
- **Kalman model configuration**: The model's own settings file (state model, price space,
  confidence level, minimum training size, iteration limit).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The forecaster passes the shared conformance check for all 12 combinations of
  {price, log return} × {horizon 1, 5, 10} × {local level, local linear trend}.
- **SC-002**: On simulated random walk plus noise (2,000 observations, at least 3 different seeds
  and signal-to-noise ratios), each estimated variance is within 25% of its true value.
- **SC-003**: On a simulated local linear trend (2,000 observations), level and observation
  variances are within 25% of the truth and slope variance within 50%.
- **SC-004**: In 100% of leakage tests, forecasts, intervals and innovations at earlier rows are
  bit-for-bit unchanged when later rows are perturbed or appended.
- **SC-005**: Fitting on 2,000 daily observations and forecasting a 30-row test window takes under
  5 seconds on a typical laptop, so a 50-fold walk-forward run finishes in a few minutes.
- **SC-006**: The same configuration runs without errors or manual rescaling on all ten assets of
  the course universe (verified on fixtures that cover a crypto, a futures and an FX price level).
- **SC-007**: On a correctly specified simulated series, the empirical coverage of the 95%
  prediction interval on a test window of at least 500 rows is between 92% and 98%.
- **SC-008**: Running the same fit twice gives identical parameters and forecasts.
- **SC-009**: The offline test suite stays free of network access, and the whole Kalman test module
  runs in under 30 seconds.

## Assumptions

- **Description source.** No description was typed with the command. The roadmap row for feature
  004 and the Kalman section of `CLAUDE.md` were used as the description.
- **Spec number.** The directory uses 004 to match the roadmap and the branch, although 003 is the
  next free number in this worktree. Feature 003 (GARCH) is being built in a separate worktree.
- **Default state model.** Local level is the default because it is the guideline's simplest form
  and reduces to the naive forecast when observation noise is zero. Local linear trend is an
  option.
- **Log space for prices.** Filtering log prices keeps noise proportional to the price level, which
  suits assets from EUR/USD near 1 to BTC near 100,000. It also helps the estimation converge. The
  back-transformed point forecast is the median of the forecast distribution, and the interval
  bounds are its quantiles, so intervals are asymmetric in price units. Level space stays available
  for series with non-positive prices (confirmed in Clarifications).
- **Log-return target.** For log returns, the same state models apply to the return series. The
  local level then reads as a slowly moving mean return plus noise. Its forecasts will usually be
  close to the training mean; that is expected, and the feature does not aim to beat the naive
  baseline on returns.
- **Default confidence level.** 95%, set in the model's configuration file.
- **Default minimum training size.** About 30 usable observations, set in configuration.
- **No refit inside predict.** Parameters are re-estimated only when the validation layer refits a
  fresh model per fold (feature 002). Within a fold, the filter updates its state but not its
  parameters.
- **Library.** The plan will choose between the project's state-space library and a small
  hand-written filter. The spec only requires that smoothed states are never used.
- **Out of scope.** Exogenous regressors (factor columns), time-varying or switching gains, GARCH-
  style noise, regime switching, UI integration and the model registry (feature 006), and trading
  signals from innovations (later features).
- **Dependencies.** Feature 001 (data layer, unified contract, conformance check, naive baseline)
  is merged. Feature 002 (walk-forward validation) is merged and is used for the comparison
  scenario, but the forecaster itself does not depend on it.
