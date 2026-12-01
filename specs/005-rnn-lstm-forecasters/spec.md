# Feature Specification: RNN and LSTM Forecasters

**Feature Branch**: `005-rnn-lstm-forecasters`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (empty; taken from roadmap row 005 in `CLAUDE.md`) "Shared sequence
windowing, a scaler fit on the training window only, and a trainer. RNN and LSTM with linear output
and MSE loss. 2–3 layers, ~16 units. Chronological early stopping. Price target = return then
rebuild, checked against the naive baseline. Multi-step h ∈ {1, 5, 10}."

## Clarifications

### Session 2026-12-01

- Q: Should the RNN/LSTM inputs use only the asset's own past log returns, or also the lagged
  factor columns from the data panel (DXY, VIX, S&P 500, ETH)?
  → A: Own past log returns only. Factor columns are not inputs, and there is no configuration
  option to add them in this feature (FR-010).
- Q: Should the RNN/LSTM also return a forecast uncertainty (`sigma` with `lower`/`upper` interval
  bounds), or only a point forecast?
  → A: Add uncertainty. `sigma` is taken from the spread of the model's errors on the
  early-stopping validation slice. `lower` and `upper` are normal intervals at a configured
  level. No dropout sampling is used, so forecasts stay deterministic (FR-026 to FR-028).
- Q: How long may one RNN/LSTM fit take on CPU, given that walk-forward refits a fresh model on
  every fold?
  → A (revised by the user): the 5-second limit applies only to fast tests and does not lower
  the production defaults. Production keeps `max_epochs = 200` with early stopping (patience
  10–20) in `configs/`. Fast tests use a test-only configuration, for example `max_epochs = 3` on
  small synthetic data, and each one MUST finish within 5 seconds. Tests that fully train a model
  on a window are marked `slow` and have no time limit (SC-005, SC-006).
- Q: If a trained network ends up predicting almost the same value every day (common on noisy
  daily returns, where it effectively learns "always forecast the average"), should the system
  just accept that, flag it, or fail the fit?
  → A: Accept it, but flag it. The training summary reports a "collapsed" flag when the spread of
  the model's forecasts on the validation slice is below a configured fraction (default 10%) of
  the target's spread there. The fit never fails because of collapse (FR-029).

## User Scenarios & Testing *(mandatory)*

The primary user is the researcher comparing the four model families (GARCH, Kalman, RNN, LSTM).
The secondary consumers are the walk-forward validation layer (feature 002), the UI (feature 006)
and the backtester (feature 007). They use these two models only through the unified forecaster
contract from feature 001.

### User Story 1 - Forecast log returns with an RNN or an LSTM (Priority: P1)

The researcher builds an RNN or an LSTM forecaster for the log-return target with a horizon `h`.
They fit it on a training window, then ask it to forecast a test window. The model learns from
fixed-length windows of past log returns. For each test date it outputs one log-return forecast,
using only information available `h` bars earlier.

**Why this priority**: log returns are the series these networks model natively. This story
covers the shared machinery: windowing, train-only scaling, the trainer and early stopping. Every
other story builds on it.

**Independent Test**: fit each model on a synthetic return series with known short-term
dependence, such as an AR(1) process. Check that it passes the contract conformance check,
including the perturbation leakage test. Check that its out-of-sample error is clearly lower than
that of a forecast that always predicts zero.

**Acceptance Scenarios**:

1. **Given** an unfitted RNN or LSTM with target log return and horizon 1, **When** it is fitted
   on a training window and asked to forecast a test window, **Then** it returns one forecast per
   test date, indexed by the test dates, labelled with the model name, the target and the horizon.
2. **Given** a fitted model, **When** test rows after position `i − h` are changed, **Then** the
   forecast at test position `i` does not change.
3. **Given** the same data, configuration and seed, **When** the model is fitted and used to
   forecast twice, **Then** both runs produce identical forecasts.
4. **Given** a model that has not been fitted, **When** a forecast is requested, **Then** it is
   rejected with a "not fitted" error.

---

### User Story 2 - Forecast prices by forecasting returns and rebuilding the price (Priority: P1)

The researcher picks the price target. The model does not learn prices directly. A network trained
on price levels almost always learns "tomorrow ≈ today", which looks accurate but predicts
nothing. Instead the model forecasts the cumulative log return over the next `h` bars and turns it
into a price: the last price known at decision time times `exp(forecast return)`.

**Why this priority**: the guideline requires both targets for every model, and the UI lets the
user pick either one. Rebuilding from returns is the only way to make price forecasts that mean
something.

**Independent Test**: fit the price-target model on a synthetic price path. Check the following:

- each price forecast equals the last known price times `exp` of the model's return forecast for
  that date;
- the model passes the conformance check;
- a walk-forward comparison reports its error next to the naive "tomorrow = today" baseline.

**Acceptance Scenarios**:

1. **Given** a price-target model with horizon `h`, **When** it forecasts test position `i`,
   **Then** the forecast equals the close at position `i − h` times `exp` of the forecast
   cumulative log return over bars `i − h + 1` to `i`. For the first `h` test rows, the last
   training close is the anchor.
2. **Given** a price-target model, **When** it is compared with the naive baseline on the same
   walk-forward folds, **Then** the comparison reports its RMSE and MAE ratios to the baseline. A
   ratio of 1 or more is reported plainly, not hidden.
3. **Given** a price-target model, **When** the anchor close needed for a forecast is missing,
   **Then** the most recent earlier close that is available is used instead.

---

### User Story 3 - Forecast several bars ahead (Priority: P2)

Trading strategies use forecasts 5 and 10 bars ahead. The researcher builds either model with a
horizon of 1, 5 or 10. For horizon `h`, the forecast for each test date uses only data up to `h`
bars before it. The model is trained directly for that horizon, and its forecasts are not fed back
in as inputs.

**Why this priority**: the roadmap requires every model to support h ∈ {1, 5, 10}, and the
strategies in feature 007 depend on it. Horizon 1 alone already gives a usable model, so this is
P2.

**Independent Test**: for each horizon in {1, 5, 10}, fit both models on a synthetic series. Check
that they pass conformance, which runs the leakage test at that horizon. Check that walk-forward
with a purge gap of at least `h` completes and produces one scored forecast per test row.

**Acceptance Scenarios**:

1. **Given** horizon 5 and the log-return target, **When** the model forecasts test position `i`,
   **Then** the forecast is for the log return on that date, and it uses only data up to position
   `i − 5`.
2. **Given** horizon 10 and the price target, **When** the model forecasts test position `i`,
   **Then** the forecast is the close at position `i − 10` times `exp` of the forecast 10-bar
   cumulative log return.
3. **Given** horizon `h > 1`, **When** the early-stopping validation slice is cut from the end of
   the training window, **Then** at least `h` rows separate the last fitting sample's target from
   the first validation sample's target, so the two slices share no target information.

---

### User Story 4 - Configure and reproduce training (Priority: P3)

The researcher changes the network size, the input window length, the training settings and the
early-stopping rules in each model's own configuration file. No code changes are needed. A run
with the same data, configuration and seed is fully reproducible on CPU.

**Why this priority**: the constitution requires hyperparameters to live in configuration and
experiments to be reproducible. The defaults are enough for P1–P2, so tuning is P3.

**Independent Test**: edit a value in the model configuration, such as the hidden size. Check that
the built model reflects it. Check that two runs with the same seed give identical forecasts, and
that runs with different seeds may differ.

**Acceptance Scenarios**:

1. **Given** the RNN and LSTM configuration files, **When** a model is built with no explicit
   overrides, **Then** it uses the configured values for layers, hidden units, input window length,
   learning rate, batch size, maximum epochs, early-stopping patience, validation fraction, interval level and collapse threshold.
2. **Given** a configured number of layers outside 1–3 or a non-positive hidden size, window
   length or epoch count, **When** a model is built, **Then** it is rejected with an error naming
   the setting and the allowed range.
3. **Given** a fitted model, **When** its training summary is inspected, **Then** it reports the
   number of epochs run, the epoch with the best validation loss and the final fitting and
   validation losses.

---

### Edge Cases

- **Training window too short**: if the training window cannot yield enough fitting samples plus
  a non-empty validation slice for the configured window length and horizon, `fit` raises an error
  that states how many rows are needed and how many were given.
- **History for the first test rows**: the input window for an early test date reaches back into
  the training window. The model keeps the tail of the training data it needs at fit time, so
  every test row gets a forecast.
- **Missing values in inputs**: a missing log return inside an input window is treated as no
  change (0) after scaling is applied, so a forecast is still produced. Training samples whose
  target is missing are dropped. The number of dropped samples is reported in the training
  summary.
- **The first return is undefined**: the log-return series starts with a missing value, because
  the first bar has no prior close. This is handled like any other missing input.
- **Constant series**: if the training returns have zero spread, the scaler uses a spread of 1 so
  that no division by zero occurs. The model still fits and forecasts finite values.
- **Non-positive prices**: CL=F closed below zero on 2020-04-20, so its log return is undefined.
  For the price target, a non-positive anchor close cannot be rebuilt by multiplication. The
  forecast for that date falls back to the most recent earlier positive close, and the fallback is
  counted in the training summary.
- **Non-finite training loss**: if the loss becomes non-finite during training, `fit` stops and
  raises an error naming the epoch. It never returns a model with non-finite weights.
- **Calendars**: window lengths and horizons are counted in rows of the asset's own calendar.
  That is 7 days a week for BTC and weekdays for FX and futures.
- **No early stopping triggered**: if validation loss keeps improving until the maximum epoch
  count, training ends there and the best-validation weights are kept.
- **Collapsed model**: if the network learns a near-constant forecast, the fit still succeeds and
  forecasts are returned as usual. The training summary sets the collapsed flag (FR-029).

## Requirements *(mandatory)*

### Functional Requirements

**Models and contract**

- **FR-001**: The system MUST provide two forecasters, `rnn` and `lstm`. Each one follows the
  unified forecaster contract: built with a target and a horizon, `fit(train_df) -> self`,
  `predict(test_df) -> table`. Both MUST pass the contract conformance check, including the
  perturbation leakage test.
- **FR-002**: Both models MUST support the price target and the log-return target.
- **FR-003**: Both models MUST support every horizon in {1, 5, 10}, and any other integer horizon
  of at least 1 that the contract allows.
- **FR-004**: The forecast table MUST have one `y_pred` per test row, indexed by the test dates,
  with metadata naming the model, the target and the horizon. It MUST also contain `sigma`,
  `lower` and `upper` (FR-026 to FR-028). It MUST NOT contain model-specific columns.
- **FR-005**: The forecast at test position `i` MUST depend only on the training window and on
  test rows at positions `≤ i − h`.
- **FR-006**: Forecasting MUST NOT change the model. A fitted model gives the same forecasts for
  the same input every time it is asked.

**Architecture (guideline fidelity)**

- **FR-007**: The RNN MUST follow the guideline's recurrence: `a(t) = b + W h(t−1) + U x(t)`,
  `h(t) = tanh(a(t))`, `o(t) = c + V h(t)`.
- **FR-008**: The LSTM MUST follow the guideline's cell: input, forget and output gates, candidate
  memory `C̃(t)`, cell update `c(t) = f∘c(t−1) + i∘C̃(t)`, hidden state `h(t) = o∘tanh(c(t))`,
  output `y(t) = h(t) W_y + b_y`.
- **FR-009**: Both models MUST stack 1 to 3 recurrent layers, with defaults of 2 layers and 16
  hidden units. Both MUST use a linear output and mean-squared-error loss. A softmax output is
  out of scope here; it belongs to feature 010.

**Inputs, targets and windowing**

- **FR-010**: Inputs MUST be windows of the most recent `L` log returns, where the window length
  `L` comes from configuration. Inputs are the same for both targets. Only the asset's own log
  returns are used. Any other columns in `train_df` or `test_df`, such as panel factor columns,
  MUST be ignored.
- **FR-011**: For a sample whose decision time is bar `t`, the training target MUST be the
  cumulative log return over bars `t + 1` to `t + h`. For the log-return target with `h > 1`, the
  training target MUST be the single log return at bar `t + h`, which is what the forecast table
  scores.
- **FR-012**: For the price target, the forecast MUST be the close at the decision time times
  `exp` of the forecast cumulative log return (US2 scenario 1).
- **FR-013**: Windowing MUST be a single shared component used by both models. It MUST be covered
  by a dedicated leakage test proving that each sample's inputs end at or before its decision time
  and that its target lies strictly after it.

**Scaling (leakage)**

- **FR-014**: Inputs and targets MUST be standardized with a scaler fit only on the fitting
  portion of the training window, which excludes the early-stopping validation slice. The fitted
  scaler MUST be reused, never refit, for the validation slice and for every test forecast.
  Forecasts MUST be converted back to the original units before they are returned.
- **FR-015**: A leakage test MUST show that changing test-window or validation-slice values does
  not change the fitted scaler.

**Training and early stopping**

- **FR-016**: The early-stopping validation slice MUST be the chronologically last part of the
  training window, sized by a configured fraction. It MUST NOT be sampled at random. A gap of at
  least `h` rows MUST separate the targets of the fitting samples from those of the validation
  samples.
- **FR-017**: Training samples MUST be presented in chronological order and never shuffled.
- **FR-018**: Training MUST stop when the validation loss has not improved for a configured
  number of epochs (patience) or when the maximum epoch count is reached. The weights from the
  best validation epoch MUST be the ones kept.
- **FR-019**: After fitting, the model MUST expose a training summary with: epochs run, best
  epoch, final fitting and validation losses, dropped-sample count, the price-anchor fallback
  count, the residual spread `σ_r` and the collapsed flag (FR-029).
- **FR-020**: Training and forecasting MUST run on CPU, so that results do not depend on the
  hardware.

**Configuration and reproducibility**

- **FR-021**: Each model MUST read its hyperparameters from its own configuration file, one for
  the RNN and one for the LSTM. The settings are layers, hidden units, window length, learning
  rate, batch size, maximum epochs, patience, validation fraction, interval level and collapse threshold. Explicit constructor
  arguments MUST override configured values. The horizon MUST come from the experiment
  configuration when the model is built through the standard from-configuration path.
- **FR-022**: Invalid hyperparameters MUST be rejected when the model is built, with an error
  naming the setting and its allowed range (US4 scenario 2).
- **FR-023**: Training MUST be seeded from the experiment configuration's seed. With the same
  data, configuration and seed, two fits MUST produce identical forecasts.
- **FR-024**: This feature MUST NOT edit shared files other than the dependency list. The model
  registry and UI wiring belong to feature 006.

**Evaluation against the baseline**

- **FR-025**: Both models MUST run unchanged through the walk-forward runner and the model
  comparison from feature 002, which adds the naive baseline. For the price target, the test suite
  MUST include a walk-forward comparison that reports each model's error ratio to the naive
  baseline.

**Forecast uncertainty**

- **FR-026**: At fit time, the model MUST estimate a residual spread `σ_r`. It is the
  root-mean-square error of its own forecasts on the early-stopping validation slice, measured in
  the units the network predicts: the single log return for the log-return target, the `h`-bar
  cumulative log return for the price target. If the validation slice has fewer than 2 samples,
  `fit` MUST raise the "training window too short" error. `σ_r` is fixed after fitting and never
  re-estimated from test data.
- **FR-027**: For the log-return target, `sigma = σ_r` on every row, and the bounds are
  `y_pred ∓ z·σ_r`. `z` is the standard-normal quantile for a configured interval level, with a
  default of 0.95.
- **FR-028**: For the price target, the bounds MUST be `anchor·exp(r̂ ∓ z·σ_r)`, where `anchor` is
  the close at the decision time and `r̂` is the forecast cumulative log return, so both bounds are
  always positive. `sigma` MUST be reported in price units as `y_pred·σ_r`, a first-order
  approximation. On every row `lower ≤ y_pred ≤ upper` MUST hold.

**Collapse detection**

- **FR-029**: After fitting, the model MUST compare the standard deviation of its forecasts on
  the early-stopping validation slice with the standard deviation of the true targets there. If
  the ratio is below a configured collapse threshold (default 0.10), the training summary MUST set
  `collapsed = true` and record the ratio. Collapse MUST NOT raise an error or change the
  forecasts. A test MUST show that the flag is set when the validation forecasts are constant, and
  that it is not set for a model trained on the SC-002 AR(1) series.

### Key Entities

- **Sequence window**: one training or forecasting sample. It has a decision time `t`, the `L`
  most recent log returns up to `t` as input, and, during training, the target for horizon `h`.
- **Fitted scaler**: the mean and spread of inputs and targets, learned from the fitting portion
  only. It is stored with the model and reused for validation and test data.
- **Recurrent forecaster (RNN / LSTM)**: a contract-conforming model with a target, a horizon, its
  hyperparameters, trained weights, its fitted scaler, the training-history tail it needs for
  early test rows and its training summary.
- **Training summary**: epochs run, best epoch, fitting and validation losses, dropped-sample
  count, anchor fallback count, the residual spread `σ_r` and the collapsed flag.
- **Model configuration**: one file per model with the architecture, window length, optimizer
  settings and early-stopping settings.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Both models pass the contract conformance check for both targets and for every
  horizon in {1, 5, 10}. That is 12 combinations, with zero failures.
- **SC-002**: On a synthetic AR(1) log-return series with coefficient 0.5 and at least 1,500
  rows, each model's out-of-sample RMSE at horizon 1 is at least 10% lower than that of an
  always-zero forecast. It is also within 15% of the RMSE of the true AR(1) predictor.
- **SC-003**: Every leakage test for this feature passes: windowing, the scaler, the early-stopping
  split and the perturbation test.
- **SC-004**: Fitting and forecasting twice with the same seed gives forecasts that are identical
  to the last digit.
- **SC-005**: Every fast test of this feature finishes within 5 seconds on a typical laptop CPU.
  Fast tests use a test-only configuration, for example `max_epochs = 3` with a tiny network, on
  small synthetic data. This limit applies only to fast tests. The production defaults in
  `configs/` (`max_epochs = 200` with early stopping) MUST NOT be lowered to meet it. Tests that
  fully train a model on a window, such as those for SC-002 and SC-008, are marked `slow` and have
  no time limit.
- **SC-006**: The offline test suite for this feature, without `slow` tests, finishes in under 60
  seconds on CPU. The default `pytest` run leaves out `slow` tests, the same way it already leaves
  out `network` tests, and `pytest -m slow` runs them.
- **SC-007**: In a walk-forward run on a price series, every price forecast is a finite positive
  number, and the error ratio to the naive baseline is reported for each model.
- **SC-008**: On the synthetic AR(1) series from SC-002, the share of test returns that fall inside
  the 95% interval is between 88% and 99%, for both models at horizon 1.

## Assumptions

- **Inputs are univariate**: models use only the asset's own past log returns. Factor columns
  from the data panel (DXY, VIX, S&P 500, ETH) are out of scope for this feature. This was
  confirmed in Clarifications.
- **Direct multi-step**: each horizon gets its own trained model, which predicts `h` bars ahead
  directly. Forecasts are not fed back in as inputs.
- **Test-only configuration**: fast tests never read the production model configurations for
  epoch counts. They pass small values explicitly, through a test configuration or constructor
  overrides, so production defaults and test speed can change independently.
- **Constant residual spread**: `σ_r` is a single number per fitted model. It does not change
  with volatility; GARCH covers time-varying volatility. Dropout sampling was rejected because it
  makes forecasts random, which would break reproducibility and the leakage check.
- **Default settings**: window length 20, 2 layers, 16 hidden units, learning rate 1e-3, batch
  size 32, at most 200 epochs, patience 10 (allowed range 10–20 for production tuning), validation fraction 0.15, interval level 0.95, collapse threshold 0.10. All are configurable and
  tunable through walk-forward.
- **No shuffling**: training batches follow chronological order. This applies the constitution's
  "never shuffled" rule literally, even though shuffling independent windows inside the fitting
  portion would not leak.
- **Plain tanh RNN**: the RNN's `f` in the guideline is taken to be `tanh`, the standard choice
  and the one that matches the LSTM's activations.
- **Dependency**: a deep-learning library (PyTorch, per the constitution's technology list) is
  added to the dependency list. This feature depends on feature 001 (data layer, scaler, contract)
  and is checked against feature 002 (walk-forward runner and comparison).
- **Out of scope**: the softmax direction classifier (feature 010), UI wiring and the model
  registry (feature 006), and hyperparameter search.
