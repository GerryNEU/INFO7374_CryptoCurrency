# Feature Specification: GARCH(1,1) Forecaster

**Feature Branch**: `003-garch-forecaster`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (empty; taken from roadmap row 003 in `CLAUDE.md`) "GARCH(1,1) for
both targets. Initial variance `ω/(1−α−β)` by default, with an option for the guideline's
`ω/(1−α)`. Multi-step h ∈ {1,5,10}. Rebuilds the price path from forecast returns (a drift line
is expected). Outputs `sigma` and intervals."

## Clarifications

### Session 2026-12-01

- Q: When the fitted model comes out non-stationary (`α + β ≥ 1`), what should the model do?
  → A: Estimation is constrained to `α + β < 1`, so the long-run variance and the default
  initial variance always exist. The sample-variance fallback stays only as a safety net for
  numerically degenerate results, and is recorded when used (FR-002, FR-007, Edge Cases).
- Q: For the price target, should `y_pred` be the median or the mean of the forecast price
  distribution? → A: The median, `P_origin · exp(h · μ̂)`, with no variance correction and no
  config switch (FR-010).
- Q: Should the model offer Student-t innovations as a configurable option, or only normal
  innovations? → A: Normal is the default. Student-t is a config option. Tests cover both
  (FR-011, FR-014, FR-020).

## User Scenarios & Testing *(mandatory)*

The primary user is the researcher comparing the four model families on BTC-USD and the other
guideline assets. Secondary consumers are the walk-forward validation layer (feature 002), the UI
(feature 006) and the backtester (feature 007). They use this model only through the unified
forecaster contract from feature 001.

The model is GARCH(1,1) as written in the course guideline:

- mean equation `r_t = μ + σ_t ε_t`;
- variance equation `σ_t² = ω + α (r_{t−1} − μ)² + β σ_{t−1}²`;
- an initial variance `σ_1²` chosen by configuration (see User Story 3).

### User Story 1 - Forecast log returns with volatility and intervals (Priority: P1)

The researcher fits the GARCH model on a training window of daily log returns. They then ask for
forecasts over a test window. Each forecast row has:

- the expected return (`y_pred`);
- the forecast standard deviation (`sigma`);
- the lower and upper bounds of a prediction interval (`lower`, `upper`).

**Why this priority**: GARCH models returns and volatility natively. Its main value is the
volatility forecast. This is the smallest slice that gives a usable, gradable model.

**Independent Test**: simulate a GARCH(1,1) series with known parameters. Fit the model on the
first part, forecast the rest, and check the following:

- the estimated parameters land near the true values;
- the output passes the unified-contract conformance check, including the leakage test;
- `sigma` rises after large shocks and decays toward the long-run level in calm periods;
- the empirical coverage of the prediction interval is close to its nominal level.

**Acceptance Scenarios**:

1. **Given** 3,000 simulated returns with true `μ = 0.0005`, `ω = 0.00001`, `α = 0.08` and
   `β = 0.90`, **When** the model is fitted on the first 2,500 rows, **Then** each estimated
   parameter is within the tolerance stated in SC-001 of its true value.
2. **Given** a fitted model with horizon 1, **When** it forecasts a test window, **Then** the
   output has one row per test row, with the same dates. It has the columns `y_pred`, `sigma`,
   `lower` and `upper`, and is tagged with the model name, target `log_return` and horizon 1.
3. **Given** a fitted model, **When** a test row's return is unusually large in absolute value,
   **Then** `sigma` for the next forecast row is larger than it would have been after a small
   return.
4. **Given** the same training data, configuration and seed, **When** the model is fitted twice,
   **Then** the two forecast tables are identical.

---

### User Story 2 - Forecast prices by rebuilding them from return forecasts (Priority: P1)

The researcher picks the price target. The model still works on log returns internally. It turns
the return forecast into a price forecast using the last observed price. The interval comes from
the forecast variance of the cumulative return over the horizon. The result is a price forecast
with an interval that widens as volatility rises.

**Why this priority**: the guideline requires every model to support both targets. The
constitution requires return-native models to rebuild the price path when the target is price.

**Independent Test**: fit on a simulated or fixture price series with the price target. Check the
following:

- each price forecast equals the last observed price at the forecast origin, multiplied by the
  exponential of the forecast cumulative return;
- the output passes the conformance check;
- `lower < y_pred < upper` on every row.

**Acceptance Scenarios**:

1. **Given** a fitted price-target model with horizon `h`, **When** it forecasts a test row,
   **Then** `y_pred` equals the price observed `h` rows earlier times `exp(h · μ)`.
2. **Given** a constant-mean model, **When** the forecast price path is plotted over a test
   window, **Then** it is a smooth drift line that follows the realized price with a lag. The
   spec treats this as expected behaviour, not a defect, and the model documentation says so.
3. **Given** a high-volatility period, **When** price forecasts are made, **Then** the price
   intervals are wider than in a calm period of the same series.

---

### User Story 3 - Choose the initial variance convention (Priority: P1)

The researcher picks how the variance recursion is started, through the model's configuration:

- `unconditional` (default): `σ_1² = ω / (1 − α − β)`, the long-run variance of GARCH(1,1);
- `guideline`: `σ_1² = ω / (1 − α)`, the formula written in the course guideline. That formula is
  the long-run variance of ARCH(1). With BTC's typical `β ≈ 0.8–0.9`, it is much smaller than the
  GARCH(1,1) long-run variance.

Both options are evaluated at the estimated parameters. The choice used is recorded with the
fitted model, so the report can explain the difference.

**Why this priority**: the guideline's formula has to be available for grading. The default has
to be the statistically correct one. Both need tests so the difference is demonstrable.

**Independent Test**: fit the same series under each option. Check that the first in-sample
conditional variance equals the matching formula at the estimated parameters, and that the two
options produce different early variances.

**Acceptance Scenarios**:

1. **Given** the `unconditional` option, **When** the model is fitted, **Then** the conditional
   variance at the first training observation equals `ω̂ / (1 − α̂ − β̂)`, to within numerical
   precision.
2. **Given** the `guideline` option, **When** the model is fitted, **Then** the conditional
   variance at the first training observation equals `ω̂ / (1 − α̂)`, to within numerical
   precision.
3. **Given** an unrecognised option value in configuration, **When** the model is built, **Then**
   it is rejected with an error that lists the valid values.
4. **Given** no option in configuration, **When** the model is built, **Then** `unconditional` is
   used.

---

### User Story 4 - Multi-step forecasts for horizons 1, 5 and 10 (Priority: P2)

Strategies trade on T+5 and T+10 forecasts. The researcher builds the model with horizon 1, 5 or
10. For each test date, the forecast is made from the information available `h` rows earlier:
the forecast origin.

- For the log-return target, `y_pred` is the expected one-day return on that date, and `sigma`
  is the `h`-step-ahead forecast of that day's volatility.
- For the price target, `y_pred` and the interval come from the cumulative `h`-day return from
  the origin.

**Why this priority**: horizons 5 and 10 are needed by later strategy work. Horizon 1 alone
already satisfies the guideline, so this is ranked below the P1 stories.

**Independent Test**: for each horizon in {1, 5, 10}, run the conformance check, including the
perturbation leakage test. Check that, as the horizon grows, the variance forecast converges
toward the long-run variance.

**Acceptance Scenarios**:

1. **Given** horizon 5, **When** the model forecasts test row `i`, **Then** the forecast changes
   only if the training data or test rows at positions `≤ i − 5` change.
2. **Given** a stationary fitted model and horizon 10, **When** the variance forecast is made
   from a high-volatility origin, **Then** it lies between the one-step variance at that origin
   and the long-run variance.
3. **Given** horizon 10 and a price target, **When** forecasts are made, **Then** the interval
   width reflects the summed variance of the 10 daily returns. It is therefore wider than the
   horizon-1 interval from the same origin.

---

### User Story 5 - Run GARCH through walk-forward validation (Priority: P2)

The researcher passes the GARCH model to the existing walk-forward runner and to the comparison
alongside the naive baseline. They do this for BTC-USD and for at least one FX pair, and get
per-fold metrics without changing any validation code.

**Why this priority**: this shows the model plugs into feature 002 unchanged. It depends on the
P1 stories.

**Independent Test**: run walk-forward on a fixture series with the GARCH model for both targets.
Check that every fold produces finite forecasts and that the leakage check passes.

**Acceptance Scenarios**:

1. **Given** a fixture BTC series and the walk-forward settings from configuration, **When**
   GARCH is run through walk-forward, **Then** every fold refits a fresh model, and the
   out-of-sample metrics are reported for every fold.
2. **Given** a fixture FX series (weekday calendar), **When** the same run is made, **Then** it
   completes without any calendar-specific code in the model.

---

### Edge Cases

- **Too little training data.** The training window has fewer valid returns than the minimum set
  in configuration. Fitting is rejected with an error that states the number required and the
  number available.
- **Missing values.** The first log return of a series is always missing, and other rows may be
  missing too. Missing training returns are dropped before fitting. A missing return in the test
  window is not used to update volatility. The variance recursion steps forward using its
  expected value instead, so forecasts stay finite.
- **Near-integrated volatility.** Estimation is constrained to `α + β < 1`. When the data push
  persistence to the edge of that region (for example `α̂ + β̂ ≈ 0.999`), the fit still succeeds.
  The long-run variance stays defined, and the high persistence is visible in the fitted-state
  diagnostics.
- **Initial-variance formula numerically degenerate.** This is a safety net. Under the constraint,
  both formulas are defined, because `α < 1` and `α + β < 1`. At the edge of the region, however,
  the denominator can be so close to 0 that the result is non-finite or implausibly large. In that
  case the model falls back to the sample variance of the training returns and records that the
  fallback was used.
- **Optimizer does not converge.** Fitting raises a clear error naming the problem. It never
  returns silently wrong parameters. If the optimizer converges but reports a warning, the
  warning is recorded with the fitted model.
- **Constant or near-constant returns.** For example, a flat stretch in a fixture series, or a
  pegged FX rate. Fitting is rejected with a clear error instead of producing degenerate
  parameters.
- **Price target with a missing price at the forecast origin.** The last observed price at or
  before the origin is used. If no such price exists in training or in the visible test rows, the
  error names the date.
- **Predict before fit.** It raises the standard not-fitted error required by the contract.
- **Very small return magnitudes (FX).** Daily FX returns are around 0.5% in size. Estimation
  must stay numerically stable at that scale, and any internal rescaling must not change the
  units of the outputs.

## Requirements *(mandatory)*

### Functional Requirements

**Model and contract**

- **FR-001**: The system MUST provide a GARCH(1,1) forecaster that follows the unified forecaster
  contract. That means it subclasses the shared base, implements `fit` and `predict`, emits only
  the allowed output columns, carries the standard output tags, and passes the conformance check
  including the perturbation leakage test.
- **FR-002**: The model MUST use a constant mean `μ` and the GARCH(1,1) variance equation from
  the guideline. `μ`, `ω`, `α` and `β` MUST be estimated by maximum likelihood on the training
  window only, subject to `ω > 0`, `α ≥ 0`, `β ≥ 0` and the stationarity constraint
  `α + β < 1`.
- **FR-003**: The model MUST support both targets: `log_return` and `price`. In both cases it
  MUST be fitted on log returns of the training window.
- **FR-004**: The model MUST support any integer horizon `h ≥ 1`. Horizons 1, 5 and 10 MUST be
  covered by tests. The horizon MUST come from configuration by default, through the standard
  `from_config` path.

**Initial variance**

- **FR-005**: The initial variance convention MUST be set in the model's own configuration file.
  The values are `unconditional` (`ω / (1 − α − β)`, the default) and `guideline`
  (`ω / (1 − α)`). Any other value MUST be rejected with an error that lists the valid values.
- **FR-006**: The chosen convention MUST be evaluated at the estimated parameters, so the first
  in-sample conditional variance equals the selected formula. Each convention MUST have a test
  that checks this.
- **FR-007**: As a safety net, when the selected formula gives a non-finite or non-positive value,
  or its denominator falls below a small tolerance set in configuration, the model MUST fall back
  to the sample variance of the training returns and record that fallback. A test MUST cover the
  fallback.

**Forecast semantics**

- **FR-008**: For the forecast at test position `i`, the model MUST use only the training data
  and test rows at positions `≤ i − h`. Parameters MUST NOT be re-estimated inside `predict`. The
  variance recursion MUST be updated with the observed test returns up to the forecast origin, at
  the fixed parameters. The forecast is therefore conditioned on the latest information allowed,
  not only on the end of the training window.
- **FR-009**: For the `log_return` target:
  - `y_pred` MUST be the expected one-day return, `μ̂`;
  - `sigma` MUST be the square root of the `h`-step-ahead conditional variance forecast for that
    day;
  - `lower` and `upper` MUST be the central prediction-interval bounds at the configured level.
- **FR-010**: For the `price` target:
  - `y_pred` MUST equal `P_origin · exp(h · μ̂)`, the median of the forecast price distribution,
    with no variance correction. `P_origin` is the last observed price at the forecast origin;
  - `lower` and `upper` MUST equal `P_origin · exp(h · μ̂ ± z · s)`, where `s²` is the summed
    variance forecast of the `h` daily returns from the origin and `z` is the interval quantile;
  - `sigma` MUST be the standard deviation of the forecast price, in price units.
- **FR-011**: The prediction-interval level MUST be set in configuration, with a default of 95%.
  The innovation distribution MUST also be set in configuration. Normal is the default, and
  Student-t is offered as an option. Under Student-t, the degrees of freedom `ν` are estimated
  with the other parameters, subject to `ν > 2`, and the innovations are scaled to unit variance,
  so `sigma` keeps its meaning. The interval quantile MUST match the chosen distribution.
- **FR-012**: Forecast outputs MUST always be in the units of the target: raw log returns, or
  price in the series' currency. They MUST be in those units whatever internal scaling is used
  for numerical stability.
- **FR-013**: A missing return at or before the forecast origin in the test window MUST NOT
  produce a missing forecast. The variance recursion MUST step forward on its expected value
  instead.

**Diagnostics and configuration**

- **FR-014**: After fitting, the model MUST expose the following, without adding columns to the
  forecast output:
  - the estimated parameters (`μ̂`, `ω̂`, `α̂`, `β̂`, plus shape if Student-t);
  - the persistence `α̂ + β̂`;
  - the long-run variance when defined;
  - the initial-variance convention used;
  - whether a fallback was applied;
  - any optimizer warnings;
  - the in-sample conditional volatility series.
- **FR-015**: All hyperparameters MUST live in a dedicated configuration file for this model and
  never as literals in code. That covers the initial-variance convention, the distribution, the
  interval level and the minimum number of training observations. This feature MUST NOT edit any
  shared configuration file.
- **FR-016**: Fitting MUST be deterministic for identical data, configuration and seed.
- **FR-017**: Fitting MUST raise a clear error when there is too little data, when returns are
  constant, or when the optimizer fails. Each error message MUST name the cause.

**Integration and documentation**

- **FR-018**: The model MUST run unchanged through the existing walk-forward runner and the model
  comparison, for both targets and for every asset class (crypto, commodity futures, FX).
- **FR-019**: The model documentation MUST explain two things:
  - the difference between the two initial-variance conventions and why `unconditional` is the
    default;
  - why the price forecast is a drift line, with GARCH's value lying in `sigma` and the
    intervals.

**Tests**

- **FR-020**: Tests MUST run offline on synthetic or fixture data. They MUST include:
  - parameter recovery on a simulated GARCH(1,1);
  - both initial-variance conventions;
  - conformance and leakage for both targets and for horizons 1, 5 and 10;
  - interval coverage on simulated data;
  - both innovation distributions, including recovery of `ν` on a simulated Student-t
    GARCH(1,1) (within ±3 of a true `ν` of 6);
  - the edge cases listed above.

### Key Entities

- **GARCH forecaster**: a forecasting model configured by target, horizon, initial-variance
  convention, innovation distribution and interval level. Fitting it produces a fitted state.
- **Fitted state**: the estimated parameters, persistence, long-run variance (when defined), the
  convention used, the fallback flag, optimizer warnings, the in-sample conditional volatility,
  and the last training return and variance. The forecast recursion starts from that last return
  and variance.
- **Forecast table**: the standard contract output, indexed by test dates, with `y_pred`, `sigma`,
  `lower` and `upper`, and tagged with model, target and horizon.
- **GARCH configuration**: the model's own configuration file holding its hyperparameters.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On a simulated 2,500-observation GARCH(1,1) with known parameters, the estimates of
  `α` and `β` fall within ±0.05 of their true values, and the persistence `α + β` falls within
  ±0.03. This holds in at least 9 of 10 seeded simulations.
- **SC-002**: On simulated GARCH data, the empirical coverage of the 95% one-step interval is
  between 92% and 98% over at least 500 test rows of a fixed-seed simulation.
- **SC-003**: The model passes the unified-contract conformance check for every combination of
  target (2) and horizon (1, 5, 10): 6 of 6 combinations.
- **SC-004**: Under each initial-variance convention, the first in-sample conditional variance
  matches its formula at the estimated parameters to a relative error below 1e-6.
- **SC-005**: A walk-forward run on a fixture BTC series and a fixture FX series completes for
  both targets with no missing forecasts in any fold.
- **SC-006**: Fitting and forecasting about 2,000 daily observations takes under 5 seconds on a
  standard laptop, so the UI and walk-forward runs stay responsive.
- **SC-007**: The full offline test suite for this feature runs in under 60 seconds.

## Assumptions

- The mean model is a constant `μ`, as in the guideline. Richer mean models, such as AR terms or
  exogenous factors, are out of scope.
- The price forecast is the median of the log-normal forecast distribution: `P · exp(h · μ̂)`,
  without the variance correction. This keeps `y_pred` consistent with the centre of the
  interval. The interval bounds come from quantiles of the log-normal distribution, so they are
  not symmetric around `y_pred`.
- For `log_return`, `sigma` refers to the single-day return on the forecast date, not to the
  cumulative return over the horizon. For `price`, it refers to the price on that date, which
  depends on the cumulative return over the horizon.
- The default interval level is 95%. The default distribution is normal. The minimum number of
  training observations defaults to a value in the low hundreds, which is enough for stable
  estimation. The exact value is set in the plan and the configuration.
- Parameters are fixed between `fit` calls. Walk-forward refits a fresh model per fold, which
  gives periodic re-estimation without refitting inside `predict`.
- Building the model registry and wiring the model into the UI belong to feature 006. This
  feature adds only the model, its configuration file and its tests. The new estimation
  dependency is added to the requirements file, and merge conflicts there are resolved by hand.
- The input frames come from the feature-001 data layer, with `close` and `log_return` columns.
  The holdout lock is enforced upstream and is not re-implemented here.
