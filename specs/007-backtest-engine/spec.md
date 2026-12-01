# Feature Specification: Backtest Engine

**Feature Branch**: `007-backtest-engine`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: "007 backtest-engine: turn model forecasts into trading signals executed
at t+1, charge 0.1% per side, report gross and net performance, annualize from the asset class"

## Clarifications

### Session 2026-12-01

- Q: When a signal is decided after the close of day t, at which price is it filled? → A:
  Configurable. Default: close of day t+1 (strict; uses only the cleaned close series). Option: open
  of day t+1, reported with a labelled execution rule.
- Q: How do overlapping h-day forecasts (h = 5, 10) become positions? → A: h staggered sleeves, each
  holding 1/h of capital. Every day one sleeve is reset to the direction of that day's forecast and
  held for h days. The strategy position is the sum of the sleeves, so it can be fractional. For
  h = 1 this is the plain daily rule.
- Q: When a forecast is missing for a day, does its sleeve go flat or keep its previous position? →
  A: Go flat for that sleeve's *h* days by default; "hold" is available as a configuration option.
  Affected days are counted in the report.
- Q: Are strategy returns built from simple or log asset returns? → A: Simple. Daily return =
  position × the asset's simple return − cost; equity compounds multiplicatively.
- Q: In what unit is the dead band measured? → A: The implied log return for both targets (for a
  price forecast, log(predicted price / last known price)); one configured value, default 0.
- Q: Does the engine accept final-holdout evaluation results as well as walk-forward results? → A:
  Yes. Both are accepted; the report states which evaluation produced the forecasts.
- Q: How are annualized return, Sharpe and Calmar computed? → A: Geometric annualized return
  (final equity ^ (factor / days) − 1); Sharpe = mean daily excess return ÷ its standard deviation ×
  √factor; Calmar = annualized return ÷ |max drawdown|.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Backtest one model's out-of-sample forecasts (Priority: P1)

An analyst (the student, a grader, or a later feature such as the UI tab in 008 or the report in
009) has already produced out-of-sample forecasts for one asset with one model through walk-forward
validation. They hand those forecasts and the asset's price series to the backtest engine. The
engine turns each forecast into a trading position (long, short or flat), executes each position no
earlier than the bar after the forecast was made, charges transaction costs on every entry and exit,
and returns a day-by-day record of positions, trades, costs and returns plus a summary of gross and
net performance.

**Why this priority**: This is the whole point of the feature. Without it there is no way to tell
whether a forecast that scores well on error metrics would actually make money after costs.

**Independent Test**: Feed the engine a small synthetic price series and a hand-written set of
forecasts whose correct positions, trades, costs and returns can be worked out on paper. Compare the
engine's day-by-day record and summary with the hand calculation.

**Acceptance Scenarios**:

1. **Given** a forecast made with data up to day *t* that predicts a rise, **When** the backtest
   runs, **Then** the long position it implies is not held over any return earlier than the one the
   execution rule allows (no return on or before day *t* is ever credited to it).
2. **Given** a sequence of forecasts that flips the position from long to short, **When** the
   backtest runs, **Then** the flip is charged as two sides (exit plus entry), each at the configured
   cost rate on the traded notional, and the net return for that day is the gross return minus that
   cost.
3. **Given** a forecast series that keeps the same position for many days, **When** the backtest
   runs, **Then** no cost is charged on the days the position does not change.
4. **Given** any completed backtest, **When** the summary is read, **Then** it shows both gross and
   net figures for every performance measure, side by side.
5. **Given** a price-target model and a log-return-target model on the same asset and period,
   **When** each is backtested, **Then** both produce positions under the same rule: go long when
   the forecast implies a rise from the last price known at decision time, short when it implies a
   fall, flat otherwise.

---

### User Story 2 - Annualized, asset-aware performance summary (Priority: P1)

The analyst compares backtests across assets that trade on different calendars: Bitcoin trades every
day, FX trades on weekdays, futures follow exchange calendars. The summary annualizes return,
volatility and risk-adjusted return with a factor that comes from the asset's class and calendar in
the asset configuration, so a BTC Sharpe ratio and a EUR/USD Sharpe ratio mean the same thing.

**Why this priority**: Annualizing with the wrong factor silently inflates or deflates every
headline number. The constitution forbids hard-coding the factor.

**Independent Test**: Backtest the same synthetic daily return stream once labelled as BTC-USD and
once as EUR/USD. The annualized figures differ exactly by the ratio implied by the two configured
calendars, and changing the configured factor changes the result without any code change.

**Acceptance Scenarios**:

1. **Given** a backtest on BTC-USD, **When** the summary is produced, **Then** annualization uses
   the factor configured for a 7-day calendar.
2. **Given** a backtest on any FX pair or futures contract, **When** the summary is produced,
   **Then** annualization uses the factor configured for a weekday calendar.
3. **Given** an asset whose calendar has no configured annualization factor, **When** a backtest is
   requested, **Then** it fails with a clear error naming the asset and its calendar instead of
   falling back to a guess.

---

### User Story 3 - Benchmark and labelled run report (Priority: P2)

Alongside the strategy, the analyst sees a buy-and-hold benchmark over exactly the same dates, also
reported gross and net (one entry and one exit charged), and a report block that states everything
needed to reproduce and judge the result: asset, model, target, horizon, date range, validation
scheme, signal rule, execution rule and cost assumption. The full day-by-day record and the summary
can be exported.

**Why this priority**: A strategy return is meaningless without a benchmark, and the constitution
requires the run description. It builds on Stories 1 and 2 but is not needed to compute them.

**Independent Test**: Run a backtest and check that the benchmark covers the same first and last
day as the strategy, that its net figures include exactly two cost charges, and that every required
report field is present and non-empty.

**Acceptance Scenarios**:

1. **Given** a completed backtest, **When** the report is read, **Then** it names the asset, model,
   target, horizon, date range, validation scheme, signal rule, execution rule and cost rate.
2. **Given** a completed backtest, **When** it is exported, **Then** the day-by-day record and the
   summary are written in a tabular and a structured text format, and re-reading them reproduces the
   same numbers.
3. **Given** a cost-free comparison run is requested, **When** it is reported, **Then** it is
   clearly labelled as zero-cost and appears only next to the net-of-cost result, never on its own.

---

### User Story 4 - Compare several models on one backtest footing (Priority: P3)

The analyst has run several models (and the naive baseline) through the shared walk-forward folds
for one asset. They backtest all of them in one call and get a single table with one row per model
(plus buy-and-hold), so the models can be ranked by net performance. This table is what feature 008
will display as its leaderboard.

**Why this priority**: Useful and cheap once Stories 1–3 exist, but a single-model backtest already
delivers the core value.

**Independent Test**: Backtest two synthetic forecast sets on the same series and check that the
comparison table contains exactly one row per model plus the benchmark, that all rows cover the same
dates, and that each row equals the single-model backtest of the same input.

**Acceptance Scenarios**:

1. **Given** the result of a multi-model comparison for one asset, **When** it is backtested,
   **Then** every model, the naive baseline and buy-and-hold appear as rows with gross and net
   columns, over identical dates.

---

### Edge Cases

- **Gaps between test windows.** If the walk-forward plan leaves days between consecutive test
  windows (step larger than the test size), those days have no forecast and follow the
  missing-forecast policy: flat by default (closing and reopening across the gap is charged), or
  carried over under "hold".
- **First and last day.** The first position entry is charged; a position still open on the last
  day is closed and charged on that day, so net results never omit an exit.
- **Forecast exactly equal to the reference price (or a zero return forecast).** The implied move is
  0, so the position is flat for any dead band, including the default 0.
- **Missing forecasts.** A day with no forecast is never traded on: the sleeve that would be reset
  that day goes flat for its *h* days (default) or, if configured to "hold", keeps its previous
  direction for another *h* days. The report counts the affected days. A forecast is never filled
  from a later day.
- **Undefined returns.** A day whose simple return is undefined because the previous close is not
  positive (as on CL=F in April 2020) is forced flat for the strategy: the position is closed at that
  non-positive close, the moment it is observed (so no later data is used), no P&L is booked for the
  day, and the position is re-entered at the next fill point. Both trades are charged as ordinary
  trades (costs are a fraction of equity, so no price is needed). A missing close inside the backtest
  span is refused with a clear error.
  The buy-and-hold benchmark is exempt: it keeps its position, books a zero return for that day, and
  pays no extra cost. Affected days are flagged and counted in the report.
- **Too few days.** If fewer usable days remain than a configured minimum, the engine refuses with a
  clear message rather than reporting an annualized figure from a handful of returns.
- **Zero volatility or no trades.** Risk-adjusted measures that would divide by zero are reported as
  undefined, not as zero or infinity.
- **Horizon greater than one.** Forecasts for 5 or 10 days ahead overlap; they map to staggered
  sleeves (FR-006), so exposure ramps up over the first *h* days and positions can be fractional.
- **Open fill with a missing or suspicious open.** If the open price for a fill day is missing, the
  engine falls back to that day's close for the fill and counts the affected days in the report.
- **Holdout.** The engine reads only the forecasts and prices it is given. It never loads data on its
  own and so cannot reach the locked holdout; holdout forecasts arrive only through a final-holdout
  evaluation result, which the validation layer already gates and logs.

## Requirements *(mandatory)*

### Functional Requirements

**Signals and execution**

- **FR-001**: The engine MUST accept the out-of-sample forecasts produced by the existing validation
  layer, from either a walk-forward run or the one-time final-holdout evaluation, for any model that
  follows the shared model interface, plus the asset's price series. It MUST NOT depend on which
  model produced the forecasts, and it MUST NOT itself load data or switch the holdout mode.
- **FR-002**: The engine MUST turn each forecast into a target position of long (+1), short (−1) or
  flat (0) from its **implied move**: the predicted log return for log-return models, or
  log(predicted price / last close known at decision time) for price models. A positive implied move
  is a rise, a negative one a fall.
- **FR-003**: The signal rule MUST support a long-short mode and a long-only mode (short signals
  become flat), and an optional dead band: a forecast whose absolute implied move is not greater than
  the band gives flat. The band is a single non-negative value in log-return units, shared by both
  targets. The mode and band MUST come from configuration; the default is long-short with band 0.
- **FR-004**: A position decided from data up to day *t* MUST NOT earn any return on or before day
  *t*. The fill price MUST be configurable:
  - **close of t+1** (default): the new position earns returns from the close of day *t+1* onward;
  - **open of t+1**: the new position earns the return from the open to the close of day *t+1*, then
    close-to-close returns after that.
  The chosen rule MUST appear in the report. When the open rule is used, the report MUST note that
  open prices are not spike-corrected by the data layer, and the buy-and-hold benchmark MUST use the
  same fill rule.
- **FR-005**: The decision day of a forecast MUST be derived from the forecast's target date and the
  model horizon *h* (a forecast for day *d* made *h* days ahead was decided on day *d − h*), using the
  asset's own trading calendar.
- **FR-006**: Positions MUST be built from *h* staggered sleeves, each holding 1/*h* of capital.
  Every day, the sleeve whose previous holding period has ended is set to the direction (+1, −1 or 0)
  of the forecast decided that day and held for *h* days. The strategy position on any day is the sum
  of the sleeves and lies between −1 and +1. For *h* = 1 there is one sleeve, re-set daily. Until all
  *h* sleeves have received a forecast, the sleeves without one are flat.
- **FR-007**: The engine MUST have a dedicated leakage test proving that changing any price after
  day *t*, or any forecast decided on or after day *t* (target date on or after *t + h*), does not
  change any position, trade, return or equity value on or before day *t*.

**Costs**

- **FR-008**: Every backtest MUST charge transaction costs at a rate per side read from
  configuration, defaulting to 0.1% (10 bps) of the traded notional on every entry and every exit.
  Cost is charged on the absolute change in the total strategy position (sleeves netted against each
  other), so a full long-to-short flip costs 2 × the rate, and a change from +0.4 to +0.6 costs
  0.2 × the rate.
- **FR-009**: Each day's gross return MUST equal the position held over that day times the asset's
  simple return for that day (open-to-close for a fraction newly filled at the open), and its net
  return MUST equal the gross return minus that day's cost charge. Gross and net equity MUST compound
  multiplicatively from 1. The record MUST show gross return, cost and net return separately.
- **FR-010**: A zero-cost run MAY be produced only as a labelled comparison shown next to the net
  result.

**Performance and annualization**

- **FR-011**: The summary MUST report, each both gross and net: total return, annualized return,
  annualized volatility, Sharpe ratio (risk-free rate from configuration, default zero), maximum
  drawdown, and Calmar ratio, defined as follows, with *N* the annualization factor and *n* the
  number of backtest days:
  - annualized return = final equity^(N / n) − 1 (geometric);
  - annualized volatility = standard deviation of daily returns × √N;
  - Sharpe = mean daily excess return ÷ standard deviation of daily returns × √N, where the daily
    risk-free rate is the configured annual rate ÷ N;
  - maximum drawdown = largest peak-to-trough fall of equity, as a fraction of the peak;
  - Calmar = annualized return ÷ |maximum drawdown|. It MUST also report turnover (sum of absolute position changes),
  number of days with a position change, share of days with non-zero exposure, average absolute
  exposure, hit rate (share of non-zero-exposure days with a positive gross return), and total cost
  paid.
- **FR-012**: The annualization factor MUST come from the asset's class and calendar in the asset
  configuration, via a configured mapping (for example 7-day calendar and weekday calendar). No
  factor may appear as a literal in code. An asset with no mapping MUST raise a clear error.
- **FR-013**: Every backtest MUST include a buy-and-hold benchmark over exactly the same days,
  reported gross and net, with exactly one entry and one exit charged. It is never forced flat; on an
  undefined-return day it books a zero return (see Edge Cases).
- **FR-014**: A backtest with fewer days than the configured minimum MUST be refused with a clear
  error. Above that minimum, measures that are undefined (division by zero, no exposure days,
  non-positive final equity) MUST be reported as undefined, never as zero or infinity.

**Reporting and comparison**

- **FR-015**: Each result MUST carry a description stating asset, model, target, horizon, date
  range, validation scheme, evaluation (walk-forward or final holdout, taken from the input), signal mode and dead band, execution rule, cost rate and annualization
  factor.
- **FR-016**: The engine MUST return a day-by-day record with at least: price, forecast, target
  position, executed position, trade size, gross return, cost, net return, gross equity and net
  equity.
- **FR-017**: The day-by-day record and the summary MUST be exportable as a table file and a
  structured text file respectively.
- **FR-018**: The engine MUST backtest every model in a multi-model comparison result in one call and
  return one table with a row per model, the naive baseline and buy-and-hold, all over identical
  dates.
- **FR-019**: Results MUST be deterministic: the same forecasts, prices and configuration always
  give identical numbers.
- **FR-020**: All backtest settings (cost rate, signal mode, dead band, risk-free rate, minimum days,
  annualization mapping, missing-forecast policy) MUST live in a backtest configuration file. The
  missing-forecast policy MUST support "flat" (default) and "hold" (see Edge Cases).

### Key Entities

- **Forecast record**: per test day, the target date, the forecast value, optional uncertainty, the
  realized value and whether it was scored; produced by the validation layer, tagged with model,
  target and horizon.
- **Signal rule**: how forecasts become target positions (mode, dead band).
- **Sleeve**: a 1/*h* share of capital set from one day's forecast and held for *h* days; the
  strategy position is the sum of the sleeves.
- **Execution rule**: the fill price for a decided position (close of t+1 by default, or open of t+1).
- **Cost model**: rate per side applied to traded notional.
- **Backtest record**: the day-by-day ledger of positions, trades, gross and net returns and equity.
- **Performance summary**: gross and net measures for the strategy and the buy-and-hold benchmark,
  annualized with the asset's factor.
- **Backtest description**: every field needed to reproduce and judge the run.
- **Backtest comparison**: one summary row per model plus the benchmark, over shared dates.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On a hand-worked synthetic case of at least 20 days covering entries, exits, flips,
  holds and a gap, every day's position, cost and net return matches the hand calculation to within
  1e-12, for both fill rules and for h = 1 and h = 5.
- **SC-002**: Perturbing every price and forecast after any day *t* (open prices included) changes 0 positions, trades or
  returns at or before day *t*'s execution point, across all supported horizons (1, 5, 10).
- **SC-003**: With costs at zero, gross and net figures are identical; with the default cost, net
  total return is lower than gross by exactly the compounded cost charges for every test case.
- **SC-004**: The same daily return stream annualized as BTC-USD versus EUR/USD differs exactly by
  the ratio of the two configured factors; changing the configured factor changes results with no
  code change.
- **SC-005**: 100% of backtest reports contain every field listed in FR-015, and every performance
  measure appears in both gross and net form.
- **SC-006**: A backtest of five years of daily forecasts for one model completes in under 1 second,
  and a comparison of five models in under 5 seconds, on a typical laptop.
- **SC-007**: For every one of the 11 guideline assets, a backtest runs end to end on fixture data
  without error and uses that asset's configured annualization factor.

## Assumptions

- The engine consumes forecasts already produced by the validation layer (feature 002) and the price
  series from the data layer (feature 001). It does not fit models or download data itself.
- The strategy trades one asset at a time with exposure between fully short and fully long, set by
  the sleeves; there is no leverage. Position sizing by forecast confidence or volatility (using `sigma`) is out of scope and
  may be added later.
- Prices are the cleaned close series by default; costs are proportional only (no spread model,
  slippage beyond the cost rate, borrowing cost, funding rate or minimum ticket size).
- Short positions are allowed for every asset in long-short mode; FX "short" means short the base
  currency versus the quote currency as quoted.
- Default annualization: 365 periods per year for the 7-day calendar and 252 for the weekday
  calendar, set in configuration, not code.
- With the open-of-t+1 rule, the newly entered fraction earns open-to-close on the fill day while the
  unchanged fraction keeps earning close-to-close; costs are charged at the fill price.
- Default risk-free rate is zero, so Sharpe is computed on raw strategy returns.
- The UI backtest tab and leaderboard are feature 008; the BTC report is feature 009. This feature
  delivers the engine, its configuration, exports and tests only.
- Strategies built on other model outputs (Kalman innovations, direction classifier, volatility
  targeting) are out of scope.
