# Feature Specification: UI Backtest Tab and Model Leaderboard

**Feature Branch**: `008-ui-backtest-comparison`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: (empty; taken from roadmap row 008 in `CLAUDE.md`) "Adds a backtest tab
(equity curve, gross vs net) and a multi-model leaderboard to the UI."

## Clarifications

### Session 2026-12-01

- Q: Which backtest settings can the user change in the UI? → A: Signal mode, dead band, fill rule
  and cost per side (strictly above zero); defaults from configuration.
- Q: How does the user start a model comparison, and does it need a prior single-model run? → A: A
  separate "Compare models" control in its own section; it works without a prior Run and reuses an
  identical finished single-model run when one exists.
- Q: How should the naive baseline appear as a trading row on the leaderboard? → A: As a full
  backtest row, with a note per target: it never trades for the price target and is momentum on the
  last return for the log-return target.
- Q: Do the single-model backtest and the leaderboard share one set of trading-rule settings? → A:
  Yes, one shared settings panel; a change recomputes both from the stored forecasts.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - See how the selected model's forecasts would have traded (Priority: P1)

A student, grader or analyst has run a forecast in the app (feature 006): an asset, dates, a model,
a target, a horizon and an evaluation scheme. Next to the existing forecast results they open a
**Backtest** view. It turns the same out-of-sample forecasts into trading positions with the
project's backtest engine (feature 007) and shows:

- an equity curve for the strategy **net of costs**, the strategy **before costs**, and
  **buy-and-hold** on the same days;
- a drawdown chart;
- a summary table of performance measures (total and annual return, annual volatility, Sharpe,
  maximum drawdown, Calmar, turnover, time in the market, hit rate, total cost), with gross and net
  side by side;
- the backtest settings used (signal mode, dead band, fill rule, cost per side, annualization factor
  and the calendar it comes from) and the number of days that were flat because a forecast was
  missing or a return was undefined.

No model is refit for this: the backtest uses the forecasts the run already produced.

**Why this priority**: It is the first place a user can see whether a forecast is worth anything as
a trading signal, and it reuses work already done, so it delivers value with no extra model fitting.

**Independent Test**: Run any model on BTC-USD with walk-forward, open the Backtest view, and check
that the three equity curves start at the same value on the same day, that net equity is never
above gross equity, and that the summary table matches what the backtest engine returns for the
same forecasts and prices.

**Acceptance Scenarios**:

1. **Given** a finished forecast run, **When** the user opens the Backtest view, **Then** the
   equity curves (net, gross, buy-and-hold), the drawdown chart and the gross/net summary table are
   shown without refitting any model.
2. **Given** a run with costs of 0.1% per side, **When** the backtest is shown, **Then** the net
   curve lies on or below the gross curve on every day, and the summary reports the total cost paid.
3. **Given** a forecast run on an FX pair, **When** the backtest is shown, **Then** the annualization
   factor shown is the one for the weekday calendar; for BTC-USD it is the one for the 7-day
   calendar.
4. **Given** a run whose scored period is shorter than the backtest's minimum length, **When** the
   user opens the Backtest view, **Then** a plain message explains that the period is too short and
   suggests a longer date range or the walk-forward scheme; the forecast results stay visible.
5. **Given** a backtest result, **When** the user downloads it, **Then** they get the daily ledger
   as CSV and the summary with its settings as JSON.

---

### User Story 2 - Compare all models on one leaderboard (Priority: P2)

The user wants to know which model trades best for the chosen asset, period, target and horizon.
From the same inputs they start a **model comparison**. The app forecasts every selected model on
the same folds, adds the naive baseline, backtests each one on the same days, and shows a
leaderboard with one row per model plus naive and buy-and-hold. The user can sort it by any measure
and switch between net and gross figures (net is the default). Next to it, an overlay chart shows
every model's net equity curve and buy-and-hold.

The forecast error metrics (RMSE, MAE, MAPE, directional accuracy) of each model appear in the same
leaderboard, so a user can see whether lower forecast error goes with better trading.

**Why this priority**: The comparison is the main analysis output for the report, but it costs one
fit per model per fold (RNN and LSTM are slow), so it builds on US1 rather than replacing it.

**Independent Test**: Start a comparison of GARCH and Kalman on BTC-USD; check that the leaderboard
has rows for both models, the naive baseline and buy-and-hold, that every row covers the same
backtest days, and that sorting by net Sharpe orders the rows by that column.

**Acceptance Scenarios**:

1. **Given** chosen inputs, **When** the user starts a comparison of the four models, **Then** the
   leaderboard shows one row each for GARCH, Kalman Filter, RNN, LSTM, the naive baseline and
   buy-and-hold, all over the same days.
2. **Given** a leaderboard, **When** the user switches from net to gross, **Then** the performance
   columns change to before-cost figures and the view says which one is shown.
3. **Given** a comparison that includes RNN or LSTM with walk-forward, **When** the user starts it,
   **Then** the app first shows the estimated number of fits and a duration warning, shows progress
   per model and fold while it runs, and lets the user stop it; a stopped comparison shows no
   partial leaderboard.
4. **Given** one model fails during a comparison, **When** the comparison ends, **Then** the
   leaderboard still shows the other models and a message names the model that failed and why.
5. **Given** a finished comparison, **When** the user downloads it, **Then** they get the
   leaderboard as CSV and the settings plus every row as JSON.

---

### User Story 3 - Try different trading rules on the same forecasts (Priority: P3)

The user wants to see how much the result depends on the trading rule. In the Backtest view they
change the signal mode (long/short or long only), the dead band, the fill rule (next close or next
open) and the cost per side, which must stay above zero. The backtest and the leaderboard update
from the forecasts already computed, with no model refit, and the settings used are shown with
every result and included in every download.

**Why this priority**: It makes the analysis richer but is not needed to see a backtest or compare
models.

**Independent Test**: Change the signal mode from long/short to long only on a finished run and
check that the backtest updates within a few seconds, that no model refits, and that no day has a
short position.

**Acceptance Scenarios**:

1. **Given** a finished run, **When** the user switches to long only, **Then** the positions are
   never negative and the summary is recomputed without refitting.
2. **Given** a finished run, **When** the user changes the fill from next close to next open,
   **Then** the backtest is recomputed and the settings line names the new fill rule.
3. **Given** changed settings, **When** the user resets them, **Then** the values from the project
   configuration are restored.
4. **Given** a finished run, **When** the user raises the cost per side from 0.1% to 0.5%, **Then**
   gross figures are unchanged, net figures fall, and the settings line shows 0.5%; **When** the
   user enters a cost of zero or below, **Then** the input is rejected with a message and the last
   valid result stays shown.

---

### Edge Cases

- **Too few backtest days**: a quick-split run or a short date range can leave fewer days than the
  backtest minimum. The Backtest view and the leaderboard say so plainly instead of showing empty
  charts.
- **Non-positive prices** (CL=F in April 2020): the strategy is flat on those days as the engine
  defines; the view shows the count of such days and buy-and-hold keeps its position.
- **Missing open prices** for the open fill: the engine falls back as it defines; the view shows
  the number of fallback days.
- **Horizon 5 or 10**: exposure is fractional between −1 and 1 (staggered sleeves); the position
  chart and the time-in-market measure show this rather than only −1/0/+1.
- **Inputs changed after a run**: as in feature 006, results show a note that they belong to the
  previous selections until the user runs again. A stored comparison is reused for identical inputs
  and settings.
- **Holdout unlocked**: when the holdout mode is not development, the backtest and comparison are
  disabled, like the forecast run.
- **A model produces no forecasts for some folds**: missing-forecast days follow the configured
  policy (flat or hold) and are counted in the view.
- **Naive baseline with the price target** never trades, so its returns are all zero and its
  Sharpe is "n/a"; the row stays and its note explains why.
- **Undefined measures** (for example Sharpe with zero volatility for an always-flat strategy) are
  shown as "n/a", not as zero or an error.

## Requirements *(mandatory)*

### Functional Requirements

**Backtest view (US1)**

- **FR-001**: After a successful forecast run, the app MUST offer a Backtest view for that run
  alongside the existing forecast results, without changing what feature 006 already shows.
- **FR-002**: The backtest MUST use the run's own out-of-sample forecasts and the prices of the
  same data the run used; it MUST NOT refit any model or load other data.
- **FR-003**: The Backtest view MUST show net equity, gross equity and buy-and-hold equity on one
  chart, all starting at 1.0 on the same date (the day before the first backtest day).
- **FR-004**: The Backtest view MUST show a drawdown chart for the net strategy and buy-and-hold, and
  the daily position (exposure) of the strategy.
- **FR-005**: The Backtest view MUST show the summary measures produced by the backtest engine with
  gross and net values side by side; undefined values MUST be shown as "n/a".
- **FR-006**: Every backtest result MUST show the settings it used: asset, model, target, horizon,
  evaluation scheme, backtest period and day count, signal mode, dead band, fill rule, missing-
  forecast policy, cost per side, risk-free rate, annualization factor and its calendar, and the
  counts of missing-forecast, undefined-return and open-fallback days.
- **FR-007**: Every backtest MUST charge transaction costs and report both gross and net results; a
  backtest with zero cost MUST NOT be possible from the UI.
- **FR-008**: When the backtest engine refuses a run (for example too few days), the app MUST show
  a plain-language message naming the cause and a way to fix it, and MUST keep the forecast results
  visible.
- **FR-009**: The user MUST be able to download the daily ledger as CSV and the backtest summary
  with its settings as JSON.

**Model leaderboard (US2)**

- **FR-010**: The user MUST be able to start a model comparison for the current asset, dates,
  target, horizon and evaluation scheme, choosing which of the four models to include (all four by
  default, at least one required). The comparison MUST have its own control, separate from the
  single-model Run, and MUST NOT require a prior Run.
- **FR-010a**: When a finished single-model run with identical asset, dates, model, target, horizon
  and scheme exists in the session, the comparison MUST reuse its forecasts for that model instead of
  refitting it; reuse is allowed only when that run's folds are exactly the comparison's shared
  folds.
- **FR-011**: A comparison MUST forecast all chosen models and the naive baseline on one shared set
  of folds and backtest them over the same days; the leaderboard MUST state the common period.
- **FR-012**: The leaderboard MUST have one row per chosen model plus the naive baseline and
  buy-and-hold, with the backtest measures and, for forecasting rows, the forecast error metrics.
- **FR-012a**: The naive baseline row MUST be a full backtest row and MUST carry a note naming what
  it trades for the current target: "never trades" for the price target (its implied move is zero),
  "momentum on the last return" for the log-return target.
- **FR-013**: The leaderboard MUST show net figures by default, let the user switch to gross, and
  label which one is shown.
- **FR-014**: The user MUST be able to sort the leaderboard by any column; the default order is by
  net Sharpe ratio, best first, with buy-and-hold always shown.
- **FR-015**: The comparison MUST show an overlay chart of every row's net equity curve and
  buy-and-hold.
- **FR-016**: Before a comparison starts, the app MUST show the estimated number of model fits and,
  when a slow model is included with walk-forward, a duration warning.
- **FR-017**: While a comparison runs, the app MUST show progress by model and fold and MUST let the
  user stop it; a stopped comparison, or one where the data fail to load or every chosen model
  fails, MUST leave no partial leaderboard stored.
- **FR-018**: When a single model fails, the comparison MUST still complete for the others and MUST
  name the failed model and the reason.
- **FR-019**: The user MUST be able to download the leaderboard as CSV and the comparison settings
  with every row as JSON.

**Trading rule changes (US3)**

- **FR-020**: The user MUST be able to change the signal mode, dead band, fill rule and cost per
  side; the cost MUST be strictly above zero and the dead band at least zero, invalid values MUST be
  rejected with a message before any recomputation, defaults MUST come from the project's backtest
  configuration, and a reset MUST restore them. Every result and download MUST record the values
  used.
- **FR-021**: The single-model backtest and the leaderboard MUST share one set of backtest settings.
  Changing it MUST recompute both from the stored forecasts without refitting any model, so a
  model's leaderboard row always equals its single-model backtest for the same inputs.

**Shared rules**

- **FR-022**: Finished backtests and comparisons MUST be kept for the current session and reused for
  identical inputs and settings, like feature 006 runs; a restart recomputes them.
- **FR-023**: The backtest and comparison MUST be unavailable while the final holdout is unlocked,
  and MUST never use data on or after the holdout cutoff.
- **FR-024**: All logic that computes backtests, comparisons and downloads MUST be testable without
  the page itself, so it can be checked offline with synthetic data.
- **FR-025**: The annualization factor MUST come from the asset's calendar as configured, never from
  a fixed number in the UI.

### Key Entities

- **Backtest view result**: the backtest of one forecast run under one set of backtest settings —
  its daily ledger (positions, gross and net returns, costs, equity), the gross/net summary and the
  description of settings and counts. Keyed by the run's inputs plus the backtest settings.
- **Backtest settings**: signal mode, dead band, fill rule, missing-forecast policy, cost per side,
  risk-free rate. Defaults come from configuration; signal mode, dead band, fill rule and cost per
  side may be changed for the session (US3). One set is shared by the backtest view and the
  leaderboard.
- **Comparison request**: asset, dates, target, horizon, evaluation scheme and the chosen models.
- **Leaderboard**: one row per chosen model, the naive baseline and buy-and-hold; net and gross
  backtest measures, forecast error metrics, the common backtest period and the settings used.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: After a forecast run, a user can see its backtest (equity curves, drawdown, summary)
  in at most two interactions and within 5 seconds, with no model refit.
- **SC-002**: For every backtest shown, net equity is at or below gross equity on 100% of days, and
  on every day the net return equals the gross return minus that day's cost. Totals compound, so
  total gross minus total net is not the total cost.
- **SC-003**: The summary measures shown in the app match the backtest engine's results for the same
  forecasts, prices and settings in 100% of tested cases.
- **SC-004**: A comparison of GARCH and Kalman Filter on 5 years of BTC-USD with walk-forward
  finishes within 2 minutes on a typical laptop and shows all four expected rows.
- **SC-005**: Every leaderboard row covers exactly the same backtest days in 100% of comparisons.
- **SC-006**: Every result and download states the settings used, so a reader can reproduce it from
  the download alone.
- **SC-007**: No backtest or comparison in the app can read data on or after the holdout cutoff, as
  shown by an automated check.

## Assumptions

- Features 006 (forecast UI) and 007 (backtest engine) are merged; this feature only adds views and
  orchestration on top of them and does not change how forecasts or backtests are computed.
- The comparison uses the same target, horizon and evaluation scheme as the sidebar; comparing
  across horizons is out of scope (the engine requires one shared horizon).
- The naive baseline is shown as a leaderboard row because it is always part of a comparison; it
  stays non-selectable as a model in the sidebar.
- Backtest prices come from the same cleaned series the run used, with the provider open passed
  through for the open fill, as feature 007 defines.
- Charts use the same charting approach as feature 006; the exact layout (tabs or sections) is a
  design decision for the plan.
- The final holdout evaluation stays outside the app, as in feature 006.
- Comparison results are kept per session only, like forecast runs.
