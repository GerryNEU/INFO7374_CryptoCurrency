# Feature Specification: Are the forecast gains real? Significance, interval calibration, cost sensitivity

**Feature Branch**: `015-forecast-significance` (stacked on `014-ui-models-findings`)

**Created**: 2026-12-04

**Status**: Draft

**Input**: User request (2026-12-04): strengthen the report's conclusions with (1) significance tests
of the forecast gains, (2) prediction-interval coverage, (3) transaction-cost sensitivity.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Is a lower RMSE more than luck? (Priority: P1)

The grader reads, for every model, target and horizon, a Diebold–Mariano test against the naive
baseline and, for log returns, against a zero-return (random-walk) forecast, on walk-forward data and
on the saved holdout forecasts.

**Independent Test**: `python -m src.analysis.significance` writes `dev_dm` and `holdout_dm`; the
report and the Findings page show them; the statistic matches a hand computation in tests.

### User Story 2 - Are the 95% intervals calibrated? (Priority: P1)

For every model with prediction intervals: share of realised values inside, misses below and above,
mean width, Kupiec's proportion-of-failures test, walk-forward and holdout.

### User Story 3 - How much cost can the strategies bear? (Priority: P1)

Every walk-forward strategy re-traded on its saved forecasts at costs from 0% to 1% per side: net
Sharpe at each cost, the break-even cost, and whether it beats buy-and-hold at the default cost.
Development data only.

### Edge Cases

- A model without intervals (naive) gets no coverage row.
- Too few rows for a DM test give NaN, not an error.
- Missing spec-015 tables do not count as missing Findings tables.

## Requirements *(mandatory)*

- **FR-001**: Methods live in `src/validation/significance.py` (pure functions, tested on known processes).
- **FR-002**: `src/analysis/significance.py` applies them to saved forecasts only; no model is refitted.
  DM and coverage read no market data; cost sensitivity reloads development prices through the
  normal loader and refuses outside development mode.
- **FR-003**: Settings in `configs/significance.yaml` (alpha, DM loss and alternative, cost grid).
- **FR-004**: Holdout statistics are labelled as computed after the holdout was read and inform no choice.
- **FR-005**: The report gains three subsections in section 5 and one in section 6; Findings gains two
  verdicts (beat the random walk? GARCH intervals calibrated?) and five tables.

## Success Criteria *(mandatory)*

- **SC-001**: DM size close to nominal under equal accuracy (simulation test) and power against a
  clearly better forecast.
- **SC-002**: Coverage of correct intervals ≈ nominal; too-narrow intervals rejected.
- **SC-003**: Every statement added to the report is checkable against the embedded tables.
