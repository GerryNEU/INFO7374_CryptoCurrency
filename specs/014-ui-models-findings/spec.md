# Feature Specification: Models and Findings pages, real-data screenshots, report and README

**Feature Branch**: `014-ui-models-findings`

**Created**: 2026-12-04

**Status**: Draft

**Input**: User request (2026-12-04): improve the grade by (1) updating the report and README for the
new web UI, (2) real-data screenshots, (3) a Models page with the guideline equations and our
implementation choices, (4) a Findings page with the frozen holdout conclusions.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Read how each model is specified and implemented (Priority: P1)

The professor opens **Models** and sees, for GARCH, Kalman filter, RNN, LSTM and the direction
classifiers, the guideline's equations rendered as mathematics, what this project implements and
why (e.g. GARCH's initial variance ω/(1−α−β) by default with the guideline's ω/(1−α) as an option;
filtered-only Kalman states; linear output for regression and softmax only in the classifiers), and
the live settings each model runs with, read from `configs/models/*.yaml`.

**Independent Test**: open Models; every guideline equation renders; each model's settings table
equals `registry.model_config(key)`.

**Acceptance Scenarios**:

1. **Given** the app, **When** the user opens Models, **Then** each of the six selectable models has
   a section with its equations, implementation notes and its current settings.
2. **Given** `configs/models/garch.yaml → init_variance` is changed, **When** the page is reloaded,
   **Then** the GARCH settings table shows the new value.

### User Story 2 - See the final conclusions (Priority: P1)

The professor opens **Findings** and sees what the frozen holdout showed: verdict cards (does any
model beat the naive baseline on price error, on log-return error, on direction; does any strategy
beat buy-and-hold after costs), the holdout equity curves of each model against buy-and-hold, the
holdout tables (accuracy, backtest, holdout next to walk-forward) and the walk-forward development
leaderboard, with the frozen manifest, its date and the holdout period stated.

**Independent Test**: open Findings; every verdict follows from the saved tables; every table cell
equals the saved CSV value formatted by the shared formatters.

**Acceptance Scenarios**:

1. **Given** a completed holdout run, **When** the user opens Findings, **Then** the verdicts, the
   equity chart, the four tables and the provenance (manifest, run, holdout period) are shown.
2. **Given** no completed holdout run, **When** the user opens Findings, **Then** an empty state
   explains how a holdout run is produced; development results are still shown.

### User Story 3 - Report, README and screenshots describe the real product (Priority: P1)

The report and the README present the web UI (architecture, pages, guarantees, how to run) with
screenshots taken on real Yahoo Finance data.

**Independent Test**: `python -m src.analysis.report` renders a report with a User interface
section and the screenshots; README run instructions start the web UI.

### Edge Cases

- A saved table is missing or has an unexpected column: Findings shows the other parts and names
  the missing table; nothing crashes.
- Findings never loads market data and never calls the data loader: it only reads files that the
  holdout run already wrote under `reports/`.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The app MUST offer a Models page with the guideline equations for GARCH, Kalman filter,
  RNN and LSTM rendered as mathematics, implementation notes per model, and each selectable model's
  settings as read from its configuration file through the model registry.
- **FR-002**: The app MUST offer a Findings page built only from the saved analysis outputs under
  `reports/` (frozen manifest, holdout runs log, holdout and development tables, holdout backtest
  ledgers). It MUST NOT read `data/` or call the data loader.
- **FR-003**: Findings verdicts MUST be computed on the server from the saved tables (no hand-typed
  figure), and every displayed number MUST be server text from the shared formatters.
- **FR-004**: Findings MUST state its provenance: manifest fingerprint and creation date, the run
  used, the holdout period, whether the run was forced and how many holdout runs exist.
- **FR-005**: The report template MUST gain a User interface section with real-data screenshots; the
  rendered `docs/final_report.md` and `README.md` MUST describe the web UI as the primary UI and
  Streamlit as the fallback.

## Success Criteria *(mandatory)*

- **SC-001**: Every Findings table cell equals the saved CSV value formatted with the shared
  formatters (tested).
- **SC-002**: Models and Findings pass the same accessibility checks as the other pages in both
  editions.
- **SC-003**: The report renders without missing tables or figures.

## Assumptions

- The holdout was run once (manifest `6474db8fa7f7`, run-001); showing its saved results is
  reporting, not a new holdout access, so it is allowed in development mode.
- `src/app` may import the side-effect-free `src.analysis.settings` loader to find the output paths;
  it does not import any other `src.analysis` module.
