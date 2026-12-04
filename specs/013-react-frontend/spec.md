# Feature Specification: Trading-Terminal Web Front End

**Feature Branch**: `013-react-frontend`

**Created**: 2026-12-03

**Status**: Draft

**Input**: User description: "Feature 013 react-frontend. Replace the Streamlit UI as the primary
front end with a polished single-page web app backed by an HTTP API, under constitution v2.2.0.
The professor weighs front-end quality heavily; the new UI must look and feel like a professional
trading terminal, clearly more polished than Streamlit, while keeping full feature parity with the
current Streamlit app, which stays as a working fallback." (Full description: the
`/speckit-specify` invocation of 2026-12-03.)

## Clarifications

### Session 2026-12-03

- Q: Besides matching every Streamlit feature, should the new app add showcase views Streamlit does
  not have? → A: Parity plus a landing overview: cards for the five coins (latest close, change
  over the period, sparkline) and quick-start buttons.
- Q: If the browser tab is closed or reloaded during a run, should the run keep going or be
  cancelled? → A: Keep running; on return the page reconnects to the active run and shows its live
  progress, or its finished result.

## User Scenarios & Testing *(mandatory)*

The users are the student team presenting the project, the professor and graders reviewing it, and
anyone running it locally to explore forecasts. Each story below is one demoable delivery phase.

### User Story 1 - Run a forecast in the new terminal (Priority: P1)

The user opens the app in a browser and lands on a dark, trading-terminal-style **Overview**: one
card per in-scope coin with its latest close, its change over the default period and a sparkline,
each with a quick-start action that opens the Forecast page with that coin and the default inputs
filled in. From there, or from the navigation, they reach the Forecast workspace: an input panel on
the side and a large chart area. They pick a coin (one of the five in-scope coins, Bitcoin
by default), a start and end date, a model, a target (price or log return) and a horizon (1, 5 or
10 days), and an evaluation scheme (walk-forward or quick split). Each field is checked as they
edit it, and problems appear next to the field before anything is downloaded. The panel shows about
how many folds the run will take and warns when the chosen model is slow.

They press **Run**. A progress bar advances fold by fold, and a **Stop** button is available the
whole time. When the run finishes, the **Forecast** page shows:

- an interactive chart of actual versus forecast values, with the uncertainty band where the model
  gives one, which the user can zoom, pan and inspect with a crosshair;
- the forward forecast for the next *h* days past the last date;
- headline KPI cards and a full metrics table comparing the model with the naive baseline;
- a notice when the end date was cut at the holdout cutoff;
- the report metadata, a data-quality section (corrected and dropped rows) and a "How to read these
  results" help panel.

For a direction classifier, the page shows its scores instead (accuracy, balanced accuracy,
macro-F1, log loss, the confusion matrix, band information and a warning if it collapsed onto one
class) and no price chart.

**Why this priority**: Forecasting is the graded core of the project, and this story builds the
connection between the browser and the existing forecasting code that every later page reuses.

**Independent Test**: With only this story built, start the app, run GARCH on BTC-USD with
walk-forward and horizon 1, and check that the metrics shown equal, to the last displayed digit,
the metrics the Streamlit app shows for the same inputs.

**Acceptance Scenarios**:

1. **Given** the app is opened, **When** the Overview loads, **Then** it shows a card for each of
   the five in-scope coins with latest close, change over the default period and a sparkline, and
   no card shows a date on or after the holdout cutoff.
2. **Given** the Overview, **When** the user activates a coin's quick-start action, **Then** the
   Forecast page opens with that coin and the configured default inputs filled in, ready to run.
3. **Given** the app is open, **When** the user sets an end date before the start date, **Then**
   an error appears beside the date fields, **Run** is disabled, and no data is downloaded.
4. **Given** valid inputs and a slow model (RNN, LSTM or a direction classifier) with walk-forward,
   **When** the inputs are complete, **Then** the panel shows the estimated number of folds and a
   warning that the run may take a minute or more.
5. **Given** a run in progress, **When** each fold finishes, **Then** the progress bar advances and
   says which fold is done out of how many.
6. **Given** a run in progress, **When** the user presses **Stop**, **Then** the run ends within a
   few seconds, a message says no results were saved, and the previous result (if any) stays shown.
7. **Given** a finished run, **When** the user presses **Run** again with identical inputs,
   **Then** the stored result is shown at once without refitting.
8. **Given** a finished result is shown, **When** the user changes any input, **Then** the result
   is marked as stale until the user runs again.
9. **Given** the project is configured with the final holdout unlocked, **When** the user opens the
   app, **Then** a clear error explains that the UI only runs in development mode and **Run** is
   disabled; the server also refuses any run request it receives.
10. **Given** a direction classifier is selected, **When** the run finishes, **Then** the Forecast
   page shows the classifier scores and confusion matrix, and the target choice is shown as ignored.

---

### User Story 2 - Backtest the forecasts (Priority: P2)

After a run, the user opens the **Backtest** page. It trades the forecasts the run already
produced, with no refit, and shows equity curves for the strategy net of costs, the strategy before
costs and buy-and-hold, with drawdown and position panels below that move with the main chart when
the user zooms or hovers. A summary table shows gross and net figures side by side, followed by the
settings used and any notes.

A **Backtest settings** panel lets the user change the signal mode, dead band, fill rule, cost per
side (always above zero) and, for classifiers, the minimum confidence. The allowed ranges and
defaults are the ones in the project configuration, and **Reset** restores the defaults. Changing a
setting updates the backtest within moments and never refits a model. The daily ledger (CSV) and
the summary (JSON) can be downloaded.

**Why this priority**: The backtest is the project's main addition beyond the guideline and the
most visual result, but it depends on a finished run from Story 1.

**Independent Test**: Run any model, open Backtest, change the cost per side, and check that only
the backtest figures change, that no fold progress appears, and that the figures equal the
Streamlit app's for the same run and settings.

**Acceptance Scenarios**:

1. **Given** no finished run, **When** the user opens Backtest, **Then** an empty state explains
   that a forecast must be run first.
2. **Given** a finished run, **When** the user opens Backtest, **Then** the three equity curves,
   the drawdown and position panels and the gross/net summary appear without any model fitting.
3. **Given** a cost of 0, or a value outside the configured bounds, **When** the user enters it,
   **Then** an error appears beside the field and the backtest is not recomputed.
4. **Given** a backtest is shown, **When** the user zooms or hovers on one panel, **Then** the other
   panels show the same date range and the same hovered day.
5. **Given** a backtest is shown, **When** the user downloads it, **Then** they receive the same
   ledger CSV and summary JSON the existing export functions produce.

---

### User Story 3 - Compare models on a leaderboard (Priority: P3)

On the **Compare models** page the user picks several models. Before running, the page estimates
the number of fits, names the models whose finished runs will be reused instead of refit, and warns
about slow models. During the comparison a progress bar and **Stop** are shown. The result is a
leaderboard (one row per model plus naive and buy-and-hold, sorted by net Sharpe, switchable
between net and gross figures), an overlay of the equity curves and a Sharpe bar chart. The best
row is highlighted. Models that failed are listed with their error and do not stop the others. The
leaderboard (CSV) and the full comparison (JSON) can be downloaded.

**Why this priority**: It answers "which model is best", but it builds on the run and backtest
plumbing of Stories 1 and 2.

**Independent Test**: Compare GARCH and Kalman on BTC-USD and check that the leaderboard rows,
order and figures equal the Streamlit Compare tab's for the same inputs and settings.

**Acceptance Scenarios**:

1. **Given** no model is selected, **When** the user looks at the page, **Then** the compare action
   is disabled with a hint to choose models.
2. **Given** GARCH was already run with the same inputs, **When** the user compares GARCH and
   Kalman, **Then** the estimate and the result both say GARCH was reused, not refit.
3. **Given** one model fails during a comparison, **When** the comparison ends, **Then** the other
   models appear on the leaderboard and a warning names the failed model and its error.
4. **Given** a leaderboard, **When** the user switches between net and gross, **Then** the table
   and charts update without recomputing anything.
5. **Given** a comparison in progress, **When** the user presses **Stop**, **Then** nothing is
   saved and a message says so.

---

### User Story 4 - Presentation-grade polish (Priority: P4)

The app looks finished in a live demo. KPI numbers count up when a result arrives; pages change
with smooth transitions; while data loads, skeleton placeholders show where content will appear;
every error and empty state has a clear message and a next step. A light theme is available
alongside the default dark one, and the choice is remembered. The layout works on a laptop screen,
a projector and a tablet. Every control can be reached and used with the keyboard, and text and
chart colours meet accessible contrast.

**Why this priority**: Polish matters a lot for the grade, but it only pays off once the pages
from Stories 1–3 exist.

**Independent Test**: Run through Stories 1–3 using only the keyboard, in both themes, at a
1280×720 and a 768-wide window, and check that everything is reachable, readable and laid out
without overlap.

**Acceptance Scenarios**:

1. **Given** a run is loading, **When** the result area is visible, **Then** skeleton placeholders
   are shown instead of a blank area or a bare spinner.
2. **Given** the user switches to the light theme, **When** they reload the page, **Then** the
   light theme is still selected and every chart uses the light colours.
3. **Given** the window is 768 pixels wide, **When** the user opens any page, **Then** the input
   panel collapses into a toggleable drawer and no content overflows horizontally.
4. **Given** the user's system asks for reduced motion, **When** results appear, **Then** counters
   and transitions are shown without animation.

---

### Edge Cases

- The data provider is unreachable or returns no rows for the chosen coin and dates: the run ends
  with a plain message naming the step that failed, and no partial result is stored.
- The browser loses its connection to the server during a run: the page says the connection was
  lost, and on reconnect it shows the run's current status (still running, finished or stopped).
- The user closes or reloads the browser tab during a run: the run keeps going on the server. When
  the app is opened again, it reconnects to the active run and shows its live progress with Stop,
  or, if the run has finished meanwhile, shows its result with the inputs that produced it.
- The user starts a second run while one is running: the app allows only one run at a time and
  tells the user to wait or stop the current one.
- The requested end date is on or after the holdout cutoff: the data stop at the cutoff and the
  Forecast page shows the truncation notice, as in the Streamlit app.
- A backtest's scored period is too short: a message explains it and suggests a longer range or
  walk-forward; the forecast results stay visible.
- Forecast values include missing or non-finite numbers: they are shown as gaps in charts and as
  "—" in tables, never as zero.
- The server is restarted: stored results are gone, and the page shows the empty state rather than
  an error.
- Both the new app and the Streamlit fallback run at the same time: each works on its own.

## Requirements *(mandatory)*

### Functional Requirements

**Overview**

- **FR-000**: The app MUST open on an Overview page with one card per in-scope coin showing the
  latest close, the change over the configured default period and a sparkline of closes over that
  period, all supplied by the server from the existing data layer (so the holdout cutoff and the
  data cache apply). Each card MUST offer a quick-start action that opens the Forecast page with
  that coin and the configured default inputs. A coin whose data cannot be loaded MUST show an
  error state on its own card without affecting the others. The Overview adds no forecasts,
  metrics or backtests.

**Inputs and validation**

- **FR-001**: The app MUST let the user choose the asset (the in-scope coins, with the configured
  default), start date, end date (inclusive), model (every user-selectable model, including the
  direction classifiers, with their notes), target (price or log return), horizon (the configured
  allowed horizons) and evaluation scheme (walk-forward or quick split).
- **FR-002**: The app MUST validate inputs with the project's existing request validation and show
  each problem beside the field it concerns, before any data is downloaded.
- **FR-003**: For walk-forward, the app MUST show the estimated fold count and, for configured slow
  models, a duration warning.
- **FR-004**: The app MUST disable running, and the server MUST refuse every run, backtest and
  comparison request, while the holdout mode is anything other than development; the app MUST show
  why.

**Runs**

- **FR-005**: Forecast runs and comparisons MUST run in the background on the server and report
  progress after every fold, as completed folds out of total folds.
- **FR-006**: The user MUST be able to stop a run or comparison at any time; a stopped run MUST
  store nothing.
- **FR-007**: A result MUST be stored only after the whole run finishes; a repeated request with
  identical inputs MUST return the stored result without refitting.
- **FR-008**: The app MUST mark a shown result as stale when the current inputs differ from the
  inputs that produced it.
- **FR-008a**: A run or comparison MUST NOT depend on the browser staying connected. When the app
  is opened or reloaded, it MUST discover the active job, if any, and reattach to its progress and
  Stop; if the most recent job finished while no browser was connected, the app MUST show its
  result with its inputs restored.
- **FR-009**: Only one run or comparison MAY be active at a time; a second request while one is
  active MUST be rejected with a clear message.
- **FR-010**: Downloaded market data MUST be cached on the server so repeat requests for the same
  coin and dates do not download again.

**Forecast page**

- **FR-011**: For forecasters, the Forecast page MUST show: actual versus forecast with the
  uncertainty band when the model provides one; the forward forecast for the next *h* days; KPI
  cards and the metrics table versus the naive baseline; the holdout truncation notice when it
  applies; the report metadata; the data-quality section; and the "How to read these results" help.
- **FR-012**: For direction classifiers, the Forecast page MUST show the classifier scores, the
  confusion matrix, the band information and the collapse warning, and MUST NOT show a price chart
  or a forward forecast.

**Backtest page**

- **FR-013**: The Backtest page MUST trade the forecasts of the shown run without refitting and
  show net, gross and buy-and-hold equity, drawdown, position, the gross/net summary table, the
  settings line and the notes.
- **FR-014**: The backtest settings (signal mode, dead band, fill rule, cost per side, minimum
  confidence for classifiers) MUST use the configured defaults and bounds, MUST reject a cost of
  zero or below, MUST offer Reset, and MUST be shared by the Backtest and Compare pages.
- **FR-015**: Changing a backtest setting MUST recompute only backtests, and recomputed backtests
  MUST be reused when the same run and settings are requested again.

**Compare page**

- **FR-016**: The Compare page MUST let the user select several models, MUST show the fit estimate,
  reused runs and slow-model warning before running, and MUST run the comparison on one shared fold
  plan with progress and Stop.
- **FR-017**: The Compare page MUST show the leaderboard (sorted by net Sharpe, net/gross switch,
  best row highlighted), the equity overlay and the Sharpe chart, and MUST list failed models with
  their errors and reused runs.

**Exports**

- **FR-018**: The user MUST be able to download the forecasts or predictions (CSV), the run report
  (JSON), the backtest ledger (CSV), the backtest summary (JSON), the leaderboard (CSV) and the
  comparison (JSON), with the same content the existing export functions produce.

**Single source of numbers**

- **FR-019**: Every number, label and table the new app displays as a result MUST come from the
  project's existing service layer. The browser MUST only format and display values; it MUST NOT
  compute any forecast, metric or backtest figure.
- **FR-020**: Result-building helpers that today live inside the Streamlit page (for example the
  metrics table, backtest summary display, leaderboard table and settings line) MUST move into the
  shared, framework-free service layer, and the Streamlit fallback MUST use them from there, so
  both front ends show identical numbers.
- **FR-021**: The Streamlit app MUST keep working with unchanged behaviour.

**Presentation**

- **FR-022**: Charts MUST support zoom, pan, a crosshair with values for the hovered day, and,
  where panels are stacked, a shared date range and hovered day.
- **FR-023**: The app MUST offer a dark theme (default) and a light theme, remember the choice, and
  apply it to charts as well as page elements.
- **FR-024**: The app MUST show skeleton placeholders while loading, and a message with a next step
  for every empty and error state.
- **FR-025**: The layout MUST work from tablet width (768 px) to large displays; below laptop width
  the input panel MUST become a toggleable drawer.
- **FR-026**: Every control MUST be keyboard-operable with a visible focus indicator; text MUST meet
  WCAG 2.1 AA contrast; animations MUST be disabled when the user's system requests reduced motion.

**Running the app**

- **FR-027**: The app MUST start locally with at most two documented commands, and a production
  build MUST be servable from a single local address.

### Key Entities

- **Coin overview**: per in-scope coin, the latest close and its date, the change over the default
  period and the close series for the sparkline.
- **Run request**: the user's inputs (asset, dates, model, target, horizon, scheme). It identifies
  a stored result; two identical requests refer to the same result.
- **Job**: a background run or comparison, with an identifier, status (queued, running, finished,
  stopped, failed), progress (folds done out of total) and, when finished, a reference to its
  result.
- **Run result**: the scored forecast or classification, the forward forecast, report metadata and
  data-quality report for one run request.
- **Backtest settings**: signal mode, dead band, fill rule, cost per side and minimum confidence.
- **Backtest result**: the equity, drawdown and position series, summary table, settings line,
  notes and exports for one run result and one set of backtest settings.
- **Comparison**: the selected models on one shared fold plan, the reused runs, the failed models
  and the leaderboard with its charts and exports.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every capability listed in FR-000 to FR-018 can be performed in the new app, checked
  against a parity list of every Streamlit feature, with no item missing.
- **SC-002**: For at least three reference scenarios (a forecaster on walk-forward, a forecaster on
  quick split, a direction classifier), every displayed metric, backtest figure and leaderboard
  value equals the Streamlit app's to the last displayed digit.
- **SC-003**: Invalid inputs show their error within half a second of the edit, with no download.
- **SC-004**: After Stop, the page confirms within 3 seconds that the run was stopped and nothing
  was saved; computation halts at the end of the fold in progress, as in the Streamlit app.
- **SC-005**: A backtest settings change updates the page within 1 second for a 5-year daily run.
- **SC-006**: A first-time user can run a forecast, open its backtest and compare two models
  without help in under 3 minutes.
- **SC-007**: In a side-by-side review of the two front ends, reviewers rate the new app as more
  professional and easier to read than the Streamlit app.
- **SC-008**: An automated accessibility check reports no serious or critical issues on any page in
  either theme.
- **SC-009**: The existing offline test suite still passes, and the new server and browser test
  suites pass.

## Assumptions

- **Technology** (set by constitution v2.2.0): the HTTP API is FastAPI with Pydantic in
  `src/api/`; the front end is Vite + React + TypeScript in `web/` with a committed lockfile.
  Chart libraries, component libraries and the progress transport are chosen in the plan.
- Single local user on one machine; no authentication, no multi-user sessions, no cloud deployment.
- Stored results live in server memory for the life of the server process, as Streamlit keeps them
  for the life of a session; they are not persisted to disk.
- The UI language is English, as in the Streamlit app.
- Desktop and tablet browsers (current Chrome, Firefox, Safari, Edge) are supported; phones narrower
  than 768 px are not a target.
- Removing the Streamlit app, changing models, validation or strategy logic, and adding new metrics
  are out of scope.
- The existing service layer already exposes validation, fold estimates, runs with per-fold
  progress callbacks, forward forecasts, backtests, comparisons, leaderboards and exports; this
  feature adds no new financial logic.
- Feature 012 (volatility-target sizing) is merged but exposes its sizing setting only through
  `configs/backtest.yaml`, not the Streamlit settings panel; the new app therefore does not add a
  sizing control, and backtests use whatever sizing the configuration sets.
