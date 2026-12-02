# Feature Specification: Direction Classifier

**Feature Branch**: `010-direction-classifier`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: "010 direction-classifier (roadmap, CLAUDE.md): softmax three-class
(down / flat / up) classifier, an extension of the RNN/LSTM in 005, with the flat band set in
config. A source of trading signals." (No text was passed to `/speckit-specify`; the description
is the roadmap entry for feature 010, matching the current branch.)

## Clarifications

### Session 2026-12-01

- Q: How is the flat band defined? → A: Volatility-scaled: band = k × (standard deviation of
  daily log returns in the training window) × √h. Only k is set in configuration. The band is
  computed per fold from the training window only.
- Q: How far does the classifier reach into the UI? → A: It appears in the Backtest tab and the
  Compare-models leaderboard, driven by the existing 008 sidebar settings. The Forecast tab shows
  no forecast chart for it (refined by the next answer).
- Q: How does the user start a classifier run that the Backtest tab can backtest, given that the
  Backtest tab backtests the sidebar's run? → A: The classifiers join the sidebar Model list. When
  one is selected, the Forecast tab shows only the classification scores and the baselines (no
  forecast chart), with a note pointing to the Backtest tab. One run button; backtests reuse the
  run without a refit.
- Q: What happens to the sidebar Target choice (price / log return) when a classifier is selected?
  → A: Either target is accepted and ignored. The run, report and exports are labelled
  "target: direction", and changing only the target does not start a new run.
- Q: What does the leaderboard's directional-accuracy column show for classifier rows? → A: A
  comparable figure. Days with an "up" or "down" call are scored with the forecasters' sign rule
  (a zero actual move is excluded and counted). "Flat" calls are left out, and the share of flat
  calls is shown beside the figure.
- Q: Does the backtest dead-band setting apply to classifier runs? → A: No. The dead band is
  ignored for classifiers; the report says "dead band: not used (class signal)". Minimum
  confidence is the only filter on classifier calls.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Classify the direction of the next move, out of sample (Priority: P1)

An analyst (the student, a grader, or the BTC report in 009) picks an asset, a date range, a
recurrent network (RNN or LSTM) and a horizon *h* ∈ {1, 5, 10}. Instead of predicting how far the
price will move, the classifier predicts **which way**: down, flat or up over the next *h* bars. A
move counts as "flat" when its size stays inside a configured flat band. For every out-of-sample
day the classifier gives a probability for each of the three classes, which sum to 1, and the
class it picks. The analyst runs it through the same walk-forward plan the forecasters use and
gets classification scores per fold and overall, next to two simple baselines.

**Why this priority**: the regressors in 005 tend to collapse toward "no change", so their
direction signal is weak. A model trained directly on direction is the guideline's softmax
variant (constitution III reserves softmax for exactly this extension). It is also the source
of the trading signal in Story 2.

**Independent Test**: train a tiny classifier on a synthetic series whose direction can be
predicted by construction, for example a regime-switching drift whose sign persists for many
bars. Check that walk-forward accuracy beats the majority-class baseline by a clear margin. On a
pure random walk, check that it does not beat that baseline beyond chance.

**Acceptance Scenarios**:

1. **Given** an asset, a date range, a network type and horizon *h*, **When** the classifier is
   evaluated walk-forward, **Then** every test day gets three class probabilities that sum to 1
   (within numerical tolerance) and one predicted class, and the result states the asset, date
   range, horizon, flat band, validation scheme and whether it comes from walk-forward or from
   the final holdout.
2. **Given** the same request run twice with the same configured seed, **When** both runs
   finish, **Then** the probabilities and predicted classes are identical.
3. **Given** a finished evaluation, **When** the analyst reads the scores, **Then** they see
   accuracy, balanced accuracy, macro-F1, log loss and a 3×3 confusion matrix per fold and over
   all folds. They also see the same scores for the majority-class baseline and the
   "same direction as the last *h* bars" baseline.
4. **Given** a training window in which one class is rare, **When** the classifier is fit,
   **Then** training corrects for the imbalance (by default with class weights computed from
   the training window only) and the class counts are reported.

---

### User Story 2 - Trade on the predicted direction, after costs (Priority: P1)

The analyst turns the classifier's predictions into positions: "up" is long, "down" is short (or
flat in long-only mode) and "flat" is flat. The positions are backtested with the same rules as
every other strategy in the project: a decision at day *t* trades at *t+1* at the earliest,
horizons above 1 use staggered sleeves, every entry and exit is charged 0.1% per side, and
returns are annualized from the asset's calendar. The analyst gets gross and net performance and
the buy-and-hold benchmark.

**Why this priority**: the roadmap calls the classifier "a source of trading signals". Without
the backtest, accuracy numbers do not show whether the signal survives costs.

**Independent Test**: feed a hand-written sequence of predicted classes and a small price series
to the backtest. Check that positions, trades, costs and returns match a hand calculation, and
that they equal the result of the existing engine for the equivalent long/flat/short decisions.

**Acceptance Scenarios**:

1. **Given** a prediction made from data up to day *t*, **When** it is backtested, **Then** the
   position it implies earns no return on or before day *t*.
2. **Given** a configured minimum confidence, **When** the most likely class has a probability
   below it, **Then** that day's decision is flat.
3. **Given** a finished backtest, **When** the analyst reads the report, **Then** it states the
   asset, date range, validation scheme, cost assumption, signal rule and confidence threshold,
   states that the dead band is not used, and shows gross and net performance next to
   buy-and-hold.
4. **Given** a non-zero dead band in the backtest settings, **When** a classifier run is
   backtested, **Then** its positions are identical to those with a zero dead band.

---

### User Story 3 - Compare the classifier's signal with the regressors' signal (Priority: P2)

On one shared walk-forward plan, the analyst puts the classifier's backtest next to the backtests
of the existing forecasters (GARCH, Kalman, RNN, LSTM and the naive baseline). They can then see
whether training on direction gives a better trading signal than taking the sign of a forecast
value.

**Why this priority**: this is the question the extension exists to answer, but it only adds
value once Stories 1 and 2 work.

**Independent Test**: run the comparison on fixture data with tiny networks. Check that the
classifier's row and the forecasters' rows share the same days, cost rate and fill rule, and that
one model failing does not stop the others.

**Acceptance Scenarios**:

1. **Given** one asset, date range and horizon, **When** the comparison runs, **Then** each
   classifier and each forecaster is scored on the same test days with the same backtest
   settings, and the table shows net and gross performance for each.
2. **Given** a classifier that fails on one fold, **When** the comparison runs, **Then** the
   failure is reported for that model and the remaining models are still compared.

---

### User Story 4 - Backtest and compare the classifier from the app (Priority: P3)

In the app, the user picks the RNN or LSTM direction classifier from the sidebar Model list and
presses the usual Run button. The Forecast tab shows only the classification scores and the
baselines (no forecast chart), with a note pointing to the Backtest tab. The Backtest tab
backtests that run, driven by the existing "Backtest settings" sidebar panel. The classifiers can
also be included in the Compare-models leaderboard.

**Why this priority**: the guideline's UI requirements are already met by 006. Using the
classifier from the app is a convenience on top.

**Independent Test**: page tests on fixture data with tiny networks. Choosing the classifier in
the sidebar and running it shows the classification scores in the Forecast tab and its equity
curve and gross and net results in the Backtest tab. The leaderboard has a row for it. The
behaviour of every tab for the regression models does not change.

**Acceptance Scenarios**:

1. **Given** the app in development mode, **When** the user backtests a direction classifier,
   **Then** its results appear with the same asset, date, scheme and cost labels as the other
   models, plus the flat band setting (k) and the confidence threshold.
2. **Given** a finished classifier run, **When** the user changes only backtest settings (signal
   mode, dead band, fill, cost, minimum confidence), **Then** only the backtest is recomputed and
   the classifier is not refit.
3. **Given** the Compare-models tab, **When** the comparison runs, **Then** the classifiers
   appear as leaderboard rows next to the forecasters, and the forecast-error columns that do not
   apply to them (RMSE, MAE, MAPE) are shown as not applicable, not as zero. Their directional
   accuracy covers "up"/"down" calls only, and their share of "flat" calls is shown next to it.
4. **Given** a finished classifier run, **When** the user opens the Forecast tab, **Then** it shows
   the classification scores and baselines (FR-012, FR-013) and a note pointing to the Backtest
   tab, and no forecast chart, forecast-error table or forward forecast.

---

### Edge Cases

- **Labels that reach past the training window.** The label of a training sample at day *t*
  depends on prices up to *t+h*. Samples whose label window extends past the last training row
  are dropped. A label is never built from purge-gap or test rows.
- **Flat band from data.** The volatility-scaled band is computed from the training window only,
  held fixed for that fold's test window, and reported per fold. A training window with zero
  return variance gives a zero band, so every non-zero move is up or down. A warning is issued in
  that case.
- **A class missing from the training window.** If one class never occurs, for example "flat"
  under a very narrow band, the fit still succeeds. That class can still be predicted only
  through the model's probabilities. A warning names the missing class, and per-class scores for
  it are reported as undefined, not as zero.
- **Exact ties.** A move exactly on the band edge is assigned by a fixed, documented rule (on the
  edge counts as flat). When the two highest class probabilities tie (differ by less than
  1e-12), the decision is flat.
- **Too few samples.** A training window too short to form the configured minimum number of
  labelled samples is refused with a clear message, as in 005.
- **Collapse to one class.** If the classifier predicts the same class on nearly every test day,
  the result is flagged, just as 005 flags a regressor that collapses to "no change".
- **Non-positive prices.** A day whose log return is undefined (CL=F, April 2020) gives no
  label to any h-step move that spans it: those days are unscored and counted. Input windows that
  contain the missing return still produce a prediction; as in 005, the missing input is set to
  the training mean.
- **Holdout.** The classifier uses only the data the validation layer gives it, so it can reach
  the holdout only through the gated, logged final evaluation.
- **Missing predictions in the backtest.** These follow the existing missing-forecast policy:
  flat by default, or "hold" if configured.

## Requirements *(mandatory)*

### Functional Requirements

**Labels and classes**

- **FR-001**: The system MUST define three ordered classes: down, flat and up. For a sample
  decided at day *t* with horizon *h*, the label comes from the cumulative log return from *t*
  to *t+h*: "up" if it is above the flat band, "down" if it is below minus the band, otherwise
  "flat".
- **FR-002**: The flat band MUST be volatility-scaled: band = k × σ_train × √h, where σ_train is
  the standard deviation of the training window's daily log returns. The multiplier k MUST come
  from configuration, never from a literal in code. σ_train MUST be computed from the training
  window only and held fixed for that fold's test window. The band in effect for each fold MUST
  be reported.
- **FR-003**: Labels MUST be built only from rows the sample is allowed to see. Training samples
  whose label window extends past the last training row MUST be dropped.

**Model**

- **FR-004**: The classifier MUST be available with both recurrent network types from 005 (RNN
  and LSTM). It MUST reuse their input windows of past log returns, their train-window-only
  scaling, their chronological early stopping and their 2–3 layer, ~16 unit size, with its own
  settings in configuration.
- **FR-005**: The output layer MUST be a softmax over the three classes, trained with a
  cross-entropy loss. By default the loss is weighted by inverse class frequency in the training
  window, and this can be switched off in configuration.
- **FR-006**: The classifier MUST support horizons *h* ∈ {1, 5, 10}, with the same purge gap rule
  (gap ≥ *h*) as every other model.
- **FR-007**: The classifier MUST NOT change the regression models of 005 or their outputs.

**Interface and leakage**

- **FR-008**: The classifier MUST follow a single classifier contract with `fit` on a training
  window and `predict` on a test window. The output is indexed by the test dates, holds the
  probability of each class and the predicted class, and carries model, horizon and band
  metadata. Because constitution III forbids model-specific columns in the forecaster schema,
  this contract is declared separately and does not add columns to the forecaster output.
- **FR-009**: The prediction for test day *i* MUST depend only on the training window and on test
  rows at positions ≤ *i − h*. A conformance check MUST verify this by perturbing later rows
  (as the forecaster conformance check does) and MUST also check the output schema, that
  probabilities sum to 1, and that `predict` before `fit` raises an error.
- **FR-010**: Seeds MUST come from configuration, so that repeated runs are identical.

**Evaluation**

- **FR-011**: The classifier MUST run through the existing walk-forward plan (same folds, a fresh
  fit per fold, purge rows used as history only). It MUST also run through the final-holdout
  evaluation under the same gating and logging rules.
- **FR-012**: Results MUST report accuracy, balanced accuracy, macro-F1, multi-class log loss and
  the confusion matrix, per fold and in total, together with class counts for the training and
  test windows.
- **FR-013**: Results MUST always include two baselines scored on the same days: the
  majority class of each training window, and "the same class as the realised move over the
  last *h* bars".
- **FR-014**: Reported results MUST state the asset, date range, horizon, flat band, validation
  scheme and whether they come from walk-forward or from the final holdout.

**Trading signal**

- **FR-015**: Predicted classes MUST map to directions: up → +1, down → −1 (0 in long-only mode),
  flat → 0. If the most likely class has a probability below a configured minimum confidence
  (default: no minimum), the decision is flat.
- **FR-016**: The directions MUST be backtested with the existing engine's rules unchanged: a
  decision at *t* fills at *t+1* at the earliest, horizons above 1 use staggered sleeves, the
  configured costs apply (default 0.1% per side), gross and net are both reported, annualization
  comes from the asset calendar, and buy-and-hold is the benchmark. The one exception: the
  dead-band setting MUST NOT be applied to classifier decisions. The report MUST state "dead band:
  not used (class signal)", and minimum confidence (FR-015) is the only filter on classifier
  calls.
- **FR-017**: A leakage test MUST show that changing prices after day *t* does not change the
  direction decided at *t*.
- **FR-018**: A comparison MUST put the classifiers' backtests next to the forecasters'
  backtests on one shared plan with identical backtest settings. If one model fails, the failure
  is reported and the others are still compared.

**App**

- **FR-019**: The RNN and LSTM direction classifiers MUST be selectable in the sidebar Model list
  and run with the existing Run button. The Backtest tab MUST backtest a classifier run the same
  way it backtests a forecaster run, and the classifiers MUST be includable in the Compare-models
  leaderboard.
- **FR-019a**: For a classifier run, the Forecast tab MUST show only the classification scores and
  baselines with a note pointing to the Backtest tab. It MUST NOT show a forecast chart, a
  forecast-error table or a forward forecast.
- **FR-019b**: A classifier run MUST accept either sidebar target and ignore it. Its results,
  report and exports MUST be labelled "target: direction". Two classifier requests that differ
  only in target MUST count as the same run, so the second one reuses the first without a refit.
- **FR-020**: The minimum-confidence threshold MUST join the existing backtest settings panel,
  with its bounds in configuration. Changing any backtest setting MUST recompute only the
  backtest and MUST NOT refit a classifier.
- **FR-021**: In the leaderboard and its exports, forecast-error measures that do not apply to a
  classifier (RMSE, MAE, MAPE) MUST be shown as not applicable. Classification scores (balanced
  accuracy, log loss) MUST be available for classifier rows.
- **FR-021a**: For classifier rows, directional accuracy MUST be computed on the days with an "up"
  or "down" call, using the same sign rule and exclusion counting as the forecasters (a zero
  actual move is excluded and counted). "Flat" calls MUST be left out of it, and the share of
  scored days called "flat" MUST be reported next to it.
- **FR-022**: The app's existing rules MUST hold: it runs in development mode only, and the
  behaviour of the existing tabs for the regression models does not change.

### Key Entities

- **Direction class**: one of down, flat or up, ordered, defined relative to the flat band over
  horizon *h*.
- **Flat band**: the threshold that separates "flat" from a move, k × σ_train × √h, with k
  from configuration and σ_train from each fold's training window.
- **Direction prediction**: per test day, the three class probabilities, the predicted class, the
  decision date (*t*) and the target date (*t+h*).
- **Classification result**: per fold and overall scores, the confusion matrix, class counts, the
  baseline scores, warnings (missing class, collapse) and the labels required by FR-014.
- **Direction signal**: the long/flat/short decision derived from a prediction. It is the input
  to the existing backtest engine.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On a synthetic series with persistent direction regimes, walk-forward balanced
  accuracy exceeds the majority-class baseline by at least 10 percentage points. On a synthetic
  random walk, it stays within 5 percentage points of the baseline.
- **SC-002**: 100% of test days have class probabilities that sum to 1 within 1e-6, and a repeat
  run with the same seed reproduces every prediction exactly.
- **SC-003**: The perturbation leakage checks for both the classifier and its trading signal
  pass for *h* ∈ {1, 5, 10}, and no label in any fold uses a row outside the training window.
- **SC-004**: Backtesting the classifier's decisions gives exactly the same positions, costs and
  returns as the existing engine given the equivalent long/flat/short decisions with a zero dead
  band, so no rule is re-implemented differently.
- **SC-005**: Every reported result (scores and backtest) carries all the labels required by
  FR-014 and constitution IV. A reviewer can check this from the report alone.
- **SC-006**: The classifier's fast tests (tiny networks, a few epochs, CPU only) add no more than
  about 30 seconds to the offline test suite.

## Assumptions

- The classifier works on log returns only. Its target is "direction", because direction is the
  same whether it is read from price or from return. The app's price / log return choice is
  accepted and ignored for it (FR-019b). It is reported as a separate model family.
- Inputs are the same windows of past log returns used in 005. Adding factor columns (DXY, VIX,
  S&P 500, ETH) as inputs is out of scope.
- Position sizing by probability (for example exposure = P(up) − P(down)) is out of scope. Only
  long/flat/short decisions, with an optional confidence threshold, are in scope.
- Hyperparameter search is out of scope. Settings come from configuration, as for the other
  models.
- The BTC notebooks and the final report (009) may use the classifier's results, but they are
  not part of this feature.
- This feature depends on 002 (walk-forward and final evaluation), 005 (recurrent networks), 007
  (backtest engine) and 008 (Backtest and Compare-models tabs).
- A default k of about 0.25 is a starting point to tune in the plan. It is not a requirement.
