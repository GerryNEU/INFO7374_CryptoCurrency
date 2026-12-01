# Research: Streamlit Forecast UI

**Feature**: `006-streamlit-forecast-ui` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

Every decision below was checked against the code on `main` (`068b7ff`). Probe scripts were run
against synthetic data; their results are quoted where they settle a question.

## R0. UI framework and charting library

- **Decision**: Streamlit (`streamlit>=1.40`; 1.67.0 resolves today) for the page, Plotly
  (`plotly>=5.20`; 7.2.0 resolves) for charts.
- **Rationale**: Streamlit is the UI framework named by the constitution (Technology & Data
  Constraints). Plotly gives hover values, zoom and a filled interval band with no extra code, and
  `st.plotly_chart` renders it natively. `streamlit.testing.v1.AppTest` runs the script headless and
  offline, so the UI can be tested in pytest without a browser.
- **Alternatives considered**: matplotlib (`st.pyplot`), which renders static images with no hover;
  Altair, which ships with Streamlit but needs more code for interval bands and the separate
  forward point.

## R1. Split between a testable service layer and a thin page

- **Decision**: All logic lives in plain-Python modules under `src/app/` that never import
  Streamlit: `settings.py` (app config), `service.py` (validate, load, run, forward forecast),
  `report.py` (report block, CSV/JSON export), `errors.py` (user-facing messages). The page
  `src/app/streamlit_app.py` only draws widgets, calls the service and renders the result.
- **Rationale**: Principle VI (logic in `src/`) and Principle VII (every module tested). The
  service can be unit-tested with `FakeFetcher` and tiny model overrides; the page needs only a few
  `AppTest` smoke tests.
- **Alternatives considered**: putting the logic in the page script, which is hard to test and
  re-runs top to bottom on each interaction.

## R2. Model registry location and shape

- **Decision**: `src/models/registry.py` with an ordered mapping from a key (`garch`, `kalman`,
  `rnn`, `lstm`, `naive`) to a `ModelSpec(key, label, cls, targets, user_selectable)`. `build(key,
  target, horizon, **overrides)` returns a fresh forecaster. `naive` is registered with
  `user_selectable=False`: it is always added as the baseline, never offered in the model selector.
- **Rationale**: the roadmap puts the registry in 006, and 007 (backtest) and 008 (leaderboard) will
  need the same mapping, so it belongs next to the models, not inside the app. The `overrides`
  argument lets tests pass tiny RNN/LSTM settings without editing production YAML (as in 005).
- **Alternatives considered**: `src/app/registry.py` (would force 007 to import from the UI
  package); entry-point discovery (unneeded for five fixed models).

## R3. Walk-forward scheme: reuse `compare_models`

- **Decision**: The walk-forward scheme calls `compare_models({key: model}, df, asset=...)`, which
  already builds one shared fold plan from `configs/validation.yaml`, adds the naive baseline and
  scores both on the same folds (FR-012a).
- **Rationale**: no new evaluation code, and the report metadata comes straight from
  `RunDescription`.
- **Measured cost**: on 1,826 synthetic BTC-like rows (five years, 7-day calendar) the default
  settings give **49 folds**. Production fits take GARCH < 0.05 s, Kalman ≈ 0.02 s, RNN ≈ 0.6 s,
  LSTM 0.4–1.9 s (growing with the expanding window). Walk-forward is therefore about 1–2 s for
  GARCH/Kalman and roughly 0.5–1.5 min for RNN/LSTM (SC-002, FR-015a).
- **Live check (2026-12-01, T042)**: on real BTC-USD data, 2021-05-31..2026-05-31, Kalman walk-forward
  (49 folds) took 1.5 s and LSTM walk-forward with the production config took 131 s (98 fits).
  LSTM quick split took 4.2 s. The fold-count warning (FR-015a) is therefore warranted.

## R4. Quick scheme: a one-fold plan through the same code path

- **Decision**: The quick scheme also calls `compare_models`, with fold overrides that produce
  exactly one fold: `scheme="expanding"`, `test_size = max(ceil(test_fraction · n), min_test_rows)`,
  `purge_gap = max(validation purge_gap or h, h)`, `train_size = n − purge_gap − test_size`,
  `step = test_size`, `min_last_test_fraction = 1.0`. `test_fraction` (default 0.2) and
  `min_test_rows` come from `configs/app.yaml`.
- **Rationale**: `make_folds` yields `n_full = (n − t − g − m) // m + 1 = 1` and no tail for these
  values, so the quick result has the same `WalkForwardResult` shape, the same purge-gap guard and
  the same baseline handling as walk-forward. The report shows the app-level scheme name
  (`quick_split`) next to the fold settings.
- **Alternatives considered**: a hand-written split (duplicates the purge-gap and baseline logic);
  calling `model.fit/predict` directly (no shared baseline scoring).

## R5. Per-fold progress and stopping a run

- **Decision**: Add an optional keyword-only `on_fold: Callable[[FoldProgress], None] | None = None`
  to `walk_forward` and `compare_models` in `src/validation/`. It is called after each fold with
  `(label, fold_number, folds_done, folds_total)`; `compare_models` reports totals across all
  models (selected model + baseline). Default `None` keeps 002 behaviour bit-identical.
- **Stopping**: the page renders a Stop button while a run is in progress. Streamlit interrupts a
  running script at its next Streamlit call when a widget is used, then reruns. The progress
  callback updates `st.progress` after every fold, so the interrupt lands at a fold boundary. The
  result is stored in `st.session_state` only after the whole run (scored + forward) finishes, so a
  stopped run leaves no partial metrics and the previous result stays visible (FR-015b). A fit in
  progress finishes before the stop takes effect (at most one fold's fit time, ≤ 2 s measured).
- **Rationale**: per-fold progress needs a hook inside the fold loop; a callback is the smallest
  backwards-compatible change and is useful to 008 too.
- **Alternatives considered**: running folds in a background thread with a cancel flag (thread
  safety of PyTorch/Streamlit context, more code); re-implementing the fold loop in the app
  (duplicates `_run_fold` checks).

## R6. Forward (unscored) forecast

- **Decision**: Fit a fresh model on the whole loaded range (already cut before the holdout
  cutoff), then call `predict` on a placeholder frame of `h` future rows whose `close` and
  `log_return` are NaN, and keep the last row: its forecast origin is the last observed row, so it
  is the h-step forecast. Future dates: 7-day calendar → next `h` calendar days; weekday calendar →
  next `h` business days (exchange holidays are not modelled; the report says so).
- **Probe result**: for `h ∈ {1, 5}` and both targets, naive, GARCH, Kalman, RNN and LSTM all
  returned a finite `y_pred` (and `sigma/lower/upper` where supported) for the last placeholder row.
  This works because `predict` uses only rows `≤ i − h` for row `i`; the NaN rows are never read
  for the kept forecast.
- **Rationale**: uses only the public `fit/predict` contract (Principle III), so the UI needs no
  model-specific code.
- **Alternatives considered**: a new `forecast_ahead()` method on `BaseForecaster` (changes the
  shared interface for one consumer).

## R7. Caching

- **Decision**: (a) `@st.cache_data` wraps the page's `load_data(ticker, start, end)` (constitution
  requirement), on top of the data layer's on-disk cache in `data/raw/`. (b) Finished results are
  kept in `st.session_state["results"]`, a dict keyed by the frozen `RunRequest`, so an identical
  request in the same browser session is served without refitting (FR-014a). Nothing result-related
  is written to disk.
- **Rationale**: `session_state` is per session and in memory, exactly matching the clarification;
  `st.cache_data` for results would be shared across sessions in the process.
- **Alternatives considered**: `st.cache_resource` for fitted models (not needed; results are small).

## R8. Holdout safety in the UI

- **Decision**: (a) The page never edits `holdout.mode` and offers no control for it (FR-016).
  (b) If `configs/data.yaml` is set to `final_eval`, the app shows a blocking notice and does not
  run, because the UI's results are labelled development results and final evaluation must stay a
  deliberate, logged step (spec Assumptions). (c) Start dates on/after the cutoff are rejected
  before any download; end dates on/after the cutoff are passed through and the data layer clamps
  them (`QualityReport.truncated_by_holdout`), which the app reports.
- **Rationale**: the data layer already enforces the holdout in dev mode; the UI adds the
  final-eval guard and clear messages.

## R9. Input validation before download

- **Decision**: `validate_request` checks, without network access: start < end; start before the
  cutoff; horizon in `allowed_horizons`; model key selectable; and an *estimated* row count (calendar
  days for `7d`, business days for `weekday`, end clamped to the cutoff) against the minimum the
  scheme needs (walk-forward: `min_train_size + purge_gap + ceil(min_last_test_fraction ·
  test_size)`; quick: `min_rows_quick` from app config). After loading, the exact checks
  (`FoldConfigError`, model minimum training sizes) run again on the real index and map to the same
  message.
- **Rationale**: FR-008 asks for validation before any download; real calendars (holidays, gaps)
  can only be checked after loading, so the estimate is a pre-filter and the exact check is final.

## R10. Errors shown to the user

- **Decision**: `src/app/errors.py` maps known exceptions to `UserFacingError(step, message,
  hint)` with `step ∈ {input, data, fit, forecast, config}`: `HoldoutViolationError` → input,
  `DataUnavailableError` → data, `FoldConfigError` → input, `WalkForwardError` (wraps GARCH, Kalman
  and RNN/LSTM fit/predict errors with fold context) → fit, errors from the forward forecast →
  forecast, `ConfigError` → config. Any other exception becomes a generic "unexpected error in
  <step>" message; the traceback goes to the server log, never to the page (FR-023).
  Model warnings (`KalmanConvergenceWarning`, GARCH/RNN collapse diagnostics) are captured and
  listed as notes under the result.

## R11. Report block and reproducibility

- **Decision**: The report is the comparison's `RunDescription.to_dict()` plus: app scheme name,
  requested range, actual range (from `QualityReport`), holdout truncation flag, price source
  (`corrected`), evaluation mode (`development`), the model's resolved configuration (from its
  `configs/models/<name>.yaml`), the git commit (when available, else `"unknown"`), and for the
  forward forecast its fit range and target date.
- **Rationale**: SC-005 requires a reviewer to reproduce the run from the report alone; seed, fold
  settings and model config together make that possible.

## R12. Export formats

- **Decision**: CSV: one row per date with `date, kind (scored|forward), fold, y_true, y_pred,
  sigma, lower, upper, baseline_pred`; JSON: `{report, metrics, data_quality, notes}`. Both are built
  by `src/app/report.py` as bytes for `st.download_button`.

## R13. Asset universe: adding USD/CNY

- **Decision**: Add `{ticker: CNY=X, name: USD/CNY, asset_class: fx, calendar: weekday,
  has_volume: false, aliases: []}` to `configs/assets.yaml`; change `N_ASSETS` in `src/config.py`
  from 10 to 11; update `tests/test_config.py` (11 assets) and `tests/data/test_assets.py` (CNY=X
  is now valid; use another unknown ticker in the "bad" list); update the 001 config-schema contract
  note and the CLAUDE.md asset table.
- **Constitution note**: Principle I says the universe is "BTC-USD, GC=F, CL=F and the seven major
  FX pairs". The guideline (page 3) also lists `CNY=X`, and the guideline wins, so adding it is
  required, not optional. The constitution's wording should be amended (PATCH, v2.0.1) to name
  USD/CNY; that amendment is a task in this feature.

## R14. Testing strategy

- **Decision**:
  - `tests/models/test_registry.py`: every key builds, targets, `naive` not selectable, overrides
    pass through, unknown key errors.
  - `tests/validation/test_progress.py`: `on_fold` is called once per fold per model with correct
    totals; results are identical with and without the callback.
  - `tests/app/test_service.py`: validation messages, quick plan has one fold with purge ≥ h,
    baseline on the same rows, forward forecast date/finite values for both calendars, holdout
    clamping reported, final-eval mode blocked, identical requests give identical results.
    **Leakage test**: perturbing rows after the last date used never changes the scored forecasts or
    the forward forecast, and no returned date is on/after the cutoff (SC-006).
  - `tests/app/test_sweep.py`: SC-001 sweep, 11 assets × 4 models × 2 targets with the quick scheme
    on `FakeFetcher` data, tiny RNN/LSTM overrides; every combination returns a result or a
    `UserFacingError`. A production-config version is marked `slow`.
  - `tests/app/test_report.py`: CSV columns and forward flag, JSON keys, report fields (FR-020).
  - `tests/app/test_streamlit_app.py`: `AppTest` smoke tests (page loads with 11 assets; Run on
    fixture data shows chart, metrics, report, forward forecast; invalid dates disable Run; no
    traceback element on a forced failure).
