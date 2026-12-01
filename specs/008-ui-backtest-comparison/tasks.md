---

description: "Task list for feature 008: UI backtest tab and model leaderboard"
---

# Tasks: UI Backtest Tab and Model Leaderboard

**Input**: Design documents from `specs/008-ui-backtest-comparison/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/ (app_backtesting.md, ui.md, config_schema.md), quickstart.md

**Tests**: Included. Constitution VII requires tests for every `src/` module and dedicated leakage
tests. quickstart.md lists the scenarios. All tests stay offline. They use `FakeFetcher`, the
`TINY` neural-net overrides and the `make_request` helper in `tests/app/conftest.py`, and the temp
config dir from `tests/conftest.py`.

**Organization**: tasks are grouped by user story, so each story can be built and tested on its
own.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: US1 / US2 / US3 from spec.md

---

## Phase 1: Setup

**Purpose**: configuration and the empty module.

- [X] T001 Add the `backtest_ui` section to `configs/app.yaml`, with the keys and values in contracts/config_schema.md (`max_cost_per_side: 0.01`, `cost_step: 0.0005`, `max_dead_band: 0.05`, `dead_band_step: 0.0005`) and a comment citing spec 008 FR-020. Check that the test config fixture in `tests/conftest.py` copies `app.yaml` from `configs/`. If it writes its own `app.yaml`, add the same section there.
- [X] T002 [P] Create `src/app/backtesting.py` with a module docstring (spec 008, contracts/app_backtesting.md, "never imports Streamlit") and an empty `__all__`. Create `tests/app/test_backtesting.py` with module docstring and imports only.

---

## Phase 2: Foundational (blocking prerequisites)

**Purpose**: the settings loader, the knobs, the extracted comparison table and the extended
`ScoredForecast`. US1–US3 all depend on these.

**⚠️ No user-story work starts before this phase is done.**

- [X] T003 [P] Extend `tests/app/test_settings.py`: the real `app.yaml` loads `AppSettings.backtest_ui` with the values from T001. Each failure in contracts/config_schema.md raises `ConfigError` with a message starting `app.yaml: backtest_ui.<key>:`: a missing key, an unknown key, a value of 0 or below or a bool, a step greater than its maximum, and a `backtest.yaml` `cost_per_side`/`dead_band` default above the matching maximum. Write the YAML edits into the temp config dir.
- [X] T004 Implement `BacktestUiSettings` in `src/app/settings.py`, per data-model.md BacktestUiSettings.max_cost_per_side, BacktestUiSettings.cost_step, BacktestUiSettings.max_dead_band and BacktestUiSettings.dead_band_step. Add it as a field `backtest_ui` on `AppSettings` and parse it in `load_app_settings()` with the existing `_mapping`/`_fail` helpers. Cross-check it against `load_backtest_settings()` (the configured defaults must not exceed the maximums). Make T003 pass.
- [X] T005 [P] Extend `tests/validation/test_compare.py`: `comparison_table(cmp.results)` equals `cmp.table` from `compare_models` (`pd.testing.assert_frame_equal`) on the existing synthetic fixture, and it raises `ValueError` when `BASELINE_LABEL` is missing from `results`.
- [X] T006 Refactor `src/validation/compare.py`: move the inline table code (aggregates, `rmse_ratio`, `mae_ratio`, `evaluation`) into a public `comparison_table(results, baseline_label=BASELINE_LABEL)`, add it to `__all__`, and call it from `compare_models`. Behaviour must not change. Make T005 pass, and keep the whole of `pytest tests/validation` green.
- [X] T007 [P] Write knob tests in `tests/app/test_backtesting.py`:
  - `default_knobs()` equals the `backtest.yaml` values.
  - `BacktestKnobs` is hashable and frozen.
  - `validate_knobs` returns an issue with `field="cost_per_side"` for cost 0, −0.001 and `max_cost_per_side + step`.
  - It returns an issue with `field="dead_band"` for −0.01 and above `max_dead_band`.
  - It returns an issue with `field="signal_mode"`/`"fill"` for unknown strings.
  - It returns no issue for the defaults.
  - `to_settings(knobs)` returns a `BacktestSettings` with the four values replaced and `missing_forecast`, `risk_free_rate` and `min_days` unchanged.
  - `to_settings` of invalid knobs raises `UserFacingError` with `step="input"`.
- [X] T008 Implement `BacktestKnobs`, `default_knobs()`, `validate_knobs()` and `to_settings()` in `src/app/backtesting.py`, per data-model.md BacktestKnobs.signal_mode (choices from `src.strategy.settings.SIGNAL_MODES`), BacktestKnobs.dead_band, BacktestKnobs.fill (choices from `FILLS`) and BacktestKnobs.cost_per_side. The task-specific narrowing is a strictly positive cost (FR-007). Take the upper bounds from `AppSettings.backtest_ui`. Build the settings with `BacktestSettings.with_overrides` and return `ValidationIssue` from `src/app/service.py`. Make T007 pass.
- [X] T009 Extend `ScoredForecast` in `src/app/service.py` with the trailing optional field `comparison: ComparisonResult | None = None` (data-model.md ScoredForecast.comparison), and set it to `cmp` in `run_scored`. Add a test to `tests/app/test_service.py`: after `service.run(...)`, `result.scored.comparison.plan == result.scored.plan`, and its `results` hold the model and `BASELINE_LABEL`. Check that `tests/app/test_report.py` (positional construction) still passes.

**Checkpoint**: `pytest tests/app tests/validation` is green, and the page still works as in 006.

---

## Phase 3: User Story 1: see how the selected model's forecasts would have traded (P1) 🎯 MVP

**Goal**: a Backtest tab for the finished run. It shows the net, gross and buy-and-hold equity
curves, drawdown, exposure, the gross/net summary, the settings line and the downloads, with no
refit.

**Independent test**: run Kalman on BTC-USD with the quick split, open Backtest, and check that the
three curves start at 1 on the same day, that net ≤ gross, and that the table equals `run_backtest`
on the same forecasts and prices.

### Tests for US1

- [X] T010 [P] [US1] Write the `backtest_run` tests in `tests/app/test_backtesting.py`. Build a finished `RunResult` with `service.run(make_request(...), fetcher=fetcher, model_overrides=TINY)` and get the prices from `service.load_data`.
  - (a) The ledger and summary equal `run_backtest(result.scored.records["y_pred"], prices, asset, target, horizon, settings=to_settings(default_knobs()))`.
  - (b) `description.validation_scheme` equals `request.scheme` for both `quick_split` and `walk_forward`.
  - (c) `equity_net <= equity_gross + 1e-12` on every row, and `net_return == gross_return - cost` on every row (SC-002, per-day identity).
  - (d) The annualization factor is 365 for BTC-USD and 252 for EURUSD=X.
  - (e) No `fit` is called: patch the model class's `fit` to raise after the run.
  - (f) A run whose scored span is shorter than `min_days` raises `UserFacingError` with `step="backtest"`, and the message names min_days and "longer date range or the walk-forward scheme". Use a short date range, or patch `min_days` in the temp `backtest.yaml`.
- [X] T011 [P] [US1] Write the leakage and holdout tests in `tests/app/test_backtesting.py`. **Leakage**: multiply `prices` rows after a date D by a random factor (`close` and `open_raw`), and check that `backtest_run` ledger rows before D are unchanged in `position`, `gross_return` and `net_return` (constitution II). **Holdout**: prices from `service.load_data` never reach `holdout.cutoff`, even when `end` is past it. `backtest_run` is never given data past the cutoff (SC-007).
- [X] T012 [P] [US1] Write the US1 AppTest cases in `tests/app/test_streamlit_app.py`, following the existing `_page`/`_run` helpers:
  - Before any run, the Backtest tab shows the "Run a forecast first" info.
  - After a run, the tabs Forecast, Backtest and Compare models exist.
  - The Backtest tab has the charts with keys `bt_equity`, `bt_drawdown` and `bt_position`, the dataframe `bt_summary`, and the download buttons `dl_bt_csv` and `dl_bt_json`.
  - The Forecast tab still has the 006 keys (`scored_chart`, `metrics`, `dl_csv`).
  - A too-short run shows an error in the Backtest tab while the Forecast tab's `metrics` stays.
  - The `bt_equity` figure's three traces share the same first x value, and each one's first y is 1.0 (FR-003).
  - Changing the asset after a run shows "Results are for the previous selections" in the Backtest tab.

### Implementation for US1

- [X] T013 [US1] Implement `backtest_run(result, prices, knobs)` in `src/app/backtesting.py` per contracts/app_backtesting.md "Single-model backtest". Call `run_backtest` with `meta` (`model`, `validation_scheme=request.scheme`, `evaluation`, `fold_spec`), as research R2 describes. Map `BacktestError` to `UserFacingError("backtest", …)` with the fix hint. Export it in `__all__`. Make T010 and T011 pass.
- [X] T014 [US1] Add the rendering helpers to `src/app/streamlit_app.py`. Start with `anchored_equity(bt, prices)`: for each of `equity_net`, `equity_gross` and `bh_equity_net`, prepend a 1.0 point at the price row just before `description.start` (contracts/ui.md Backtest tab item 2). Then add `equity_chart(bt, prices)` on the anchored series, `drawdown_chart(bt, prices)` (drawdown = anchored equity / cummax − 1, for net and buy-and-hold) and `position_chart(bt)` (step line, y in [−1, 1]). Also add `summary_display(bt)`: measure rows, columns relabelled to Strategy net / Strategy gross / Buy-and-hold net / Buy-and-hold gross, NaN shown as "n/a". All helpers use Plotly, styled like `scored_chart`.
- [X] T015 [US1] Restructure `main()` in `src/app/streamlit_app.py` into `st.tabs(["Forecast", "Backtest", "Compare models"])`. The Forecast tab calls the existing `render_result` unchanged (FR-001). Add `render_backtest(result, prices, knobs)` per contracts/ui.md "Backtest tab": a header with the period, the three charts, the summary, the settings line `str(description)` plus the three day counts and notes, and the downloads using `ledger_csv`/`summary_json` with file stem `<forecast stem>_backtest`. When `req != state.current`, add the "Results are for the previous selections" caption. Cache in `state.backtests[(req, knobs)]`, storing either the `BacktestResult` or the `UserFacingError`, as data-model.md session state describes. Get prices from the cached `load_data(req.ticker, req.start, req.end)`. Until US3 lands, the knobs are `default_knobs()`. The Compare tab shows a placeholder info. Make T012 pass.

**Checkpoint**: US1 works on its own. This is the MVP.

---

## Phase 4: User Story 2: compare all models on one leaderboard (P2)

**Goal**: a Compare models tab. It forecasts the chosen models plus naive on shared folds,
backtests them on the same days, and shows a net/gross leaderboard with buy-and-hold, an overlay
chart, progress and Stop, partial-failure messages and downloads.

**Independent test**: compare GARCH and Kalman on BTC-USD, and check that the rows are garch,
kalman, naive and buy_and_hold over one period, and that sorting by net Sharpe orders them.

### Tests for US2

- [X] T016 [P] [US2] Write the comparison-request tests in `tests/app/test_backtesting.py`. Per data-model.md ComparisonRequest.models, the models are deduplicated and stored in registry order, and an alias ticker is normalised. `validate_comparison` reports `field="models"` for an empty tuple, `"naive"` and an unknown key, and passes the `RunRequest` checks through (for example `end <= start` gives `field="dates"`). `estimate_comparison` counts `n_fits = n_folds × (chosen models not reused + (0 if naive reused else 1))` (contracts/app_backtesting.md), checked both with and without a reusable run, lists `reused` when a matching stored run exists, and lists `slow` for rnn/lstm only.
- [X] T017 [P] [US2] Write the `run_comparison` tests in `tests/app/test_backtesting.py`, using `model_overrides=TINY`:
  - (a) GARCH + Kalman give `result.results` keys `{garch, kalman, BASELINE_LABEL}`, one shared `plan`, `failed == {}` and `result.table` equal to `comparison_table(result.results)`.
  - (b) The plan equals `service.plan_summary` for the same inputs and scheme.
  - (c) When `MODEL_OVERRIDES`/overrides make one model raise in `fit` (for example an invalid hyperparameter, or `monkeypatch` on the class's `fit`), the other model is present and `failed` names it with a message (FR-018).
  - (d) When the naive baseline raises, or every chosen model raises, the result is `UserFacingError(step="fit")` (ComparisonRun invariants in data-model.md).
  - (e) An `on_fold` that raises `KeyboardInterrupt` on the second call propagates, and nothing is returned (FR-017).
  - (f) `on_fold` totals equal `estimate_comparison().n_fits`.
  - (g) Reuse: given `runs={req: service.run(req)}` for kalman with identical inputs, a fit counter shows kalman is not refit, `reused == ("kalman",)`, and the kalman `records` equal the stored run's. With a different scheme, nothing is reused (FR-010a).
  - (h) With `holdout.mode: final_eval` in the temp config, the result is `UserFacingError(step="config")` from `ensure_dev_mode` (FR-023).
- [X] T018 [P] [US2] Write the leaderboard and export tests in `tests/app/test_backtesting.py`:
  - (a) The `leaderboard(run, prices, default_knobs())` table index is exactly the keys (chosen registry keys, `BASELINE_LABEL`, `buy_and_hold`), and `measure_view` and the CSV `display` column carry the display labels, the `*_net`/`*_gross` columns equal `backtest_comparison(run.result, prices)`, the forecast columns equal `run.result.table` (NaN for buy_and_hold), and the default order is `sharpe_net` descending with NaN last.
  - (b) Every row has the same `n_days`, and `period` matches (SC-005).
  - (c) For the naive `note`, the price target gives `NAIVE_NOTES["price"]` ("never trades") and log_return gives `NAIVE_NOTES["log_return"]` ("momentum"); buy_and_hold gives "benchmark" (FR-012a).
  - (d) `measure_view(lb, "gross")` shows only gross columns and is labelled.
  - (e) FR-021: for kalman, the leaderboard row equals the summary of `backtest_run` on the matching stored run with the same knobs.
  - (f) `leaderboard_csv` has one row per label, with `period_start`/`period_end`. `comparison_json` parses, has the keys `request, settings, period, rows, failed`, contains no NaN (`allow_nan=False`), and its `settings.cost_per_side` equals the knobs.
- [X] T019 [P] [US2] Write the US2 AppTest cases in `tests/app/test_streamlit_app.py`:
  - The Compare tab has the multiselect `cmp_models`, with all selectable models chosen by default.
  - The caption shows the fit estimate.
  - Selecting an empty set disables `cmp_run` with an error.
  - Pressing `cmp_run` with `[garch, kalman]` (quick split, TINY overrides via `service.MODEL_OVERRIDES`) shows `cmp_table` with 4 rows, `cmp_equity`, a header naming the asset, target, horizon, scheme, evaluation and period, the `cmp_basis` radio defaulting to net, and `dl_cmp_csv`/`dl_cmp_json`.
  - Changing the asset afterwards shows "Results are for the previous selections".
  - In `final_eval`, `cmp_run` is disabled.

### Implementation for US2

- [X] T020 [US2] Implement `ComparisonRequest`, `validate_comparison()`, `matching_run()` and `ComparisonEstimate`/`estimate_comparison()` in `src/app/backtesting.py`, per data-model.md ComparisonRequest.ticker, ComparisonRequest.start, ComparisonRequest.end, ComparisonRequest.target, ComparisonRequest.horizon, ComparisonRequest.scheme and ComparisonRequest.models. Reuse `service.validate_request` (on `matching_run(creq, models[0])`), `service.estimate_folds`, `registry.selectable()` and `AppSettings.slow_models`. Make T016 pass.
- [X] T021 [US2] Implement `ComparisonRun` and `run_comparison()` in `src/app/backtesting.py`, in the step order of contracts/app_backtesting.md "Comparison" and research R4/R5:
  - Build the plan with `service._fold_overrides`. Expose it as a public `service.fold_overrides` alias if a private import is unwanted.
  - Reuse runs only when `scored.plan == plan` and `scored.comparison` is set.
  - Fit naive first.
  - Wrap each model in `walk_forward(..., plan=plan, label=key)`, catching only `Exception`, and turn errors into messages with `to_user_error`.
  - Re-base `on_fold` progress across the fits actually run.
  - Record `UserWarning`s as notes, as `service.run` does.
  - Cite data-model.md ComparisonRun.result, ComparisonRun.failed, ComparisonRun.reused and ComparisonRun.notes, and enforce their invariants.

  Make T017 pass.
- [X] T022 [US2] Implement `Leaderboard`, `NAIVE_NOTES`, `leaderboard()`, `measure_view()`, `leaderboard_csv()` and `comparison_json()` in `src/app/backtesting.py`, per data-model.md Leaderboard.table, Leaderboard.backtests, Leaderboard.period, Leaderboard.knobs, Leaderboard.description and Leaderboard.failed, and research R6/R10. Use `backtest_comparison(run.result, prices, settings=to_settings(knobs))` and join the forecast metrics from `run.result.table`. Keep `Leaderboard.table` indexed by keys. Apply display labels only in `measure_view` and the CSV `display` column: `registry.get(key).label`, with naive as "Naive (baseline)" and buy-and-hold as "Buy-and-hold". Map `BacktestError` to `UserFacingError("backtest")`. Make T018 pass.
- [X] T023 [US2] Implement `render_compare(...)` in `src/app/streamlit_app.py`, per contracts/ui.md "Compare models tab":
  - The multiselect, the estimate caption and the slow-model warning.
  - The `cmp_run` button, disabled on issues, in `final_eval` or while running.
  - Running reuses 006's `running`/`stopped` flags: a progress bar with "fold d / t (label)", the `cmp_stop` button, and the result written to `state.comparisons[creq]` and `state.current_comparison` only after `run_comparison` returns. On stop, show "Comparison stopped — no results were saved."
  - The result view: the header (asset · target · h · scheme · evaluation "walk-forward" · common period and day count; constitution reporting rule), the `cmp_basis` radio, `st.dataframe(measure_view(...), key="cmp_table")`, the `cmp_equity` overlay (one `equity_net` line per label from `lb.backtests.results`, plus `bh_equity_net`), `st.warning` per failed model, the reuse caption, and the downloads `dl_cmp_csv`/`dl_cmp_json`.
  - Cache leaderboards in `state.leaderboards[(creq, knobs)]`.
  - Pass `runs=state.results` and `model_overrides=service.MODEL_OVERRIDES`.

  Make T019 pass.

**Checkpoint**: US1 and US2 both work on their own.

---

## Phase 5: User Story 3: try different trading rules on the same forecasts (P3)

**Goal**: one shared sidebar settings panel (signal mode, dead band, fill, cost > 0, Reset) that
recomputes both tabs from the stored forecasts.

**Independent test**: on a finished run, switch to long only. The backtest updates with no refit,
and no position is negative.

### Tests for US3

- [X] T024 [P] [US3] Write the knob-effect tests in `tests/app/test_backtesting.py` (US3 acceptance scenarios):
  - `long_only` gives `position >= 0` everywhere.
  - `fill="open_next"` gives `description.fill == "open_next"` with a different ledger.
  - Cost 0.001 → 0.005 leaves the gross summary column identical and lowers `total_return` net.
  - The leaderboard under the changed knobs still equals `backtest_run` for the reused model (FR-021).
  - A fit counter stays at zero across all knob changes.
- [X] T025 [P] [US3] Write the US3 AppTest cases in `tests/app/test_streamlit_app.py`:
  - The sidebar expander holds `bt_signal_mode`, `bt_dead_band`, `bt_fill`, `bt_cost` and `bt_reset`, with defaults from `backtest.yaml` in percent.
  - Setting `bt_cost` to 0.5 after a run changes the `bt_summary` net values and not the gross ones, with no new fit (count calls through a `service.MODEL_OVERRIDES`-compatible hook, or check that `state.results` is unchanged and no progress element appears).
  - Setting `bt_cost` to 0 shows an error and keeps the previous summary.
  - `bt_reset` restores the defaults.
  - The Compare tab's `cmp_table` reflects the same cost.

### Implementation for US3

- [X] T026 [US3] Add `render_backtest_settings(settings)` to `src/app/streamlit_app.py`, per contracts/ui.md "Sidebar: Backtest settings":
  - Number inputs are in percent, with bounds and steps from `AppSettings.backtest_ui` (data-model.md BacktestUiSettings.max_cost_per_side, BacktestUiSettings.cost_step, BacktestUiSettings.max_dead_band, BacktestUiSettings.dead_band_step), converted to fractions for `BacktestKnobs`.
  - `validate_knobs` errors show under each widget.
  - `state.knobs` is updated only when there are no issues (data-model.md session state `knobs`).
  - `bt_reset` has an `on_click` that writes the `default_knobs()` values to the four widget keys.
  - A caption shows the fixed missing-forecast policy and risk-free rate.

  Pass `state.knobs` to `render_backtest` and `render_compare` instead of `default_knobs()`. Make T024 and T025 pass.

**Checkpoint**: all three stories work.

---

## Phase 6: Polish & cross-cutting concerns

- [X] T027 [P] Update `CLAUDE.md`. Set roadmap row 008 to Done. In Architecture Conventions → App layer, add `src/app/backtesting.py` (knobs, `backtest_run`, `run_comparison` with per-model failure and reuse, `leaderboard`, exports), the tabs layout, the shared sidebar settings, and `configs/app.yaml → backtest_ui`. Add `comparison_table()` to the validation-layer line. Add `backtest_ui` to the `configs/` line of the directory structure.
- [X] T028 [P] Update `specs/006-streamlit-forecast-ui/contracts/ui.md` with a one-line pointer to the 008 additions (tabs and sidebar settings) so the contracts don't disagree.
- [X] T029 Run the full offline suite (`pytest`) and `pytest tests/app tests/validation tests/strategy`. Fix any failures. Confirm that no new numeric literal for costs, bounds or annualization appears in `src/app/` (`grep -n "0\.001\|365\|252" src/app/`).
- [ ] T030 Walk through the manual steps in `specs/008-ui-backtest-comparison/quickstart.md` with `streamlit run src/app/streamlit_app.py`, and check SC-001 (backtest < 5 s after a run) and SC-004 (a GARCH + Kalman walk-forward comparison on 5 years of BTC in ≤ 2 min). Record the timings in the PR description.
  - *Status (2026-12-01)*: offline timings on 5 years of synthetic BTC data: `backtest_run` 0.03 s (SC-001); GARCH + Kalman walk-forward comparison, 49 folds, 1.8 s (SC-004). The headless server boots (`/_stcore/health` ok). Still to do: the browser walkthrough on live Yahoo data.

---

## Dependencies & execution order

- **Setup (T001–T002)**: these have no dependencies.
- **Foundational (T003–T009)**: these need Setup. T004 needs T001, T006 needs T005, T008 needs T004 and T007, and T009 is independent of T003–T008. All of US1–US3 need this phase.
- **US1 (T010–T015)**: needs Foundational. T013 needs T010 and T011. T014 and T015 need T013. T015 needs T012.
- **US2 (T016–T023)**: needs Foundational (T006, T008 and T009 in particular). T020 → T021 → T022 → T023. T023 reuses the T015 tab skeleton, so in practice it comes after US1, but its service tasks T016–T022 don't depend on US1.
- **US3 (T024–T026)**: needs US1 (T015) and US2 (T023), because it wires the knobs into both tabs. T024 can be written once T013 and T022 exist.
- **Polish (T027–T030)**: comes after all stories.

Story order: US1 (MVP) → US2 → US3. US2's service work (T016–T022) can run in parallel with US1's
page work (T014–T015).

## Parallel examples

```text
# Foundational, after T001/T002:
T003 (test_settings)  ∥  T005 (test_compare)  ∥  T007 (knob tests)  ∥  T009 (ScoredForecast)

# US1 tests together:
T010 (backtest_run)  ∥  T011 (leakage/holdout)  ∥  T012 (AppTest)

# US2 tests together, and alongside US1 page work:
T016  ∥  T017  ∥  T018  ∥  T019      (all written before T020–T023)
T014/T015 (US1 page)  ∥  T020–T022 (US2 service)

# US3 tests:
T024  ∥  T025

# Polish:
T027  ∥  T028
```

The `[P]` tasks that touch `tests/app/test_backtesting.py` add separate test functions. If they are
done concurrently, merge by hand or serialize the edits.

## Implementation strategy

1. **MVP**: Phases 1–3 (T001–T015). Stop and validate US1 with its independent test and quickstart
   steps 1–2, then demo the Backtest tab.
2. **Increment 2**: Phase 4 (US2): the leaderboard, and quickstart steps 5–7.
3. **Increment 3**: Phase 5 (US3): the settings panel, and quickstart steps 3–4.
4. **Polish**: Phase 6, then the PR (written in English).

`main` stays runnable after every checkpoint: the Forecast tab never changes, and the new tabs are
additive.
