---

description: "Task list for feature 009: BTC analysis notebooks, frozen-model holdout run and final report"
---

# Tasks: BTC Analysis Notebooks, Frozen-Model Holdout Run and Final Report

**Input**: Design documents from `specs/009-btc-analysis-report/`

**Prerequisites**: plan.md, spec.md, research.md (R1–R12), data-model.md, contracts/ (analysis_api.md, config_schema.md, notebooks.md), quickstart.md

**Tests**: Included. Constitution VII requires a test module for every new `src/` module and
dedicated leakage tests, and spec FR-022/FR-023 ask for them explicitly. All tests run offline.
- **Config isolation.** The autouse `tmp_config_dir` fixture in `tests/conftest.py` copies
  `configs/` (including the new `analysis.yaml`) into `tmp_path`. Relative `outputs` paths
  therefore resolve under `tmp_path` and never touch the real `reports/` or `docs/`.
- **Data.** Market data comes from `FakeFetcher` with synthetic frames.
- **Neural nets.** RNN/LSTM appear only with tiny overrides.

**Organization**: grouped by user story (US1–US4 from spec.md). Each story is independently
testable.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: US1–US4

---

## Phase 1: Setup

**Purpose**: dependencies, configuration, directories, the package skeleton.

- [X] T001 Add `matplotlib`, `ipykernel`, `nbformat`, `nbclient` and `tabulate` with lower-bound pins to `requirements.txt` (research R8, R9, R7). Install them into `.venv`, and check that `import matplotlib; matplotlib.use("Agg")` works headless.
- [X] T002 [P] Create `configs/analysis.yaml` exactly as in contracts/config_schema.md, with the `report` and `quick` profiles and `outputs_root: data/processed/quick` on `quick`. Put a header comment citing spec 009 FR-002/FR-010.
- [X] T003 [P] Create the tracked output skeleton.
  - Add `reports/figures/.gitkeep`, `reports/tables/.gitkeep`, `reports/dev/.gitkeep`, `reports/manifests/.gitkeep`, `reports/holdout/.gitkeep` and `notebooks/.gitkeep`.
  - Confirm `.gitignore` does not ignore `reports/` or `notebooks/`, and that `data/processed/quick` is covered by the existing `/data/` rule (FR-009a).
- [X] T004 [P] Create the package skeleton.
  - Add `src/analysis/__init__.py` with a module docstring (spec 009; layer rule: imports `data`, `models.registry`, `validation`, `strategy`, never `app`) and an empty `__all__`.
  - Add `tests/analysis/__init__.py` and `tests/notebooks/__init__.py`.
- [X] T005 [P] Create `src/analysis/errors.py` with `AnalysisModeError(HoldoutViolationError)`, `ManifestError(RuntimeError)`, `ManifestMismatchError(ManifestError)` and `ReportError(RuntimeError)`, as in contracts/analysis_api.md "Errors".
  - `ManifestMismatchError` stores `.differences: list[str]` and lists them in its message.
  - `ReportError` stores `.missing: list[str]`.
  - Add `tests/analysis/test_errors.py` covering subclassing and messages.

---

## Phase 2: Foundational (blocking prerequisites)

**Purpose**: settings, guard, labels and artifact saving. Every story uses them.

**⚠️ CRITICAL**: no user-story work starts before this phase is done.

- [X] T006 Write `tests/analysis/conftest.py`.
  - `synthetic_btc(start, end, seed)`: a 7-day-calendar OHLCV frame from a GARCH-like return process using `tests/models/garch_sim.py`, so the EDA and diagnostics see ARCH effects.
  - A `FIXED_TODAY = date(2026, 10, 1)` constant, passed as `today=` to every `run_holdout` call in tests.
  - A fixture building a `FakeFetcher({"BTC-USD": frame})` spanning 2017-06-01 → `FIXED_TODAY`, i.e. across the cutoff and up to the injected "today", so no loader call ever needs data the fake source lacks.
  - A `tiny_analysis(tmp_config_dir, **overrides)` helper that rewrites `analysis.yaml` in the temp config with a small grid and late start dates. Default: `garch` and `kalman`, `log_return`, h=1, `comparison_start` about 500 rows before the cutoff.
  - A `set_mode(tmp_config_dir, mode)` helper that edits `data.yaml → holdout.mode`.
  - The `TINY` RNN/LSTM override dict (copy the values used in `tests/app/conftest.py`).
- [X] T007 Write `tests/analysis/test_settings.py`.
  - The default `report` profile parses, and its grid expands to exactly the 16 FR-010 cells.
  - The `quick` profile re-roots every output under `data/processed/quick` while `report_template` stays at `docs/report/final_report.template.md`.
  - `ConfigError` names `analysis.yaml` and the dotted key for each of: unknown key, `naive` in a grid, horizon 7, duplicate cell after expansion, decreasing `ljung_box_lags`, alpha ≥ 0.5, `comparison_start < eda_start`, `comparison_start ≥ cutoff`, an `adf_regression` value outside `c|ct|n`, `diagnostics.target` outside `price|log_return`, `diagnostics.horizon` outside {1, 5, 10}, and `outputs_root` set on a profile that also overrides `outputs`.
  - The default `diagnostics` block parses to `diagnostics_target == "log_return"` and `diagnostics_horizon == 1`, and `report` has `outputs_root is None`.
- [X] T008 Implement `src/analysis/settings.py`.
  - Dataclasses per `data-model.md` AnalysisSettings, GridCell and OutputPaths. Every constrained field cites its rule there: `AnalysisSettings.profile`, `.asset`, `.price_source`, `.alpha`, `.ljung_box_lags`, `.arch_lm_lags`, `.acf_max_lag`, `.rolling_vol_window`, `.adf_regression`, `.eda_start`, `.comparison_start`, `.grid`, `.diagnostics_target`, `.diagnostics_horizon`, `.outputs_root`; `GridCell.model`, `GridCell.target`, `GridCell.horizon`; `OutputPaths.*`.
  - `load_analysis_settings(profile="report", config_dir=None)` resolves the config dir the same way as `src/config.py` and reads the cutoff from `load_config().data.holdout`.
  - `dev_end` and `dev_end_exclusive` are properties, not stored values.
  - Follow the validation style of `src/strategy/settings.py`. Make T007 pass.
- [X] T009 [P] Write `tests/analysis/test_guard.py`. In dev mode, `require_dev_mode()` returns None. In `final_eval`, it raises `AnalysisModeError` whose message contains `holdout.mode: dev` and `configs/data.yaml`. It takes no arguments: inspect its signature and assert no parameters.
- [X] T010 [P] Implement `src/analysis/guard.py::require_dev_mode()` per research R4 and contracts/analysis_api.md "Guard". It reads the mode only via `load_config()`. Make T009 pass.
- [X] T011 [P] Write `tests/analysis/test_labels.py`. `RunLabel.render()` produces one line containing asset, `start..end`, target, `h=<n>`, scheme, source and costs. `costs=None` renders "no trading", and descriptive tables omit target and horizon. Every allowed `source` value is accepted; any other value raises `ValueError`.
- [X] T012 [P] Implement `src/analysis/labels.py` with `RunLabel` and `render()` per `data-model.md` TableArtifact / FigureArtifact → `RunLabel.source`, which must be one of the four values listed there (FR-008), and `data-model.md` TableArtifact / FigureArtifact → `RunLabel.costs`, which is nullable (`None` renders "no trading"). Add the helpers `RunLabel.from_description(RunDescription, costs=...)` and `costs_text(BacktestSettings)`, e.g. "0.1% per side, gross and net". Make T011 pass.
- [X] T013 [P] Write `tests/analysis/test_artifacts.py`.
  - `save_table` writes `<tables>/<name>.csv` and `<name>.md`; the `.md` starts with the rendered label line followed by a Markdown table.
  - `save_figure` writes a non-empty PNG under `<figures>`.
  - A name outside `^[a-z0-9_]+$` raises `ValueError`.
  - Saving the same name twice overwrites the file.
  - NaN cells render as an empty cell in Markdown and as an empty field in CSV.
- [X] T014 [P] Implement `src/analysis/artifacts.py` (`save_table`, `save_figure`) per contracts/analysis_api.md and research R7.
  - CSV uses `float_format="%.10g"` and ISO dates.
  - Markdown via `DataFrame.to_markdown(floatfmt=".4g")`.
  - PNG at 150 dpi with the `Agg` backend; close the figure after saving.
  - Directories are created as needed.
  - Make T013 pass.

**Checkpoint**: settings, guard, labels and artifacts are ready. `pytest tests/analysis` is green.

---

## Phase 3: User Story 1 - Understand Bitcoin's statistical behaviour (Priority: P1) 🎯 MVP

**Goal**: EDA statistics, tests and figures on BTC-USD development data, shown by notebook 01 and
saved for the report.

**Independent Test**: run `notebooks/01_btc_eda.ipynb` in dev mode. It completes, every table and
figure ends before the cutoff, and each value equals what the `src/analysis` function returns
(spec US1).

### Tests for User Story 1

- [X] T015 [P] [US1] Write `tests/analysis/test_stats.py`, fast tests only.
  - Each test function returns a `TestResult` with the fields of data-model.md TestResult, and `reject == (p_value < alpha)`. Force `p == alpha` with a monkeypatched library call and assert "not rejected".
  - Verdict strings follow research R1: ADF reject → "stationary", KPSS reject → "non-stationary", Ljung-Box reject → "autocorrelated", ARCH-LM reject → "ARCH effects", JB reject → "non-normal".
  - KPSS sets `p_value_bounded` and no `InterpolationWarning` escapes. Use `pytest.warns` with `None` / the `recwarn` check.
  - Ten observations → `verdict == "not defined"` and `note` is set, with no exception.
  - NaNs are dropped and counted in `params["n_dropped"]`.
  - `return_summary` uses an annualization of 365 for BTC-USD and 252 for EURUSD=X, read from config.
  - `stationarity_table` has one row per (series, test) plus the combined reading.
  - Fast 20-rep verdict checks on white noise, random walk and GARCH with loose bounds (≥ 80 %).
- [X] T016 [P] [US1] Write `tests/analysis/test_eda.py`.
  - `load_eda_series` returns `close` and `log_return`, with the last index `< cutoff` and the first index ≥ `eda_start`. `n_corrected` is reported.
  - `eda_report` returns the keys `summary`, `stationarity`, `ljung_box` and `arch_lm`, each a non-empty DataFrame.
  - On the synthetic GARCH-like series, squared-return Ljung-Box rejects.
  - `rolling_volatility` is annualized with the calendar factor, and its first `window − 1` values are NaN.
  - Offline failure (spec edge case "Data unavailable offline"): a fetcher that raises a network error for a range missing from the cache makes `load_eda_series` raise an error whose message names the ticker and the missing date range.
- [X] T017 [P] [US1] Write `tests/analysis/test_leakage.py` (EDA part).
  - With `holdout.mode: final_eval`, `load_eda_series` raises `AnalysisModeError` and `FakeFetcher.calls == []`.
  - In dev mode, perturb every post-cutoff row of the fake source (×1.5) and assert `eda_report` outputs are identical (FR-007, SC-002, constitution VII).
- [X] T018 [P] [US1] Write `tests/analysis/test_figures.py` (EDA part). `price_chart`, `returns_chart`, `histogram_qq`, `acf_pacf_chart` and `rolling_vol_chart` each return a `matplotlib.figure.Figure` with the expected number of axes (price 2, hist/QQ 2, ACF/PACF 2) and a title containing the asset and date range.

### Implementation for User Story 1

- [X] T019 [US1] Implement `src/analysis/stats.py`.
  - Contents: `TestResult`, `ReturnSummary`, `return_summary`, `adf_test`, `kpss_test`, `stationarity_table`, `ljung_box`, `arch_lm`, `jarque_bera`, `acf_pacf` and `tests_frame`.
  - Follow contracts/analysis_api.md "Statistics" and research R1, with fields per `data-model.md` TestResult (`TestResult.test` is one of the six listed values, `TestResult.lag` is nullable — `None` for JB and KPSS-auto when no lag applies, `TestResult.params` carries `n_dropped`, `TestResult.reject`, `TestResult.verdict`, `TestResult.p_value_bounded`, `TestResult.note`) and `data-model.md` ReturnSummary (`ReturnSummary.ann_vol`, `ReturnSummary.annualization`).
  - Use `annualization_factor()` from `src/strategy/settings.py`.
  - Make T015 pass.
- [X] T020 [US1] Implement `src/analysis/eda.py` (`EdaData`, `load_eda_series`, `rolling_volatility`, `eda_report`) per contracts/analysis_api.md "EDA".
  - Call `require_dev_mode()` first.
  - Load with `load_series(asset, eda_start, cutoff, price_source=..., fetcher=...)`, take `n_corrected` from the cleaning report, and assert the last date is `< cutoff`.
  - Ljung-Box runs on returns and on demeaned squared returns.
  - Make T016 and T017 pass.
- [X] T021 [US1] Implement the EDA figures in `src/analysis/figures.py` (`price_chart`, `returns_chart`, `histogram_qq` with a normal overlay, `acf_pacf_chart` using statsmodels `plot_acf`/`plot_pacf` on given axes, and `rolling_vol_chart`). Every title carries asset and range. Use the `Agg` backend; no `plt.show`. Make T018 pass.
- [X] T022 [US1] Re-export the US1 public names (stats, eda, figures, artifacts, labels, settings, guard) from `src/analysis/__init__.py` `__all__`.
- [X] T023 [US1] Create `notebooks/01_btc_eda.ipynb` per contracts/notebooks.md.
  - Cells, in order: a parameters cell (`PROFILE = "report"`); imports from `src.analysis` plus `pandas`/`IPython.display`; markdown context (asset, range, price source, n obs, corrected bars).
  - Then one section each for price, returns, summary, histogram/QQ, stationarity, ACF/PACF, Ljung-Box, ARCH-LM and rolling volatility. Each section is a call → `display` → `save_table`/`save_figure`, using the names in contracts/notebooks.md "Expected figures and tables" (`eda_*`).
  - End with a markdown interpretation tying findings to model choices. Keep it qualitative here; the numbers live in the saved tables.
  - No `def`, `class` or `lambda`.

**Checkpoint**: US1 complete. `pytest tests/analysis -k "stats or eda or leakage or figures"` is green, and notebook 01 runs on cached data.

---

## Phase 4: User Story 2 - Compare models on development data and freeze (Priority: P2)

**Goal**: failure-tolerant walk-forward grid with forecast and backtest leaderboards, in-sample
GARCH/Kalman diagnostics, saved results, and a fingerprinted frozen manifest.

**Independent Test**: run notebook 02 in dev mode on a short range. Every grid cell appears or is
listed as failed, no date reaches the cutoff, and `freeze()` writes a manifest that reads back and
diffs clean (spec US2).

### Tests for User Story 2

- [X] T024 [P] [US2] Write `tests/analysis/test_diagnostics.py`.
  - `garch_diagnostics` computes `std_resid == (r − mu)/sigma` on the training index from `fitted_`, and Ljung-Box on squared standardized residuals is not rejected on simulated GARCH data.
  - `fit_for_diagnostics` returns two GARCH diagnostics with `init_variance_mode` `unconditional` and `guideline` and different `init_variance`, plus one Kalman diagnostic whose innovations equal `model.standardized_innovations()`.
  - All carry `in_sample=True`.
  - The models are built with `settings.diagnostics_target` and `settings.diagnostics_horizon`: change `diagnostics.horizon` to 5 in the temp `analysis.yaml` and assert the built models have `horizon == 5`.
  - With `final_eval`, it raises `AnalysisModeError` with zero fetcher calls.
- [X] T025 [P] [US2] Write `tests/analysis/test_comparison.py`.
  - `run_grid` on the tiny grid yields one `GridGroup` per (target, horizon), with the naive label in every `comparison.results`.
  - Parity: records and aggregates equal a direct `walk_forward` on the same `FoldPlan`.
  - Failure capture: monkeypatch `KalmanForecaster.fit` to raise. `failed[("kalman", target, h)]` holds the message, and GARCH and naive are still present (FR-011).
  - A group whose backtest raises `BacktestError` gets `backtest=None` with its reason kept.
  - `save_grid` then `load_grid` round-trips tables, records, failures and `settings_fingerprint`, and `backtest()` on the reloaded results equals the original.
  - `forecast_leaderboard` has one row per (model, target, horizon), naive included. `backtest_leaderboard("net")` and `("gross")` include buy-and-hold.
  - For a log-return cell, MAPE is shown as NaN ("not defined") rather than an extreme number, matching the existing `mape()` contract (spec edge case "Statistic undefined").
  - One TINY-override RNN cell runs.
- [X] T026 [P] [US2] Extend `tests/analysis/test_leakage.py` (comparison part).
  - With `final_eval`, `run_grid` and `freeze` raise `AnalysisModeError` before any fetcher call.
  - In dev mode, every record index in the grid is `< cutoff`, and perturbing post-cutoff source rows leaves `forecast_leaderboard` unchanged.
- [X] T027 [P] [US2] Write `tests/analysis/test_manifest.py`.
  - `fingerprint` is stable across dict key order and float formatting, and changes when any model hyperparameter, `backtest.cost_per_side`, `validation.test_size`, the seed, `comparison_start` or `price_source` changes.
  - `created_at` and `code_version` do not affect it.
  - `freeze` writes `manifest-<fp12>.json` and `ACTIVE`. A second identical `freeze` writes no new file. A changed setting writes a second file and moves `ACTIVE`, and the old file is byte-identical (FR-014).
  - `list_manifests` returns oldest first.
  - `active_manifest` raises `ManifestError` with no `ACTIVE` and when `ACTIVE` points to a missing file.
  - `diff_manifest` returns `[]` on a match and dotted paths such as `backtest.cost_per_side` and `models[garch/log_return/1].hyperparams.init_variance` on drift.
  - The naive baseline is in `settings.models` for every (target, horizon), and `settings.models` is sorted.
  - `prior_holdout_runs` is 0 when `runs.jsonl` is absent and equals the number of completed records (any fingerprint) otherwise, and it does not affect the fingerprint.
  - `code_version` falls back to `"unknown"` when git fails (monkeypatch `subprocess.run`).
- [X] T028 [P] [US2] Extend `tests/analysis/test_figures.py` (dev part). `forecast_chart` plots actual vs `y_pred` (and interval bands when `lower`/`upper` exist). `equity_chart` plots three lines labelled net, gross and buy-and-hold. Titles carry the model, target, horizon and evaluation.

### Implementation for User Story 2

- [X] T029 [US2] Implement `src/analysis/diagnostics.py` (`GarchDiagnostics`, `KalmanDiagnostics`, `garch_diagnostics`, `kalman_diagnostics`, `fit_for_diagnostics`) per research R2 and contracts/analysis_api.md "Model diagnostics".
  - Fields follow `data-model.md` Diagnostics (`GarchDiagnostics.init_variance_mode`, `GarchDiagnostics.params`, `GarchDiagnostics.std_resid`, `GarchDiagnostics.tests`, `GarchDiagnostics.in_sample` always `True`; `KalmanDiagnostics.innovations`, `KalmanDiagnostics.tests`, `KalmanDiagnostics.in_sample` always `True`).
  - Build models via `registry.build(key, settings.diagnostics_target, settings.diagnostics_horizon, init_variance=...)` — `data-model.md` AnalysisSettings.diagnostics_target / AnalysisSettings.diagnostics_horizon. No target or horizon literal in code (constitution V).
  - Do not modify `src/models/`. Guard first.
  - Make T024 pass.
- [X] T030 [US2] Implement `src/analysis/comparison.py` (`GridGroup`, `GridRun`, `run_grid`) per research R3 and contracts/analysis_api.md "Development comparison", with fields per `data-model.md` GridRun (`GridRun.cells`, `GridRun.failed`, `GridRun.settings_fingerprint`) and GridGroup (`GridGroup.backtest` is nullable: `None` when `backtest_comparison` raises, with the reason stored on the group).
  - Guard first, then a single `load_series` over `[comparison_start, cutoff)`.
  - For each (target, horizon), build one plan via `make_folds(df.index, make_fold_spec(h))` and run `walk_forward(..., plan=plan, on_fold=...)` per model inside `try/except Exception`. Always add `NaiveForecaster`.
  - Build `ComparisonResult(table=comparison_table(results), ...)`, then `backtest_comparison(..., prices=df)` inside `try/except BacktestError`.
  - Pass the seed through the existing runner; do not call `set_seed` separately.
- [X] T031 [US2] Add `save_grid`, `load_grid`, `forecast_leaderboard` and `backtest_leaderboard` to `src/analysis/comparison.py` per data-model.md GridRun persistence and research R7.
  - Layout: `grid.json`, `records/<label>_<target>_h<h>.csv`, `backtest/<label>_<target>_h<h>.csv`.
  - `RunDescription` and `FoldPlan` are rebuilt from the JSON so `backtest()` works on reloaded results.
  - Make T025 and T026 pass.
- [X] T032 [US2] Implement `src/analysis/manifest.py` (`FrozenManifest`, `current_settings`, `fingerprint`, `freeze`, `active_manifest`, `list_manifests`, `diff_manifest`) per research R5 and contracts/analysis_api.md "Freeze", with fields per `data-model.md` FrozenManifest.
  - Only the `settings.*` fields go into `FrozenManifest.fingerprint`; `FrozenManifest.created_at`, `FrozenManifest.code_version`, `FrozenManifest.grid_source` and `FrozenManifest.prior_holdout_runs` stay outside it.
  - `FrozenManifest.settings.models` is sorted by (key, target, horizon) and includes the naive baseline for every (target, horizon).
  - `FrozenManifest.prior_holdout_runs` counts completed records in `<outputs.holdout>/runs.jsonl` at freeze time (read the file directly; do not import `holdout.py`, to avoid a cycle).
  - Model hyperparameters come from `registry.model_config(key)`, and `GridRun.settings_fingerprint` uses the same `current_settings` and `fingerprint`.
  - `freeze` guards first and reads no market data.
  - Make T027 pass.
- [X] T033 [US2] Add `forecast_chart` and `equity_chart` to `src/analysis/figures.py`. Make T028 pass. Re-export the US2 names from `src/analysis/__init__.py`.
- [X] T034 [US2] Create `notebooks/02_model_comparison.ipynb` per contracts/notebooks.md.
  - Parameters: `PROFILE = "report"`, `RUN_GRID = True`.
  - Grid: when `RUN_GRID` is true, `run_grid` (with a text progress callback from `src.analysis`, not a notebook-defined function; add `progress_printer()` to `comparison.py` if needed) then `save_grid`; otherwise `load_grid`.
  - Tables: display and save `dev_forecast_leaderboard`, `dev_backtest_net`, `dev_backtest_gross` and `dev_failures`. Each label carries asset, range, target, horizon, scheme, "walk-forward" and costs (FR-008).
  - Diagnostics: `fit_for_diagnostics`, then save `dev_garch_params` (both `init_variance` modes side by side), `dev_garch_diagnostics` and `dev_kalman_diagnostics`, labelled "in-sample diagnostics".
  - Figures: forecast and equity figures for h=1 per contracts/notebooks.md names.
  - Final cell: `freeze(settings, grid_source=...)`, then display the fingerprint and the `ACTIVE` path.

**Checkpoint**: US2 complete. Comparison, diagnostics and freeze are tested, and notebook 02 runs on the quick profile.

---

## Phase 5: User Story 3 - Run the frozen models once on the locked holdout (Priority: P3)

**Goal**: `run_holdout()` with ordered guards, single completed run per manifest, reload, forced
re-run, tracked run records, and results next to walk-forward.

**Independent Test**: with fixture data in a temp config, freeze, switch to `final_eval`, run.
Results cover only dates ≥ cutoff, the run is recorded, and every refusal case reads no data
(spec US3).

### Tests for User Story 3

- [X] T035 [P] [US3] Write `tests/analysis/test_holdout.py`. In each refusal case, assert the `FakeFetcher` has zero calls and no `runs.jsonl` line is written.
  - Refuses in dev mode with `HoldoutModeError` (FR-015).
  - In `final_eval` with no manifest → `ManifestError`.
  - After changing `backtest.cost_per_side` post-freeze → `ManifestMismatchError` whose `.differences` contains `backtest.cost_per_side` (FR-016).
  - A matching run scores every manifest model, naive included, with record dates all ≥ cutoff and `description.evaluation == "final_holdout"`. `runs.jsonl` has a `started` and a `completed` line with the fields of data-model.md HoldoutRunRecord, and results are saved under `<holdout>/<fp12>/run-001/`.
  - A second call returns `reloaded=True`, makes zero fetcher calls and adds no line (FR-018a).
  - `force=True` re-runs, writes `run-002` with `forced: true`, gives `n_completed_runs == 2`, and the `HoldoutReuseWarning` is captured, not raised to the caller.
  - First run of a second manifest (freeze again with a changed setting after a completed run of the first): `forced` is `false` even though `final_evaluation` emits `HoldoutReuseWarning`; the new manifest has `prior_holdout_runs == 1`, and `HoldoutOutcome.total_completed_runs == 2`.
  - Every call passes `today=FIXED_TODAY`; the recorded `end_exclusive` equals it, and no record date is ≥ it.
  - Simulated crash (monkeypatch `_save_results` to raise after the `started` line; a `final_evaluation` failure is a per-model failure, not a crash): a later call is not a reload and runs again as `run-002`, while `holdout_runs()` reports the first run as incomplete.
  - One model failing is recorded in `failed` while the others complete.
  - `HoldoutOutcome.comparison` joins `_wf` and `_holdout` columns from the saved dev grid when its `settings_fingerprint` equals the manifest fingerprint (FR-019). When no dev grid exists, or a grid saved with different settings exists (e.g. run before changing a hyperparameter), the `_wf` columns are NaN and `comparison_note` explains why.
  - A horizon-10 cell on a short holdout reports `n_scored` correctly and does not fail the run.
- [X] T036 [P] [US3] Extend `tests/analysis/test_leakage.py` (holdout part). `run_holdout` never edits `configs/data.yaml`: compare the file bytes before and after a run. Also grep `src/analysis/` source for writes to `data.yaml` and assert none exist.
- [X] T037 [P] [US3] Extend `tests/analysis/test_figures.py` (holdout part). `holdout_vs_wf_chart` returns a Figure with one bar group per model for the chosen metric.

### Implementation for User Story 3

- [X] T038 [US3] Implement the run-record helpers in `src/analysis/holdout.py` (`HoldoutRunRecord`, `holdout_runs`, append and next-run-id helpers) per `data-model.md` HoldoutRunRecord.
  - `HoldoutRunRecord.status` is `started` or `completed`, and a run counts as completed only when it has a `completed` line.
  - `HoldoutRunRecord.run_id` follows `<fp12>/run-<NNN>`.
  - `HoldoutRunRecord.forced` is set when an earlier completed run with the same `HoldoutRunRecord.fingerprint` exists (derived from `runs.jsonl` only, never from `HoldoutReuseWarning`).
  - `HoldoutRunRecord.fingerprint` is the full 64-hex fingerprint.
  - `HoldoutRunRecord.holdout_start`, `HoldoutRunRecord.holdout_end`, `HoldoutRunRecord.n_scored`, `HoldoutRunRecord.failed` and `HoldoutRunRecord.results_dir` appear only on `completed` lines.
  - Write JSON Lines to `<outputs.holdout>/runs.jsonl`.
- [X] T039 [US3] Implement `run_holdout`, `load_holdout` and `HoldoutOutcome` in `src/analysis/holdout.py` per research R6 and contracts/analysis_api.md "Holdout", with fields per `data-model.md` HoldoutOutcome (`HoldoutOutcome.reloaded`, `HoldoutOutcome.forced`, `HoldoutOutcome.n_completed_runs`, `HoldoutOutcome.total_completed_runs`, `HoldoutOutcome.comparison`, `HoldoutOutcome.comparison_note`).
  - Checks run in the contract's exact order.
  - `end_exclusive` = the `today` argument, defaulting to UTC today.
  - Capture `HoldoutReuseWarning` with `warnings.catch_warnings`; it never sets `forced`.
  - Join the walk-forward metrics only when the saved grid's `settings_fingerprint` equals the manifest fingerprint; otherwise leave `_wf` NaN and set `comparison_note`.
  - Models are built with `registry.build(key, target, horizon, **hyperparams)` from the manifest, then go through `final_evaluation(..., price_source=manifest price_source, fetcher=...)`.
  - Prices come from one `load_series` call, then `backtest(result, prices)` per model.
  - Persist `summary.json`, `records/*.csv` and `backtest/*.csv`, and write the `completed` line last.
  - The walk-forward join reads the saved dev grid via `load_grid`.
  - Make T035 and T036 pass.
- [X] T040 [US3] Add `holdout_vs_wf_chart` to `src/analysis/figures.py`. Make T037 pass. Re-export the US3 names from `src/analysis/__init__.py`.
- [X] T041 [US3] Create `notebooks/03_holdout_evaluation.ipynb` per contracts/notebooks.md.
  - Parameters: `PROFILE = "report"`, `FORCE = False`, `TODAY = None`.
  - Run `run_holdout(settings, force=FORCE, today=TODAY)` and show whether the results were reloaded or freshly run, with the run count, forced flag, total runs across manifests, `comparison_note` when set, and the "frozen after the holdout had been seen" warning when it applies.
  - Save `holdout_forecast_metrics`, `holdout_vs_walk_forward` and `holdout_backtest`, labelled "final holdout" with costs.
  - Save the holdout forecast and equity figures.
  - Render the report: call `render_report` once US4 exists; until then leave the cell as a markdown TODO.
  - Last markdown cell: a reminder to set `holdout.mode: dev` again.

**Checkpoint**: US3 complete. Every holdout guard is tested, and notebook 03 runs in a temp `final_eval` config.

---

## Phase 6: User Story 4 - Read a self-contained final report (Priority: P4)

**Goal**: hand-written report template plus a renderer that embeds generated tables and verifies
figures, producing `docs/final_report.md`.

**Independent Test**: `python -m src.analysis.report` renders without missing items; every table
in the output carries its label line; every image link resolves (spec US4).

### Tests for User Story 4

- [X] T042 [P] [US4] Write `tests/analysis/test_report.py`, using a small template written to `tmp_path`.
  - `<!-- table:x -->` is replaced by `<tables>/x.md` content, label line included.
  - `<!-- holdout:meta -->` is replaced by the fingerprint, its completed-run count and forced flag, and the total completed runs across all manifests, read from `runs.jsonl` and the active manifest. When the active manifest has `prior_holdout_runs > 0`, the block contains the warning "frozen after the holdout had been seen".
  - One missing table plus one missing image → a single `ReportError` whose `.missing` lists both.
  - The output is written to `outputs.report_out`.
  - The CLI `python -m src.analysis.report --profile quick` exits 0 on success and 1 with the missing list on failure (run via `subprocess` with `INFO7374_CONFIG_DIR` set).
  - A template check parses `docs/report/final_report.template.md` and asserts that every `table:` marker name and image name it uses is listed in contracts/notebooks.md "Expected figures and tables". Embed the allowed-name list in the test.

### Implementation for User Story 4

- [X] T043 [US4] Implement `src/analysis/report.py` (`render_report` plus a `__main__` CLI with `--profile`) per research R10 and contracts/analysis_api.md "Report". Image paths resolve relative to the output file's directory. Make T042 pass. Re-export `render_report`.
- [X] T044 [US4] Write `docs/report/final_report.template.md` with the sections of spec US4 / FR-020.
  - **Goal and data**: asset universe, the yfinance conventions, end-exclusive dates, log returns, the holdout cutoff 2026-06-01.
  - **BTC EDA**: `eda_*` markers and images.
  - **Models**: equations as in CLAUDE.md "Model specifications", plus the GARCH `ω/(1−α−β)` vs `ω/(1−α)` discussion with the `dev_garch_params` marker, the GARCH drift-line price path, RNN/LSTM predicting returns for the price target against the naive baseline, and filtered-only Kalman states.
  - **Validation and backtest rules**: purged walk-forward, the locked holdout, t → t+1 trading, 0.1% per side, annualization by calendar.
  - **Development results**: `dev_*` markers.
  - **Holdout results**: `<!-- holdout:meta -->` and `holdout_*` markers, plus a "beats naive / buy-and-hold after costs?" discussion placeholder to fill after the real run.
  - **Limitations and extensions.**
  - **Reproduction**: the exact commands, notebook order, both mode switches, seed and config files.
  - Write no hand-typed metrics.
- [X] T045 [US4] Replace the TODO cell in `notebooks/03_holdout_evaluation.ipynb` with a `render_report(settings)` call that displays the output path.

**Checkpoint**: US4 complete. The report renders from saved artifacts.

---

## Phase 7: Polish & cross-cutting concerns

- [X] T046 [P] Write `tests/notebooks/test_static.py` (fast) per research R9 and contracts/notebooks.md "Cell rules".
  - For each of the three notebooks, parse with `nbformat` and assert:
    - the first code cell only assigns the documented parameters;
    - the imports come from `src.`, `pandas`, `matplotlib.pyplot` or `IPython.display` only;
    - no code cell contains `def `, `class ` or `lambda` (checked via `ast`, not substring);
    - every `save_table`/`save_figure` name is in the allowed list.
  - Also assert the notebooks exist in run order.
- [X] T047 Write `tests/notebooks/test_execute.py` (marked `slow`) per research R9.
  - Build a temp config dir with the `quick` profile and outputs under `tmp_path`.
  - Pre-seed its cache by calling `load_series("BTC-USD", ..., fetcher=FakeFetcher(synthetic_btc(...)))` over the quick ranges, and in a second temp config (`final_eval`) over a range past the cutoff.
  - Execute notebook 01 and 02 (with `RUN_GRID=True`) in the dev config, then 03 in the `final_eval` config, using `nbclient` with `INFO7374_CONFIG_DIR` in the kernel env and `PROFILE` overridden to `"quick"` by editing the parameters cell in memory.
  - Notebook 03 must use a fixed "today": add a `TODAY = None` parameter to its parameters cell (passed as `run_holdout(..., today=TODAY)`; `None` means UTC today), override it to `FIXED_TODAY` in memory, and seed the `final_eval` cache with synthetic data up to `FIXED_TODAY` so no range is missing.
  - Assert no cell errors, and that output files exist under `tmp_path` and none under the repo's `reports/`.
  - The test is marked `slow` only, never `network`. To prove the kernel never fetched, record the cache files' modification times and contents after seeding, and assert they are unchanged after execution; set `HTTP_PROXY`/`HTTPS_PROXY` to an unroutable address in the kernel env, so an accidental download fails loudly instead of succeeding.
- [X] T048 [P] Add the slow 200-rep verdict-rate tests to `tests/analysis/test_stats.py` (`@pytest.mark.slow`) with the power ≥ 95 % and size ≥ 90 % bounds of research R12 / SC-003, seeded.
- [X] T054 [P] Write `tests/analysis/test_reproducibility.py` (marked `slow`) for SC-007.
  - Run `run_grid` twice on the `tiny_analysis` grid (GARCH, Kalman, plus one TINY-override RNN cell) with the same temp config and fake source.
  - Assert the GARCH, Kalman and naive records and aggregates are identical (`pd.testing.assert_frame_equal` with `check_exact=True`), and the RNN aggregates are equal within `rtol=1e-6`.
  - Also assert `save_grid` → `load_grid` → `forecast_leaderboard` gives the same table as the in-memory run.
  - (Numbered T054 because it was added after analysis; run it together with T048, before T050.)
- [X] T049 [P] Update `CLAUDE.md`.
  - Set roadmap row 009 to Done.
  - Add `configs/analysis.yaml` to the directory-structure comment, and add `reports/` and `notebooks/` entries.
  - Add an "Analysis layer" bullet under Architecture Conventions: the `src/analysis/` API, the dev guard, the frozen manifest fingerprint, the one-completed-holdout-run rule with `force`, tracked `reports/`, and `render_report`.
  - Add `pytest tests/analysis` and `python -m src.analysis.report` to Common Commands.
- [X] T050 Run `pytest` (fast suite), `pytest tests/analysis tests/notebooks` and `pytest -m slow tests/analysis tests/notebooks`. Fix failures until all pass. Confirm that `pytest -m "not network"` is green, as the constitution's merge gate requires.
- [X] T051 Author run, development (quickstart §3). With `holdout.mode: dev`, execute notebooks 01 and 02 on the `report` profile (`RUN_GRID=True`; long run, background is fine).
  - Check the expected verdicts in `reports/tables/eda_stationarity.md`.
  - Check the 16 cells (or listed failures) in `dev_forecast_leaderboard.md`.
  - Check that all last dates are ≤ 2026-05-31 and that `reports/manifests/ACTIVE` exists.
- [X] T052 Author run, holdout (quickstart §4).
  - Set `holdout.mode: final_eval` in `configs/data.yaml` and execute notebook 03 with `FORCE=False`. Verify one `started` plus one `completed` line in `reports/holdout/runs.jsonl`, and that a re-run reloads.
  - Fill the holdout discussion and limitations prose in `docs/report/final_report.template.md` from the generated tables, citing them and not retyping the numbers. Re-render `docs/final_report.md`.
  - Set `holdout.mode: dev` again and confirm `streamlit run src/app/streamlit_app.py` starts.
- [ ] T053 Review `docs/final_report.md` against SC-006/SC-008. Every metric table carries the FR-008 label line. A reader can find, per model family, holdout vs naive on forecast error and net return. Stage `reports/**`, `notebooks/*.ipynb`, `docs/final_report.md` and the template for commit, and confirm `git status` shows nothing under `data/`.

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)**: none.
- **Foundational (Phase 2)**: needs Phase 1 and blocks every story. T006 comes before T007–T014. T008 needs T007. T009 and T010, T011 and T012, and T013 and T014 are pairs, and the pairs can run in parallel with each other once T008 is done.
- **US1 (Phase 3)**: needs Phase 2.
- **US2 (Phase 4)**: needs Phase 2, and uses `stats` from US1 (T019) for the diagnostic tests. Do T019 first if US1 and US2 run in parallel.
- **US3 (Phase 5)**: needs US2's `manifest` (T032) and `comparison.load_grid` (T031) for the walk-forward join.
- **US4 (Phase 6)**: the renderer (T042–T043) needs only Phase 2 plus `holdout_runs`/`active_manifest` (T032, T038). The template (T044) can be written any time after the contracts. T045 needs T041.
- **Polish (Phase 7)**: T046–T048 and T054 need all notebooks and modules; T054 runs before T050. T051 needs US1 and US2. T052 needs US3 and US4.

### Story order

US1 → US2 → US3 → US4 is a real dependency chain for the *data*: the holdout needs a manifest, and the report needs every artifact. Each story's *code* is still testable alone on synthetic data.

### Within each story

Tests first, written to fail. Then implementation in file order: stats → eda → figures → notebook; diagnostics → comparison → manifest → figures → notebook; records → run_holdout → figures → notebook.

## Parallel Examples

```text
# Phase 1 after T001
T002 configs/analysis.yaml | T003 reports/ skeleton | T004 package skeleton | T005 errors.py

# Phase 2 after T008
T009+T010 guard | T011+T012 labels | T013+T014 artifacts

# US1 tests together
T015 test_stats.py | T016 test_eda.py | T017 test_leakage.py | T018 test_figures.py

# US2 tests together
T024 test_diagnostics.py | T025 test_comparison.py | T026 test_leakage.py (comparison) | T027 test_manifest.py | T028 test_figures.py (dev)

# US3 tests together
T035 test_holdout.py | T036 test_leakage.py (holdout) | T037 test_figures.py (holdout)
```

(T017/T026/T036 and T018/T028/T037 extend the same files. Run them in parallel with other files,
but sequentially with each other.)

## Implementation Strategy

### MVP (US1 only)

Phases 1–3 deliver the BTC exploratory analysis with tested statistics and notebook 01. That is
the graded "analysis of the asset" on its own. Stop and validate with quickstart §1 and the US1
independent test.

### Incremental delivery

1. US1: the EDA notebook and its saved tables and figures.
2. US2: the development leaderboards, diagnostics and frozen manifest. After this the models are
   frozen and nothing else changes in `configs/models/`.
3. US3: one holdout run (T052), with results committed.
4. US4: the report rendered from the saved artifacts.
5. Polish: notebook tests, slow tests, the CLAUDE.md update and the final review.

### Guardrails during implementation

- Never edit `src/models/`, `src/validation/`, `src/strategy/` or `src/app/` (plan constraint).
  If a gap is found, record it and stop to ask.
- Never switch `holdout.mode` from code. Only T052 edits it, by hand.
- The real report-profile run (T051) and the holdout run (T052) are author steps. Do not run the
  holdout before T051 has frozen the manifest.
