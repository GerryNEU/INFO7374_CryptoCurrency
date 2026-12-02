# Data Model: BTC Analysis Notebooks, Frozen-Model Holdout Run and Final Report

**Feature**: 009-btc-analysis-report | **Date**: 2026-12-01

All types are frozen dataclasses in `src/analysis/`. Existing types reused unchanged:
`WalkForwardResult`, `ComparisonResult`, `FoldPlan` (`src/validation/`), `BacktestResult`,
`BacktestComparison`, `BacktestSettings` (`src/strategy/`), `BaseForecaster` and the registry
(`src/models/`).

## AnalysisSettings (`settings.py`)

Parsed from `configs/analysis.yaml` for one profile ([contracts/config_schema.md](contracts/config_schema.md)).

| Field | Type | Rule |
|-------|------|------|
| `profile` | `str` | `report` \| `quick` |
| `asset` | `str` | must resolve via `resolve_asset`; default `BTC-USD` |
| `price_source` | `str` | `corrected` \| `raw` |
| `alpha` | `float` | 0 < alpha < 0.5 |
| `ljung_box_lags` | `tuple[int, ...]` | non-empty, strictly increasing, each ≥ 1 |
| `arch_lm_lags` | `int` | ≥ 1 |
| `acf_max_lag` | `int` | ≥ 1 |
| `rolling_vol_window` | `int` | ≥ 2 |
| `adf_regression` | `dict[str, str]` | keys `log_price`, `log_return`; values in `c`, `ct`, `n` |
| `eda_start` | `date` | < holdout cutoff |
| `comparison_start` | `date` | ≥ `eda_start`, < holdout cutoff − `min_train_size` rows (checked at run time) |
| `grid` | `tuple[GridCell, ...]` | non-empty; no duplicates; naive never listed (always added) |
| `diagnostics_target` | `str` | `price` \| `log_return`; from `diagnostics.target` |
| `diagnostics_horizon` | `int` | ∈ {1, 5, 10}; from `diagnostics.horizon` |
| `outputs_root` | `Path \| None` | profile-level; `None` for `report`; when set, every `OutputPaths` entry except `report_template` is re-rooted under it |
| `outputs` | `OutputPaths` | resolved against project root (after `outputs_root` re-rooting) |

Derived: `dev_end = cutoff − 1 day` (inclusive) and `dev_end_exclusive = cutoff`, from
`configs/data.yaml`; never stored separately.

### GridCell

`(model: str, target: str, horizon: int)`; `model` ∈ registry keys except `naive`; `target` ∈
`price`, `log_return`; `horizon` ∈ {1, 5, 10}. The report profile has the 16 cells of FR-010.

### OutputPaths

`figures`, `tables`, `dev`, `manifests`, `holdout`, `report_template`, `report_out` — all `Path`,
already re-rooted under the profile's `outputs_root` when one is set (the `quick` profile writes
to the gitignored `data/processed/quick/`).

## TestResult (`stats.py`)

| Field | Type | Notes |
|-------|------|-------|
| `test` | `str` | `adf`, `kpss`, `ljung_box`, `ljung_box_sq`, `arch_lm`, `jarque_bera` |
| `series` | `str` | e.g. `log_price`, `log_return`, `garch_std_resid`, `kalman_innovation` |
| `statistic` | `float` | |
| `p_value` | `float` | |
| `lag` | `int \| None` | lags used (ADF chosen lag, Ljung-Box k, ARCH-LM nlags) |
| `params` | `dict` | e.g. `{"regression": "c", "autolag": "AIC", "nobs": 3070}` |
| `alpha` | `float` | |
| `reject` | `bool` | `p_value < alpha` |
| `verdict` | `str` | plain language, from the null (research R1) |
| `p_value_bounded` | `bool` | true when the library clips the p-value (KPSS) |
| `note` | `str \| None` | e.g. "too few observations" → statistic/p are NaN, verdict "not defined" |

`tests_frame(results) -> DataFrame` turns a list into a table (one row per result).

## ReturnSummary (`stats.py`)

`n, start, end, mean, std, ann_vol, skew, excess_kurtosis, min, min_date, max, max_date,
jarque_bera: TestResult, annualization: int, calendar: str, n_corrected: int` — `ann_vol = std ·
√annualization` with the factor from `annualization_factor(asset)`.

## EdaData (`eda.py`)

`asset, start, end, price_source, frame (close, log_return), n_corrected, settings` — returned by
`load_eda_series()` after the dev guard.

## Diagnostics (`diagnostics.py`)

| Type | Fields |
|------|--------|
| `GarchDiagnostics` | `init_variance_mode`, `params` (mu, omega, alpha, beta, nu, persistence, long_run_variance, init_variance), `std_resid: Series`, `tests: tuple[TestResult, ...]` (Ljung-Box on z and z², JB on z) |
| `KalmanDiagnostics` | `state_model`, `params` (fitted variances from `summary()`), `innovations: Series`, `tests: tuple[TestResult, ...]` |

Both carry `in_sample=True` and the fit range; the report labels them "in-sample residual
diagnostics".

## GridRun (`comparison.py`)

| Field | Type | Notes |
|-------|------|-------|
| `settings_fingerprint` | `str` | fingerprint of the settings block the grid ran with (same function as the manifest, R5) |
| `asset`, `start`, `end`, `price_source` | | |
| `cells` | `dict[(target, horizon), GridGroup]` | |
| `failed` | `dict[(model, target, horizon), str]` | error message; FR-011 |
| `created_at`, `code_version` | `str` | |

### GridGroup

`target, horizon, comparison: ComparisonResult` (forecast leaderboard incl. naive),
`backtest: BacktestComparison | None` (None with a reason if the backtest failed, e.g. too few
days), `plan_summary: dict`.

Persistence: `save_grid(run, dir)` → `grid.json` (metadata, tables, failures, fold spec) +
`records/<label>_<target>_h<h>.csv` (walk-forward records) + `backtest/<label>_<target>_h<h>.csv`
(ledgers). `load_grid(dir) -> GridRun` restores tables and records; `WalkForwardResult` objects are
rebuilt with their `RunDescription` so `backtest()` can be re-run without refitting.

## FrozenManifest (`manifest.py`)

| Field | Type | In fingerprint |
|-------|------|----------------|
| `settings.asset`, `settings.price_source` | `str` | yes |
| `settings.start`, `settings.end` | ISO date | yes |
| `settings.seed` | `int` | yes |
| `settings.validation` | `dict` | yes |
| `settings.backtest` | `dict` | yes |
| `settings.models` | `list[{key, target, horizon, hyperparams}]`, sorted | yes |
| `fingerprint` | `str` (64 hex) | — |
| `created_at` | ISO UTC | no |
| `code_version` | `str` | no |
| `grid_source` | `str` (path) | no |
| `prior_holdout_runs` | `int` ≥ 0 | no — completed holdout runs (any fingerprint) in `runs.jsonl` at freeze time; > 0 means "frozen after the holdout had been seen" |

Identity: `fingerprint`. Files: `manifest-<fp[:12]>.json`. `ACTIVE` holds the 12-char prefix of
the active manifest.

**Lifecycle**: `freeze()` → *active*. A later `freeze()` with different settings → new manifest
*active*, previous one *superseded* (file kept, unchanged). Identical settings → same manifest
re-activated, no new file.

`diff_manifest(m, current) -> list[str]` — dotted paths whose values differ; empty = match.

## HoldoutRunRecord (`holdout.py`, one JSON line in `runs.jsonl`)

| Field | Type | Notes |
|-------|------|-------|
| `run_id` | `str` | `<fp12>/run-<NNN>`, NNN increments per fingerprint |
| `fingerprint` | `str` | full 64-hex |
| `status` | `started` \| `completed` | a run is completed only if a `completed` line exists for its `run_id` |
| `forced` | `bool` | true if any earlier completed run existed for this fingerprint |
| `ts` | ISO UTC | |
| `models` | `list[str]` | `key/target/h` |
| `holdout_start`, `holdout_end` | ISO date | completed lines only; end = last scored bar |
| `end_exclusive` | ISO date | the `end` passed to the loader |
| `n_scored` | `dict[str, int]` | per model; completed only |
| `failed` | `dict[str, str]` | per model; completed only |
| `results_dir` | `str` | completed only |

**State transitions**: (none) → `started` → `completed`. A `started` line without a matching
`completed` line = incomplete (crashed) run; it is shown in the run count as incomplete and never
reloaded.

## HoldoutOutcome (`holdout.py`, return value)

`manifest: FrozenManifest, run_id, reloaded: bool, forced: bool, n_completed_runs: int,
results: dict[str, WalkForwardResult], backtests: dict[str, BacktestResult], failed: dict[str, str],
comparison: DataFrame, comparison_note: str | None, total_completed_runs: int` — `comparison` is
holdout metrics joined with the same cell's walk-forward metrics from the saved dev grid (FR-019),
columns suffixed `_wf` / `_holdout`. The join happens only when the grid's
`settings_fingerprint` equals the manifest fingerprint; otherwise (or with no saved grid) the `_wf`
columns are NaN and `comparison_note` says why. `forced` is derived only from `runs.jsonl`.
`total_completed_runs` counts completed runs across all fingerprints.

## TableArtifact / FigureArtifact (`artifacts.py`)

`name, path_csv, path_md, label: RunLabel` / `name, path_png`. `RunLabel` (`labels.py`) holds
`asset, start, end, target, horizon, scheme, source ("walk-forward" | "final holdout" |
"in-sample diagnostics" | "descriptive"), costs (str | None)` and renders the one-line label block
required by FR-008.
