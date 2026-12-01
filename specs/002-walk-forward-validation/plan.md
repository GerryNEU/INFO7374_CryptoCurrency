# Implementation Plan: Walk-Forward Validation with Purge Gap

**Branch**: `002-walk-forward-validation` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/002-walk-forward-validation/spec.md`

## Summary

This feature adds `src/validation/`, the out-of-sample evaluation layer that every model
comparison, the backtester and the UI will use. It covers five things:

1. **Folds.** Position-based expanding and rolling folds. Each fold has a purge gap of at least
   the horizon, a configurable short last window and a fold cap (research R1).
2. **Runner.** For each fold, the runner deep-copies an unfitted model template, seeds it, fits
   it on the training rows only and forecasts the purge rows plus the test rows. It keeps only
   the test forecasts, so the purge rows serve as observed history (R2–R4). Missing forecasts
   and failed fits stop the run with a descriptive error (R8).
3. **Metrics.** RMSE, MAE, MAPE (price only) and directional accuracy, per fold, pooled and as
   a mean of folds. Rows with a zero change are left out of directional accuracy, with N/A when
   no rows remain (R6, R7).
4. **Comparison.** Several models with one shared target run on one shared fold plan. The naive
   baseline is always included, and RMSE and MAE are also reported as ratios to it (R11).
5. **Leakage check and final evaluation.**
   - A walk-forward leakage check that perturbs future rows and has a `prepare` hook for
     whole-series features (R5).
   - A final holdout evaluation that works only in `final_eval` mode. It fits once, scores the
     holdout and records every run in a log (R10).

## Technical Context

**Language/Version**: Python 3.12 (existing `.venv`)

**Primary Dependencies**: pandas and numpy only. The feature reuses `src.config`, `src.seed`,
`src.models.base`, `src.models.naive` and `src.data.loader`/`holdout` from feature 001. No new
dependency is needed.

**Storage**:
- `configs/validation.yaml` (new, committed).
- `data/final_eval_runs.log` (JSON lines, gitignored under `data/`).

Walk-forward results are returned in memory only (spec Assumptions: Persistence).

**Testing**: pytest, offline.
- Synthetic series, plus the existing fixtures and the `FakeFetcher`.
- A spy model records every frame passed to `fit` and `predict`, for the leakage tests.
- `TmpConfig` redirects `final_eval_log`.

**Target Platform**: macOS and Linux, single local user.

**Project Type**: single Python project (a library under `src/`).

**Performance Goals**: the naive baseline over about 10 years of BTC with 30-row test windows
(about 110 folds) runs in under 5 s, not counting the download (SC-004).

**Constraints**:
- No row after a fold's test window is ever passed to the model.
- No transform is fitted outside the training window.
- No holdout access in `dev` mode.
- All settings come from YAML.

**Scale/Scope**: series of at most about 5.5k rows, at most 500 folds per run, and 4 model
families plus the baseline per comparison.

All Technical Context items are resolved. See [research.md](./research.md), R1–R12.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Pre-design | Post-design |
|---|---|---|---|
| I. Guideline Fidelity | Works for every asset and both targets | ✅ The spec is asset- and target-agnostic | ✅ Fold sizes in rows of each asset's own calendar (R1). Metrics for both targets (R7). |
| II. Leakage Prevention (NN) | Purge gap ≥ h from config, enforced with an error; train-only fitting; chronological order; locked holdout | ✅ FR-002–005, FR-008, FR-019 | ✅ `make_fold_spec` raises an error when `purge_gap < horizon`. The runner passes only `train` to `fit` and only `purge+test` to `predict` (R2). There is no runner-side transform (R4). `final_evaluation` checks the mode before loading (R10). |
| III. Unified Interface (NN) | Consumers use only `fit`/`predict` and the schema | ✅ FR-007 | ✅ The runner relies only on `BaseForecaster`, `target_column`, `horizon` and the forecast schema. |
| IV. Transaction Costs (NN) | Backtests charge costs | N/A (no backtest here) | N/A |
| V. Reproducibility & Config (NN) | Seed from config; settings in YAML; no literals | ✅ FR-010, FR-017 | ✅ `set_seed(experiment.seed)` before each fit. `configs/validation.yaml` holds every fold setting and the log path (R9). |
| VI. Logic in `src/` | No pipeline logic in notebooks | ✅ | ✅ Everything is in `src/validation/`. The quickstart only calls the API. |
| VII. Tests & Leakage Tests (NN) | One test module per source module; leakage tests for splitting code | ✅ | ✅ `tests/validation/test_*.py` mirror the modules. Leakage tests cover the purge gap ≥ h, the spy model's fit and predict frames, future-row perturbation (including a deliberately leaky `prepare`) and the holdout in `dev` mode. |

**Result**: PASS. Nothing is listed under Complexity Tracking.

**Note on reporting (quality gate)**: `RunDescription` holds every field the constitution
requires for reported metrics: asset, date range, target, horizon, scheme, and whether the
results are walk-forward or final holdout. `compare_models` adds an `evaluation` column, so a
mixed table is always labelled (FR-022).

## Project Structure

### Documentation (this feature)

```text
specs/002-walk-forward-validation/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── validation_api.md
│   └── config_schema.md
├── checklists/requirements.md
└── tasks.md             # created by /speckit-tasks
```

### Source Code (repository root)

```text
configs/
└── validation.yaml      # NEW: scheme, sizes, step, purge_gap, min_last_test_fraction, max_folds, final_eval_log

src/
├── config.py            # + ValidationCfg, _parse_validation, Config.validation
└── validation/          # NEW package
    ├── __init__.py      # public re-exports (contracts/validation_api.md)
    ├── errors.py        # FoldConfigError, WalkForwardError, HoldoutModeError, HoldoutReuseWarning
    ├── folds.py         # FoldSpec, Fold, FoldPlan, make_fold_spec, make_folds
    ├── metrics.py       # rmse, mae, mape, directional_accuracy, compute_metrics
    ├── results.py       # RunDescription, WalkForwardResult, ComparisonResult
    ├── runner.py        # walk_forward (+ the internal _run_fold shared with final_eval)
    ├── compare.py       # compare_models
    ├── leakage.py       # check_walk_forward_leakage
    └── final_eval.py    # final_evaluation, run-log read/append

tests/
├── conftest.py          # TmpConfig: redirect final_eval_log; final_eval_log property
├── test_config.py       # + validation.yaml parsing and errors
└── validation/          # NEW
    ├── __init__.py
    ├── _helpers.py      # SpyForecaster, LeakyFeatureForecaster, synthetic series
    ├── test_errors.py   # exception and warning hierarchy
    ├── test_results.py  # frozen result types, to_dict, one-line summary
    ├── test_init.py     # every contract name importable from src.validation
    ├── test_folds.py    # US1 scenarios, invariants, error messages, fold cap, short last window
    ├── test_metrics.py  # hand-computed fixtures to 1e-9, zero-change and MAPE exclusions
    ├── test_runner.py   # fit/predict frame spy, purge rows dropped, NaN forecast error, seed, SC-004 timing
    ├── test_compare.py  # N+1 rows, baseline ratio 1.0, shared dates, mixed-target error
    ├── test_leakage.py  # naive passes; shift(-1) prepare fails in every seed
    └── test_final_eval.py  # dev rejection before load; final_eval fit/score; log + reuse warning
```

**Structure Decision**: a single project, extending the existing `src/` and `tests/` layout
from feature 001. `src/validation/` is the directory reserved for this in `CLAUDE.md`.
`CLAUDE.md`'s `configs/` line is updated to list `validation.yaml`.

## Complexity Tracking

No constitution violations. This section is intentionally empty.
