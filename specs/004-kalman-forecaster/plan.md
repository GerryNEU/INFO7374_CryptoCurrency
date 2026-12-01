# Implementation Plan: Kalman Filter Forecaster

**Branch**: `004-kalman-forecaster` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/004-kalman-forecaster/spec.md`

## Summary

This feature adds `src/models/kalman.py`, a `KalmanForecaster` that follows the unified contract
from feature 001. The guideline's linear Gaussian state space is fitted by maximum likelihood
with `statsmodels` `UnobservedComponents`, in either a local-level or a local-linear-trend form
(research R1).

- **Targets.**
  - Prices are filtered on the log scale by default and back-transformed to a median and
    lognormal quantiles, with level space as a config option (R6).
  - Log returns are filtered directly (FR-002a).
- **Forecasting.** One continuous filter runs over training plus test rows with the estimated
  parameters held fixed. The `h`-step forecast for each test row is computed from the **filtered**
  state `h` rows earlier, using the system matrices (R3). The smoother is never run (R2).
- **Innovations.** Standardized one-step innovations come from a separate method (R9).
- **Configuration.** Settings live in the model's own `configs/models/kalman.yaml`, read by the
  model module, so no shared file changes (R8).

**Prerequisite (R0).** The `.gitignore` line `data/` also matches `src/data/` and `tests/data/`,
so the data layer is missing from git and from this worktree. It must be fixed on `main` (use
`/data/` and commit both directories) and merged in before implementation starts.

## Technical Context

**Language/Version**: Python 3.12 (project `.venv`)

**Primary Dependencies**:
- Existing: pandas, numpy, PyYAML.
- **New:** `statsmodels>=0.14`, which pulls `scipy`. It is used for `UnobservedComponents`, MLE,
  filtering and missing-data handling. `scipy.stats.norm.ppf` gives the interval quantile.

Reused from earlier features: `src.models.base` (`BaseForecaster`, `check_conformance`,
`NotFittedError`), `src.config.resolve_config_dir`, `src.data.errors.ConfigError` and
`src.seed`.

**Storage**: `configs/models/kalman.yaml` (new, committed). Nothing else is persisted.

**Testing**: pytest, offline.
- Simulated local-level and local-linear-trend series from seeded `numpy` RNGs.
- Existing fixtures and `TmpConfig` (it already copies `configs/models/`).
- The shared `check_conformance`.
- A smoother spy.

**Target Platform**: macOS and Linux, a single local user, CPU.

**Project Type**: single Python project (a library under `src/`).

**Performance Goals**: fit on 2,000 rows plus forecast 30 rows in under 5 s (SC-005). The test
module runs in under 30 s (SC-009).

**Constraints**:
- Filtered states only.
- Parameters are fixed after fit.
- Every transform (log, internal scale `c`) uses the training window only.
- No literals for hyperparameters in code.
- No edits to shared files, apart from the `requirements.txt` line expected in CLAUDE.md.

**Scale/Scope**: about 2,000 to 4,000 daily rows per asset and 10 assets. Walk-forward runs up to
a few hundred refits.

No `NEEDS CLARIFICATION` items remain. All are resolved in [research.md](./research.md).

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies | Status |
|-----------|------------------------|--------|
| I. Guideline fidelity | Implements the guideline's Kalman model (`y = Zα + ε`, `α = Tα + η`) for both targets and every asset (the scale-free settings are covered by SC-006). It does not weaken any other capability. | ✅ |
| II. Leakage (NON-NEGOTIABLE) | MLE on training only. The internal scale `c` and the log transform are train-only or stateless. Filtered states only, never smoothed (R2). Forecast `i` uses rows `≤ i − h` (R3). Parameters stay frozen in `predict`. No data loading in this module, so no holdout path. | ✅ |
| III. Unified interface (NON-NEGOTIABLE) | Subclasses `BaseForecaster`. Outputs only `y_pred`, `sigma`, `lower` and `upper` through `_finalize_output`. Innovations come from a separate method, not a forecast column. Declares `target`. Passes `check_conformance`. | ✅ |
| IV. Backtesting with costs | Not touched by this feature. | n/a |
| V. Reproducibility (NON-NEGOTIABLE) | Every hyperparameter is in `configs/models/kalman.yaml`. The horizon comes from `experiment.yaml`. MLE is deterministic (FR-023, SC-008). No hard-coded annualization. | ✅ |
| VI. Logic in `src/` | All logic is in `src/models/kalman.py`. No notebooks. | ✅ |
| VII. Tests and leakage tests (NON-NEGOTIABLE) | `tests/models/test_kalman.py` covers conformance for h ∈ {1, 5, 10}, appending rows, parameter immutability, causal innovations, a smoother spy, parameter recovery on simulated processes, and offline fast tests. | ✅ |
| Tech constraints: new dependency justified | `statsmodels` is named by the constitution for state-space models and is needed by 009 anyway (R1). | ✅ |

**Post-design re-check (after Phase 1):** ✅ No violations. The planning-time change to FR-018
(non-positive forecast-window prices become missing instead of raising) strengthens Principle VII
compatibility: the shared perturbation test stays valid. It does not relax any rule.

## Project Structure

### Documentation (this feature)

```text
specs/004-kalman-forecaster/
├── plan.md              # This file
├── research.md          # Phase 0: decisions R0–R11
├── data-model.md        # Phase 1: KalmanConfig, KalmanForecaster, FittedKalman, outputs
├── quickstart.md        # Phase 1: validation scenarios
├── contracts/
│   ├── kalman_forecaster.md   # public API, behaviour, output formulas
│   └── config_schema.md       # configs/models/kalman.yaml
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks; not created here)
```

### Source Code (repository root)

```text
configs/
└── models/
    └── kalman.yaml            # NEW: state_model, price_space, interval_level, min_train_size, maxiter

src/models/
├── base.py                    # existing contract (unchanged)
├── naive.py                   # existing baseline (unchanged)
└── kalman.py                  # NEW: KalmanConfig, load_kalman_config, FittedKalman,
                               #      KalmanConvergenceWarning, KalmanForecaster

tests/models/
├── test_kalman.py             # NEW: conformance, leakage, recovery, horizons, innovations,
│                              #      config, edge cases, coverage
└── _kalman_sim.py             # NEW (test helper): seeded local-level / local-linear-trend simulators

requirements.txt               # + statsmodels>=0.14  (expected merge conflict with 003/005; resolve by hand)
```

**Structure Decision**: single project, using the existing layout. The model, its config and its
tests sit next to the existing `naive` model. `src/config.py`, `src/models/__init__.py` and the
validation and UI layers are not touched. Registration happens in feature 006.

## Implementation Order (input for `/speckit-tasks`)

1. **Prerequisite R0** on `main`, then merge into this branch.
2. Add the dependency and `configs/models/kalman.yaml`, then implement the config loader and its
   tests (US5).
3. Implement `fit` for local level, with MLE, internal scale, validity checks and the convergence
   warning, plus the recovery tests (US4).
4. Implement `predict` with the continuous filter, the `h`-step moments and the target transforms,
   plus conformance for every target × horizon (US1, US3).
5. Add the leakage suite: append rows, the smoother spy, the static check, parameter immutability
   (US2).
6. Add the local linear trend and its recovery and conformance tests (US5, US4).
7. Implement `standardized_innovations` and its tests (US6).
8. Add the edge-case tests, the coverage test, the timing check and the full-suite run.

## Complexity Tracking

No constitution violations. Nothing to justify.
