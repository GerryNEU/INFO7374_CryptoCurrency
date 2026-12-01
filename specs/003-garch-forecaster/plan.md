# Implementation Plan: GARCH(1,1) Forecaster

**Branch**: `003-garch-forecaster` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/003-garch-forecaster/spec.md`

## Summary

This feature adds `src/models/garch.py`, a `GarchForecaster` that follows the unified contract
from feature 001. It is a constant-mean GARCH(1,1), estimated with `arch` on returns scaled by
100 (R3), for both targets and any horizon (tested at 1, 5 and 10).

1. **Initial variance.** A subclass of `arch`'s `GARCH` overrides `compute_variance` with a
   parameter-dependent backcast. The first in-sample variance then equals the configured formula
   at `θ` exactly, inside the likelihood:
   - `unconditional` (default): `ω/(1−α−β)`;
   - `guideline`: `ω/(1−α)`.

   A tolerance guard falls back to the sample variance near `α + β = 1` (R1, R2). The prototype
   gave a relative error of 0.0 and took about 0.02 s per fit.
2. **Forecasts.** A small NumPy GARCH filter runs at the fixed `θ̂` over the visible test
   returns. Missing returns take the expected-value step. A general k-step variance formula
   gives `sigma` and the intervals (R4).
   - The return target outputs `μ̂ ± q·σ`.
   - The price target outputs the log-normal median `P_o·exp(hμ̂)` with log-normal bounds (R5).
3. **Distribution.** Normal or standardized Student-t, chosen in config (R6).
4. **Errors and diagnostics.** Clear errors and an inspectable `fitted_` state (R7).
5. **Config.** A dedicated `configs/models/garch.yaml` (R8).
6. **Tests.** Parameter recovery, both initial-variance conventions, conformance for 2 targets
   × 3 horizons, interval coverage, cross-checks against `arch`, and walk-forward integration.

## Technical Context

**Language/Version**: Python 3.12 (existing `.venv`; project floor 3.11)

**Primary Dependencies**:
- New: `arch>=7.0` (verified on 9.0.0) and `scipy>=1.11` (quantiles), both justified in R10.
- Reused: pandas, numpy, PyYAML, and `src.config.resolve_config_dir`, `src.models.base` and
  `src.data.errors` from feature 001.

**Storage**: `configs/models/garch.yaml` (new, committed). The model persists nothing to disk.

**Testing**: pytest, offline.
- Simulated GARCH(1,1) series, both normal and Student-t, from a test helper
  `tests/models/garch_sim.py`.
- The existing fixtures `btc_7d`, `eurusd_weekday` and `cl_negative`, and the `FakeFetcher`.
- One optional `@pytest.mark.network` smoke test.

**Target Platform**: macOS and Linux, single local user, CPU.

**Project Type**: single Python project (a library under `src/`).

**Performance Goals**: fit plus predict on about 2,000 rows in under 5 s (SC-006). The measured
fit time is about 0.02 s. The test module finishes in under 60 s (SC-007).

**Constraints**:
- No test row after `i − h` influences row `i`.
- No refitting in `predict`.
- Every setting comes from YAML.
- No edits to shared files except `requirements.txt`.

**Scale/Scope**: series of at most about 5.5k rows, and walk-forward runs of at most about 500
folds.

All Technical Context items are resolved. See [research.md](./research.md), R1–R11.

## Prerequisite P0 (blocking, outside this feature)

`.gitignore`'s `data/` pattern also ignores `src/data/` and `tests/data/`, so feature 001's data
layer was never committed (R11). This worktree cannot import `src.models.base` until that is
fixed. The fix:

1. Change the pattern to `/data/`.
2. Commit `src/data/` and `tests/data/` from the main checkout.

It ships as a separate small fix PR to `main`, and this branch is rebased onto it before
`/speckit-implement`. It is not part of this feature's diff.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Pre-design | Post-design |
|---|---|---|---|
| I. Guideline Fidelity | GARCH(1,1) as written in the guideline; both targets; every asset | ✅ FR-002–003, FR-018. The guideline's `ω/(1−α)` is available as an option. | ✅ Mean and variance equations match the guideline. `init_variance: guideline` reproduces the guideline's `σ_1²` exactly (R1). There is no calendar-specific code, and the FX and CL fixtures are tested (R5). |
| II. Leakage Prevention (NN) | Train-only fitting; row `i` uses only data up to `i − h`; no transform fitted on test | ✅ FR-008 | ✅ `fit` sees `train_df` only. `predict` uses fixed `θ̂` and a forward-only filter, with the origin at `i − h` (R4). The scale is a config constant, not fitted (R3). Conformance perturbation tests cover all 6 target × horizon combinations. The holdout is enforced upstream. |
| III. Unified Interface (NN) | Subclass `BaseForecaster`; only `y_pred/sigma/lower/upper`; price rebuilt from returns | ✅ FR-001, FR-010, FR-014 | ✅ `_finalize_output` is used. Diagnostics go through the `fitted_` property, not through columns. The price target is rebuilt as `P_o·exp(hμ̂)` (R5). |
| IV. Transaction Costs (NN) | — | N/A (no backtest) | N/A |
| V. Reproducibility & Config (NN) | Hyperparameters and horizon from YAML; deterministic | ✅ FR-015–016 | ✅ All 7 settings are in `configs/models/garch.yaml`. The horizon comes through `from_config`. The fit is deterministic (R9). The numeric guard values are config too (R2, R7). |
| VI. Logic in `src/` | — | ✅ | ✅ Everything is in `src/models/garch.py`. The simulator is a test helper, not used by `src`. |
| VII. Tests & Leakage Tests (NN) | Test module per source module; known-parameter recovery; leakage test | ✅ FR-020 | ✅ `tests/models/test_garch.py` covers recovery (10 seeds), `ν` recovery, both initial-variance conventions, the fallback helper, conformance and leakage (2 × 3 × 2 dists), coverage, the cross-check against `arch`, and edge cases. `tests/models/test_garch_walk_forward.py` covers US5. Everything is offline. |

**Result**: PASS. Nothing is listed under Complexity Tracking. P0 is a repository-hygiene fix,
not a constitution deviation.

## Project Structure

### Documentation (this feature)

```text
specs/003-garch-forecaster/
├── plan.md              # This file
├── research.md          # Phase 0: R1–R11
├── data-model.md        # Phase 1: GarchConfig, GarchForecaster, FittedGarchState, forecast table
├── quickstart.md        # Phase 1: validation guide
├── contracts/
│   ├── garch_api.md     # Public API, output formulas, errors
│   └── config_schema.md # configs/models/garch.yaml
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks — not created here)
```

### Source Code (repository root)

```text
configs/
└── models/
    └── garch.yaml                 # NEW — model hyperparameters (R8)
src/
└── models/
    └── garch.py                   # NEW — GarchForecaster, GarchConfig, FittedGarchState,
                                   #       _InitVarianceGARCH, initial_variance, garch_filter,
                                   #       multi_step_variance, GarchFitError, GarchForecastError
tests/
└── models/
    ├── garch_sim.py               # NEW — seeded GARCH(1,1) simulator (normal / standardized t)
    ├── test_garch_config.py       # NEW — configs/models/garch.yaml loading + validation
    ├── test_garch.py              # NEW — helpers, US1–US4, edge cases
    └── test_garch_walk_forward.py # NEW — US5 (+ one network-marked smoke test)
requirements.txt                   # EDIT — add arch>=7.0, scipy>=1.11
```

**Structure Decision**: this is the existing single-project layout. The feature adds one source
module, one config file, three test modules and a test helper. `src/models/__init__.py`, `src/config.py` and the
validation package are untouched, because the registry belongs to feature 006.

## Complexity Tracking

No violations to justify.
