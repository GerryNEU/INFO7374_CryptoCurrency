# Implementation Plan: Backtest Engine

**Branch**: `007-backtest-engine` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/007-backtest-engine/spec.md`

## Summary

A pure, vectorized backtest engine in `src/strategy/` that takes out-of-sample forecasts from the
validation layer (walk-forward or final holdout) plus the cleaned price frame, and returns a daily
ledger, a gross/net performance summary with a buy-and-hold benchmark, and a labelled description.
Forecasts become directions through a log-return implied move with an optional dead band; *h*
staggered 1/*h* sleeves turn overlapping horizons into one exposure in [−1, 1]; a decision on day
*t* fills at the close (default) or open of *t+1*; every exposure change pays `cost_per_side` on
traded notional; annualization comes from the asset's calendar via `configs/backtest.yaml`.

Technical approach (from [research.md](./research.md)):

- Engine consumes `WalkForwardResult` / `ComparisonResult`; never loads data, so the holdout lock
  stays in the validation layer (R1).
- Exposure = rolling mean of decided directions shifted by the fill delay (R3); returns are
  position × simple return; `cost = c·|Δ|·(1+g)` so `net = gross − cost` holds exactly (R4, R5).
- The cleaned series gains an uncleaned `open_raw` column for the open-fill rule (R7). This is the
  only change outside `src/strategy/`.
- Missing forecasts follow the `flat`/`hold` policy; undefined returns (CL=F negative closes) force
  flat and are counted (R6).

## Technical Context

**Language/Version**: Python 3.11+

**Primary Dependencies**: pandas, NumPy, PyYAML (all existing). No new dependency.

**Storage**: none (results in memory; exports as CSV/JSON strings)

**Testing**: pytest, offline, synthetic/fixture data; `tests/strategy/` mirrors `src/strategy/`

**Target Platform**: local macOS/Linux, CPU

**Project Type**: library module inside the existing single project

**Performance Goals**: < 1 s per single-model backtest on 5 years of daily data; < 5 s for a
five-model comparison (SC-006)

**Constraints**: no look-ahead (constitution II); costs always charged (IV); no numeric literals for
costs or annualization in `src/` (V)

**Scale/Scope**: 11 assets, horizons {1, 5, 10}, up to ~3.6k daily rows per asset

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Guideline fidelity | Additive bonus feature; no required capability touched. Works for all 11 assets (SC-007). `open_raw` pass-through does not change any model input. | Pass |
| II. Leakage (NN) | Decision row = target row − h (base.py convention); exposure on day *t* uses decisions ≤ *t−1* (open) / ≤ *t−2* (close). Dedicated leakage test over h ∈ {1,5,10} × both fills. Engine never loads data → cannot reach holdout. | Pass |
| III. Unified interface (NN) | Consumes only `y_pred` via `WalkForwardResult`; no model-specific code or columns. | Pass |
| IV. Costs (NN) | `cost_per_side` from config, default 0.001, charged on every entry/exit incl. first and last day; gross and net always reported side by side; zero-cost shown only as the labelled gross column. Description lists asset, dates, scheme, cost. | Pass |
| V. Reproducibility (NN) | All settings in `configs/backtest.yaml`; annualization by calendar mapping; deterministic (no randomness). | Pass |
| VI. Code organization | All logic in `src/strategy/`; notebooks (009) will import it. | Pass |
| VII. Tests (NN) | Test module per source module; leakage test; hand-worked ledger; fixture-based, offline. | Pass |

Post-design re-check (after data-model and contracts): unchanged, all Pass. No Complexity Tracking
entries.

## Project Structure

### Documentation (this feature)

```text
specs/007-backtest-engine/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── backtest_api.md
│   └── config_schema.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
configs/
└── backtest.yaml                 # NEW: costs, signal, fill, missing policy, rf, min_days, annualization

src/
├── data/cleaning.py              # CHANGED: pass provider open through as open_raw (R7)
└── strategy/                     # NEW package
    ├── __init__.py               # public API re-exports (contracts/backtest_api.md)
    ├── errors.py                 # BacktestError
    ├── settings.py               # BacktestSettings, load_backtest_settings, annualization lookup
    ├── signals.py                # implied move, direction, missing policy, sleeve exposure
    ├── engine.py                 # run_backtest, backtest, ledger, costs, buy-and-hold
    ├── performance.py            # summary measures (R9)
    ├── results.py                # BacktestDescription, BacktestResult, BacktestComparison
    ├── compare.py                # backtest_comparison
    └── export.py                 # ledger_csv, summary_json

tests/
├── data/test_loader_series.py    # CHANGED: expect open_raw
└── strategy/
    ├── __init__.py
    ├── test_settings.py
    ├── test_signals.py
    ├── test_engine.py            # hand-worked ledgers, costs, fills, edge cases
    ├── test_leakage.py           # SC-002
    ├── test_performance.py
    ├── test_compare.py
    └── test_export.py
```

**Structure Decision**: single project; the new `src/strategy/` package is the slot reserved for it
in `CLAUDE.md`. CLAUDE.md's architecture section gets a short "Strategy layer" entry and the roadmap
row for 007 is updated when the feature lands.

## Complexity Tracking

No constitution violations to justify.
