# Implementation Plan: UI Backtest Tab and Model Leaderboard

**Branch**: `008-ui-backtest-comparison` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/008-ui-backtest-comparison/spec.md`

## Summary

Add two views to the Streamlit forecast page (006): a **Backtest** tab that runs the 007 engine on
the forecasts of the finished run, and a **Compare models** tab. The Compare tab forecasts the
chosen models plus the naive baseline on one shared fold plan, backtests each one, and shows a
gross/net leaderboard with buy-and-hold and an overlay of equity curves. The two tabs share one set
of trading-rule settings in the sidebar (signal mode, dead band, fill, cost > 0). Changing a setting
re-runs only the backtests, from stored forecasts. All logic is in a new Streamlit-free module,
`src/app/backtesting.py`. It reuses `src.strategy` (`run_backtest`, `backtest_comparison`) and
`src.validation` (`make_folds`, `walk_forward`). The page only renders. To support per-model failure
(FR-018) and reuse of a matching single-model run (FR-010a), the comparison runs `walk_forward` one
model at a time on a plan built once. The leaderboard table is built by a small helper split out of
`compare_models`, so the table logic is not duplicated.

## Technical Context

**Language/Version**: Python 3.11+

**Primary Dependencies**: Streamlit ≥ 1.40, Plotly ≥ 5.20, pandas, NumPy. The project's own
`src.strategy` (007), `src.validation` (002) and `src.models.registry` (006). No new dependency.

**Storage**: Streamlit `session_state` only, for the current session (FR-022). Data are reloaded
through the existing `st.cache_data` `load_data` and the `data/raw/` disk cache.

**Testing**: pytest. Service tests are offline, using `FakeFetcher` and the tiny RNN/LSTM overrides
in `tests/app/conftest.py`. Page smoke tests use `streamlit.testing.v1.AppTest`. Leakage and
holdout checks go in `tests/app/test_backtesting.py`.

**Target Platform**: Local browser via `streamlit run src/app/streamlit_app.py` (macOS/Linux laptop)

**Project Type**: Single-project Python app (library modules plus a Streamlit page)

**Performance Goals**:
- A backtest view or a leaderboard recompute after a settings change takes < 1 s for 5 years of
  daily data (the engine is vectorised; SC-001 allows 5 s).
- A GARCH + Kalman walk-forward comparison on 5 years of BTC takes ≤ 2 min (SC-004).

**Constraints**:
- No refit on a settings change (FR-021).
- No partial leaderboard is stored on a stop (FR-017).
- The holdout stays locked (FR-023).
- Every number is read from `configs/`, never written as a literal (constitution V).

**Scale/Scope**: 11 assets, 4 models plus naive, horizons {1, 5, 10}, about 1–5 years of daily bars
per run. One user per session.

## Constitution Check

*GATE: checked before Phase 0, re-checked after Phase 1 design.*

| Principle | Gate | Status |
|-----------|------|--------|
| I. Guideline fidelity | Every 006 input and view stays as it is. The new tabs are additive. All 11 assets and 4 models remain selectable. | PASS |
| II. Leakage & holdout | The backtest consumes only out-of-sample walk-forward/quick-split forecasts. The engine trades at t+1 (007). The comparison reuses 002's purge-gapped plan. Data come only from `load_series`, which cuts at the cutoff. The page refuses to run in `final_eval`. A new leakage test perturbs prices after a date and checks that earlier ledger rows don't change through the app path. | PASS |
| III. Unified interface | Models are reached only through `registry.build()` and `walk_forward`. Nothing reads model-specific columns. | PASS |
| IV. Costs | Cost per side defaults to `backtest.yaml`, is validated > 0 in the UI (FR-007), and is bounded above by `app.yaml`. Gross and net are always shown together. Every result and download states asset, dates, scheme, cost, and gross and net figures (`BacktestDescription`). | PASS |
| V. Reproducibility & config | UI bounds and steps for the settings go in `configs/app.yaml → backtest_ui`. Defaults come from `backtest.yaml`. Annualization comes from the calendar through the engine. Seeds come through `walk_forward`. | PASS |
| VI. Logic in `src/` | All logic is in `src/app/backtesting.py`. The page only renders. | PASS |
| VII. Tests | `tests/app/test_backtesting.py` (service, leakage, holdout, reuse, partial failure) and new AppTest cases in `test_streamlit_app.py`. `tests/validation/test_compare.py` covers the extracted table helper. | PASS |

Post-design re-check (after Phase 1): still PASS. No violations, so Complexity Tracking is empty.

## Project Structure

### Documentation (this feature)

```text
specs/008-ui-backtest-comparison/
├── plan.md              # This file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── app_backtesting.md   # Service API of src/app/backtesting.py
│   ├── ui.md                # Page additions (tabs, sidebar settings, keys)
│   └── config_schema.md     # app.yaml → backtest_ui
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks)
```

### Source Code (repository root)

```text
configs/
└── app.yaml                     # + backtest_ui: cost/dead-band bounds and steps
src/
├── app/
│   ├── backtesting.py           # NEW: BacktestKnobs, ComparisonRequest, backtest_run,
│   │                            #      run_comparison, leaderboard, exports (no Streamlit)
│   ├── settings.py              # + BacktestUiSettings loaded from app.yaml → backtest_ui
│   ├── service.py               # ScoredForecast keeps its ComparisonResult (for reuse)
│   └── streamlit_app.py         # tabs: Forecast | Backtest | Compare models; sidebar settings
└── validation/
    └── compare.py               # extract comparison_table(results) (used by compare_models)
tests/
├── app/
│   ├── test_backtesting.py      # NEW
│   ├── test_settings.py         # + backtest_ui
│   └── test_streamlit_app.py    # + backtest tab, settings, compare tab, stop
└── validation/
    └── test_compare.py          # + comparison_table equals compare_models table
```

**Structure Decision**: This keeps 006's layout. The service layer gets one new module next to
`service.py`, because comparison and backtest orchestration is a separate concern and `service.py`
is already about 390 lines. The page grows by three tab-render functions. The only change outside
`src/app/` is a pure refactor in `src/validation/compare.py`, so its behaviour stays as it is.

## Complexity Tracking

No constitution violations to justify.
