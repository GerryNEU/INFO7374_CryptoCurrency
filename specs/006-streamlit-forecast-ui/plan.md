# Implementation Plan: Streamlit Forecast UI

**Branch**: `006-streamlit-forecast-ui` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/006-streamlit-forecast-ui/spec.md`

## Summary

A Streamlit page where the user picks an asset (11, now including USD/CNY), dates, one of the four
guideline models, a target and a horizon, then presses Run. The app scores the model out of sample
with either the 002 walk-forward folds or a one-fold quick split, always next to the naive baseline
on the same rows, and adds one unscored forecast h trading days past the last date used. It shows a
chart with intervals, a metrics table, a full report block, data-quality notes and CSV/JSON
downloads.

Technical approach (from [research.md](./research.md)):

- A **model registry** in `src/models/registry.py` (R2) is the only way the app, and later 007/008,
  reach models.
- A Streamlit-free **service layer** in `src/app/` (R1) does validation, loading, scoring, the
  forward forecast and the report. The page is a thin renderer.
- Both schemes run through `compare_models` (R3, R4). The quick scheme is a fold override that
  yields exactly one fold, so purge-gap and baseline rules are shared, not re-implemented.
- A backwards-compatible **`on_fold` callback** in `walk_forward`/`compare_models` (R5) drives
  per-fold progress and gives Streamlit a fold boundary at which a Stop click interrupts the run.
- The **forward forecast** uses only `fit`/`predict`: fit on the whole range, predict h NaN
  placeholder rows, keep the last (R6, probe-verified for all five models).
- Results are reused per session through `st.session_state`; data loading is wrapped in
  `st.cache_data` over the existing disk cache (R7).

## Technical Context

**Language/Version**: Python 3.11+ (`.venv/`)

**Primary Dependencies**: existing pandas, NumPy, yfinance, arch, statsmodels, PyTorch; **new**
`streamlit>=1.40` and `plotly>=5.20` (R0).

**Storage**: none new. Data layer's download cache in `data/raw/` (unchanged); results live in
`st.session_state` only.

**Testing**: pytest. Service and registry with `FakeFetcher` and tiny RNN/LSTM overrides;
`streamlit.testing.v1.AppTest` for page smoke tests; production-config sweep marked `slow`.

**Target Platform**: local desktop browser via `streamlit run` (single user).

**Project Type**: single project (library + local web UI).

**Performance Goals**: GARCH/Kalman walk-forward on five years of BTC in a few seconds; any model
with the quick scheme well under 1 minute (SC-002). RNN/LSTM walk-forward ≈ 0.5–1.5 min with
per-fold progress (R3 measurements).

**Constraints**: no data on/after the holdout cutoff in dev mode (SC-006); no traceback on the page
(FR-023); hyperparameters, seed, fold settings only from `configs/` (FR-007).

**Scale/Scope**: 11 assets × 4 models × 2 targets × 3 horizons × 2 schemes; one page.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this plan complies | Status |
|-----------|------------------------|--------|
| I. Guideline fidelity | The UI lets the user choose asset, start date, end date, model (all four) and target (price or log return), which is exactly the guideline requirement. Every guideline ticker is selectable, plus `CNY=X` from guideline page 3 (R13). Nothing required is removed. | ✅ |
| II. Leakage (NON-NEGOTIABLE) | Scoring goes through 002's `compare_models` (fresh fit per fold, purge gap ≥ h, chronological). The quick split is a one-fold plan with purge gap ≥ h (R4). The forward forecast fits only on loaded rows, all before the cutoff (R6). The UI never changes `holdout.mode` and refuses to run in `final_eval` (R8). A service-level leakage test checks that no returned date is on/after the cutoff and that later rows cannot change earlier forecasts (R14). No trading here. | ✅ |
| III. Unified interface (NON-NEGOTIABLE) | The app reaches models only via the registry and `BaseForecaster.fit/predict`; no model-specific code, no new output columns (R2, R6). | ✅ |
| IV. Backtesting with costs | Not in this feature (007/008). | n/a |
| V. Reproducibility (NON-NEGOTIABLE) | App defaults (horizons, quick-split fraction, default dates) live in the new `configs/app.yaml`; hyperparameters stay in `configs/models/*.yaml`; the seed comes from `experiment.yaml` via `walk_forward`. The report records seed, fold spec, model config and commit (R11). Downloads are cached under `data/raw/`. No annualization is computed. | ✅ |
| VI. Logic in `src/` | All logic in `src/app/*.py` and `src/models/registry.py`; the page only renders (R1). No notebooks. | ✅ |
| VII. Tests and leakage tests (NON-NEGOTIABLE) | New test modules mirror every new `src/` module (R14), including a leakage test for the service path and for the quick-split plan; offline with `FakeFetcher`; RNN/LSTM tests use tiny overrides; the production sweep is `slow`. | ✅ |
| Tech constraints: new dependency justified | Streamlit is named by the constitution; Plotly is named in CLAUDE.md for charts and adds interactive bands (R0). | ✅ |
| Tech constraints: `st.cache_data` for loading | `load_data` on the page is wrapped in `st.cache_data` (R7). | ✅ |

**Post-design re-check (after Phase 1):** ✅ No violations.

- The `on_fold` callback touches 002 code (`src/validation/runner.py`, `compare.py`). It is
  keyword-only with a `None` default, receives counters only, and has a test proving results are
  identical with and without it, so Principles II and VII still hold.
- Adding `CNY=X` makes the constitution's Principle I wording ("the seven major FX pairs")
  incomplete. The guideline wins, so the plan includes a PATCH amendment (v2.0.1) that names USD/CNY
  and records a Sync Impact Report. It clarifies wording and removes no rule.

## Project Structure

### Documentation (this feature)

```text
specs/006-streamlit-forecast-ui/
├── plan.md              # This file
├── research.md          # Phase 0 (R0–R14)
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/
│   ├── registry.md
│   ├── validation_progress.md
│   ├── app_service.md
│   ├── ui.md
│   └── config_schema.md
├── checklists/requirements.md
└── tasks.md             # Phase 2 (/speckit-tasks; not created here)
```

### Source Code (repository root)

```text
configs/
├── app.yaml                     # NEW: UI defaults and quick-split settings
└── assets.yaml                  # + CNY=X (11 assets)
src/
├── config.py                    # N_ASSETS 10 → 11 (only change)
├── models/
│   └── registry.py              # NEW: ModelSpec, REGISTRY, build(), model_config()
├── validation/
│   ├── runner.py                # + on_fold callback
│   ├── compare.py               # + on_fold callback (totals across models)
│   ├── results.py               # + FoldProgress
│   └── __init__.py              # export FoldProgress, OnFold
└── app/                         # NEW package
    ├── __init__.py
    ├── settings.py              # AppSettings from configs/app.yaml
    ├── errors.py                # UserFacingError, to_user_error()
    ├── service.py               # RunRequest, validate_request, run_scored, run_forward, run
    ├── report.py                # build_report, forecasts_csv, report_json
    └── streamlit_app.py         # page (entry point)
tests/
├── test_config.py               # 11 assets
├── data/test_assets.py          # CNY=X valid
├── models/test_registry.py      # NEW
├── validation/test_progress.py  # NEW
└── app/                         # NEW
    ├── __init__.py
    ├── test_settings.py
    ├── test_errors.py
    ├── test_service.py          # incl. leakage + holdout tests
    ├── test_report.py
    ├── test_sweep.py            # SC-001 (fast) + slow variant
    └── test_streamlit_app.py    # AppTest smoke tests
```

Also touched: `requirements.txt` (+ streamlit, plotly), `CLAUDE.md` (asset table, roadmap status,
run command), `.specify/memory/constitution.md` (PATCH v2.0.1),
`specs/001-data-layer-model-interface/contracts/config_schema.md` (11 assets note).

**Structure Decision**: single project, matching the existing `src/` layout in CLAUDE.md. The
registry sits in `src/models/` because 007 and 008 also need it; the UI package is `src/app/` as
CLAUDE.md prescribes.

## Implementation Order (input for `/speckit-tasks`)

1. **Setup**: add streamlit and plotly to `requirements.txt` and install; create `configs/app.yaml`;
   add `CNY=X` (`assets.yaml`, `N_ASSETS`, tests, 001 contract note, CLAUDE.md table).
2. **Foundational**: `src/models/registry.py` + tests; `on_fold` callback + `FoldProgress` + tests
   (identical results with/without); `src/app/settings.py` and `src/app/errors.py` + tests.
3. **US1 (P1)**: `service.py` (validate, load, plan_summary, run_scored with both schemes,
   run_forward, run) + tests, including the leakage/holdout test and the fast SC-001 sweep; the page
   with inputs, Run/Stop, progress, scored chart, metrics, forward box; AppTest smoke tests.
4. **US2 (P2)**: baseline row and ratios in the metrics table; `report.py` (report block, CSV,
   JSON) + tests; report expander and download buttons on the page.
5. **US3 (P3)**: data-quality expander, holdout-truncation notice, captured model warnings.
6. **Polish**: constitution PATCH amendment; CLAUDE.md roadmap row 006 and the run command; slow
   production sweep; full `pytest` green; quickstart walk-through.

## Complexity Tracking

No violations to justify.
