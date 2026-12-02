# Implementation Plan: BTC Analysis Notebooks, Frozen-Model Holdout Run and Final Report

**Branch**: `009-btc-analysis-report` | **Date**: 2026-12-01 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/009-btc-analysis-report/spec.md`

## Summary

Add a tested `src/analysis/` package and three notebooks that only call it:

1. **EDA** (US1): summary statistics, ADF + KPSS, Ljung-Box on returns and squared returns, ARCH-LM,
   ACF/PACF and rolling volatility on BTC-USD development data from 2014-09-17.
2. **Development comparison and freeze** (US2): a per-model, failure-tolerant walk-forward grid
   (16 required cells: four models × two targets at h=1; GARCH and Kalman also at h=5 and h=10;
   naive always added) from 2018-01-01, with backtest leaderboards and in-sample GARCH/Kalman
   residual diagnostics. A `freeze()` step writes a fingerprinted manifest of every setting.
3. **Holdout** (US3): `run_holdout()` refuses unless `holdout.mode: final_eval` holds, a manifest is
   active and the current settings match it. It runs each frozen model once through the existing
   `final_evaluation` and `backtest`, saves the results to tracked files, and reloads them on later
   calls unless `force=True`.
4. **Report** (US4): a hand-written Markdown template with table markers, rendered into
   `docs/final_report.md` from the saved tables and figures.

All outputs a reader needs (figures, tables, saved grid, manifests, holdout results, run records)
go to a new tracked `reports/` directory. Market data stays in the gitignored `data/`.

## Technical Context

**Language/Version**: Python 3.11+ (venv runs 3.12.2)

**Primary Dependencies**: existing pandas, NumPy, SciPy, statsmodels (ADF, KPSS, Ljung-Box,
ARCH-LM, ACF/PACF), arch, PyTorch, PyYAML. **New**: `matplotlib` (static PNG figures, R8),
`ipykernel` + `nbformat` + `nbclient` (notebook kernel and automated execution, R9) and `tabulate`
(`DataFrame.to_markdown`, R7). JupyterLab is optional and user-side only.

**Storage**: files only.
- Tracked under `reports/`: CSV, JSON, JSONL and PNG (R7).
- Gitignored under `data/`: the raw cache, existing access logs and quick-profile outputs.

**Testing**: pytest, offline on synthetic and fixture data.
- `slow` marker: 200-rep verdict rates and notebook execution.
- Static notebook lint (no logic in notebooks) runs in the fast suite.

**Target Platform**: macOS/Linux workstation, CPU only.

**Project Type**: single Python project (library modules plus notebooks plus a Markdown report).

**Performance Goals**:
- Report-profile development grid: ≈90 folds per cell. GARCH and Kalman take minutes; RNN/LSTM at
  h=1 take roughly 1–3 h on CPU. It runs once, the results are saved, and later sessions reload
  them (R3).
- EDA notebook: under 1 min with cached data.
- Holdout step: under 10 min (one fit per frozen model).
- Report render: under 5 s.

**Constraints**:
- Holdout guards (constitution II).
- The EDA, comparison and freeze paths refuse in `final_eval` mode before any data access (Q3).
- One completed holdout run per manifest; forced re-runs are flagged (Q2).
- No logic in notebooks (constitution VI).
- No changes to `src/models/`, `src/validation/`, `src/strategy/` or `src/app/`.

**Scale/Scope**:
- One asset studied: BTC-USD. The functions are asset-agnostic.
- About 3 070 development rows for the comparison and about 4 270 for EDA.
- About 180 holdout rows.
- 16 + 4 naive = 20 (model, target, horizon) series in the report grid.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design (below).*

| Principle | How this plan complies | Status |
|-----------|------------------------|--------|
| I. Guideline Fidelity | All four model families appear in the comparison for both targets. Required UI capabilities are untouched. The analysis is an addition that replaces nothing. | ✅ |
| II. Leakage & Partitioning (NN) | EDA, comparison and freeze call `require_dev_mode()` first and load data only through `load_series`, which truncates in dev mode. Walk-forward keeps its purge gap ≥ h. The holdout runs only in `final_eval` mode, after a recorded freeze, through the existing `final_evaluation`, and every run is recorded. Trading stays t → t+1 through the existing engine. Residual diagnostics are in-sample on development data and are labelled as such. No forecast or metric comes from them. | ✅ |
| III. Unified Model Interface (NN) | Models are reached only through `registry.build` plus `fit`/`predict`. The documented read-only extras are `GarchForecaster.fitted_` and `KalmanForecaster.standardized_innovations()`. No new `predict` columns, and no edits to `src/models/`. | ✅ |
| IV. Backtesting with Costs (NN) | The existing `backtest`/`backtest_comparison` charge `cost_per_side` from `backtest.yaml`. Every backtest table shows gross and net, plus asset, range, scheme and costs, through `RunLabel`. | ✅ |
| V. Reproducibility & Configuration (NN) | Lags, alpha, windows, dates, grid and output paths live in the new `configs/analysis.yaml`. The seed comes from `experiment.yaml`. Annualization comes from the calendar. The manifest pins every setting with a fingerprint. `data/raw/` stays ignored. | ✅ |
| VI. Logic in `src/`, Notebooks for Exploration | All computation is in `src/analysis/`. Notebooks hold parameters, imports, calls, display and save. A static test rejects `def`/`class`/`lambda` in notebook cells. | ✅ |
| VII. Tests & Leakage Tests (NN) | One test module per new source module. Verdict tests run on known processes. Leakage tests cover the dev guard (zero fetcher calls in `final_eval`), last-date-before-cutoff, post-cutoff perturbation invariance and every holdout refusal. Everything runs offline, and slow tests are marked. | ✅ |
| Workflow gates | New dependencies are justified (R8, R9). `pytest -m "not network"` must stay green. | ✅ |

No violations, so Complexity Tracking is empty.

## Project Structure

### Documentation (this feature)

```text
specs/009-btc-analysis-report/
├── plan.md
├── research.md            # R1–R12
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── analysis_api.md    # src/analysis public functions, errors, check order
│   ├── config_schema.md   # configs/analysis.yaml
│   └── notebooks.md       # run order, cell rules, artifact names, git tracking
├── checklists/requirements.md
└── tasks.md               # /speckit-tasks
```

### Source Code (repository root)

```text
configs/
└── analysis.yaml                    # NEW (R11)

src/analysis/                        # NEW package
├── __init__.py                      # re-exports the public API
├── errors.py                        # AnalysisModeError, ManifestError, ManifestMismatchError, ReportError
├── settings.py                      # AnalysisSettings, GridCell, OutputPaths, load_analysis_settings()
├── guard.py                         # require_dev_mode()
├── labels.py                        # RunLabel → FR-008 label line
├── stats.py                         # TestResult, ReturnSummary, ADF/KPSS/Ljung-Box/ARCH-LM/JB/ACF
├── eda.py                           # load_eda_series(), rolling_volatility(), eda_report()
├── diagnostics.py                   # GARCH standardized residuals, Kalman innovations + tests
├── comparison.py                    # run_grid(), save_grid()/load_grid(), leaderboards
├── manifest.py                      # current_settings(), fingerprint(), freeze(), diff_manifest()
├── holdout.py                       # run_holdout(), holdout_runs(), load_holdout()
├── figures.py                       # matplotlib figures
├── artifacts.py                     # save_figure(), save_table()
└── report.py                        # render_report(); `python -m src.analysis.report`

notebooks/                           # NEW
├── 01_btc_eda.ipynb
├── 02_model_comparison.ipynb
└── 03_holdout_evaluation.ipynb

reports/                             # NEW, tracked (FR-009a)
├── figures/  tables/  dev/  manifests/  holdout/

docs/
├── report/final_report.template.md  # NEW, hand-written prose + markers
└── final_report.md                  # NEW, rendered

tests/
├── analysis/                        # NEW
│   ├── conftest.py                  # tmp analysis.yaml, synthetic BTC-like series spanning the cutoff
│   ├── test_settings.py  test_guard.py  test_labels.py  test_stats.py  test_eda.py
│   ├── test_diagnostics.py  test_comparison.py  test_manifest.py  test_holdout.py
│   ├── test_figures.py  test_artifacts.py  test_report.py
│   └── test_leakage.py              # dev-path cutoff + perturbation; holdout refusals read no data
└── notebooks/                       # NEW
    ├── test_static.py               # fast: FR-006 cell rules
    └── test_execute.py              # slow: nbclient runs all three on the quick profile, offline

requirements.txt                     # + matplotlib, ipykernel, nbformat, nbclient, tabulate
CLAUDE.md                            # roadmap status 009; architecture note for src/analysis and reports/
```

**Structure Decision**: single project. A new `src/analysis/` layer sits above `validation` and
`strategy` and beside `app`. It imports from `data`, `models` (registry only), `validation` and
`strategy`, and never from `app`. Nothing imports `src.analysis` except notebooks and its tests.

### Layer and data flow

```text
configs/analysis.yaml ─► settings ─┬─► eda ───────────► stats ─► artifacts ─► reports/{figures,tables}
                                   ├─► diagnostics ───► stats ─┘
                                   ├─► comparison (walk_forward, backtest_comparison) ─► reports/dev
                                   ├─► manifest.freeze ─────────────────────────────► reports/manifests
                                   └─► holdout.run_holdout (final_evaluation, backtest) ─► reports/holdout
guard.require_dev_mode ── first call in eda / diagnostics / comparison / manifest.freeze
report.render_report: docs/report/*.template.md + reports/tables/*.md ─► docs/final_report.md
```

## Implementation Phases (input to /speckit-tasks)

1. **Setup**: add the dependencies, `configs/analysis.yaml`, the `reports/` skeleton (`.gitkeep`),
   the `src/analysis` package skeleton, errors, settings with tests, and the shared
   `tests/analysis/conftest.py`.
2. **Foundational**: `guard`, `labels`, `artifacts` with tests. These block every story.
3. **US1 (P1)**: `stats` and `eda` with the fast verdict tests, the EDA leakage tests, the EDA
   figures, then notebook 01.
4. **US2 (P2)**: `diagnostics`, `comparison` (including save/load round-trip, failure capture and
   parity with direct `walk_forward`), `manifest` (fingerprint stability, versioning, diff paths),
   the development figures, then notebook 02.
5. **US3 (P3)**: `holdout`, covering check order, reload, force, incomplete runs and run records,
   plus the holdout figures, then notebook 03.
6. **US4 (P4)**: `report` render with the missing-marker and missing-image errors, the report
   template, and the final render.
7. **Polish**: the notebook static and execution tests, the 200-rep slow stats tests, a `CLAUDE.md`
   update, the full `pytest` run, the real report-profile run (author), committing the outputs,
   and switching the mode back to `dev`.

## Post-Design Constitution Re-check

- **II**: the design adds a dev-mode guard on top of the loader's own truncation, and keeps every
  holdout path behind three checks done in a fixed order before data access. Both are tested with
  fetcher call counts. ✅
- **III**: diagnostics read `fitted_` and `standardized_innovations()` only (R2). ✅
- **V**: the manifest fingerprint makes the frozen configuration exact (R5). The quick profile is
  re-rooted to `data/processed/quick` so it cannot overwrite report numbers. ✅
- **VI**: the static notebook test enforces it (R9). ✅
- **VII**: every new module has a test module listed above. ✅

Gate passes. No Complexity Tracking entries.

## Complexity Tracking

None.
