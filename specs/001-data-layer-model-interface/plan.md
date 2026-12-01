# Implementation Plan: Data Layer & Unified Model Interface

**Branch**: `001-data-layer-model-interface` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/001-data-layer-model-interface/spec.md`

## Summary

This feature builds the leakage-safe data foundation that every later feature depends on. It
covers six things:

1. **Download and cache.** Download daily OHLCV data for the 10 guideline assets and 4 factor
   tickers from yfinance. The raw data is cached as Parquet with a coverage record, so only the
   missing ranges are ever re-fetched.
2. **Clean and compute returns.** Clean each series with these rules:
   - a missing target close is never forward-filled;
   - a spike that reverses the next day is corrected;
   - any other jump is flagged but kept.

   Then compute log returns.
3. **Build the feature panel.** The panel follows the target's own calendar. Factors are computed
   on their own calendars, then attached with a default one-bar lag through a backward as-of
   join, and forward-filled for at most 4 days. Each filled or unavailable value is flagged.
4. **Enforce the holdout.** A fixed-date holdout lock is applied at the public loader.
5. **Train-window transforms.** Provide a minimal fit/transform scaler.
6. **Model contract.** Define `BaseForecaster` with `fit(train_df)` and `predict(test_df)`
   returning a standard forecast DataFrame. Ship a conformance check that includes a
   perturbation leakage test, plus a `NaiveForecaster` reference model.

## Technical Context

**Language/Version**: Python 3.12 (existing `.venv`)

**Primary Dependencies**:
- pandas, numpy
- yfinance
- pyarrow, the Parquet cache engine (new, see research R2)
- PyYAML
- pytest for development

arch, statsmodels, PyTorch and Streamlit are not needed by this feature.

**Storage**: local files.
- `data/raw/{slug}.parquet` plus `{slug}.meta.json` for the raw cache.
- `data/holdout_access.log` (JSON lines).

Both are gitignored.

**Testing**: pytest.
- Fixture-backed `FakeFetcher` for offline tests.
- `@pytest.mark.network` for live tests, excluded by default.

**Target Platform**: macOS and Linux, single local user.

**Project Type**: single Python project (a library under `src/`, consumed later by notebooks and
the Streamlit app).

**Performance Goals**: a cached `load_series` or `build_panel` call for about 10 years of daily
data takes under 1 s (SC-002).

**Constraints**:
- No network access in unit tests.
- No data on or after the holdout cutoff in `dev` mode.
- No look-ahead in any panel column.

**Scale/Scope**: 14 tickers. Each covers at most about 15 years of daily bars, which is roughly
5.5k rows for BTC.

All Technical Context items are resolved. See [research.md](./research.md), R1–R10.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Gate | Pre-design | Post-design |
|---|---|---|---|
| I. Guideline Fidelity | All 10 tickers, both targets, user-chosen date range | ✅ FR-001/002/011 | ✅ `assets.yaml` has exactly 10 assets; `TARGET_COLUMN` maps both targets |
| II. Leakage Prevention (NN) | Train-window-only transforms; purge gap; locked holdout; no look-ahead | ✅ FR-016/018–020 | ✅ `StandardScaler` fits only on what is passed to it; lagged backward as-of join; trailing windows; `HoldoutPolicy` in the public loader. The purge gap belongs to the splitter (a future feature) and the contract supports it through `horizon`. The spike-reversal correction is reviewed in research R5. |
| III. Unified Interface (NN) | `fit(train_df)` / `predict(test_df)` → standard DataFrame | ✅ FR-021–026 | ✅ `contracts/forecaster.md` and `check_conformance` |
| IV. Transaction Costs (NN) | Backtests include costs | N/A (no backtest in this feature) | N/A |
| V. Reproducibility & Config (NN) | Seeds; YAML parameters; asset-class annualization | ✅ FR-027 | ✅ 3 YAML files and `set_seed`; asset class stored for later annualization |
| VI. Logic in `src/` | No pipeline logic in notebooks | ✅ | ✅ All code lives in `src/data`, `src/models`, `src/config.py` and `src/seed.py` |
| VII. Tests & Leakage Tests (NN) | Every module tested; time-sensitive code has leakage tests | ✅ | ✅ One test module per source module. Leakage tests cover panel lag and rolling windows, the holdout, the scaler and the forecaster perturbation check. |

**Result**: PASS. Nothing is listed under Complexity Tracking.

**R5 review (resolved in clarification)**: correcting a spike that reverses the next day uses
the next bar. The user chose to keep the correction as the default but always retain
`close_raw`. Downstream code can choose `price_source="raw"` for a strictly real-time-faithful
series (FR-009a).

**Holdout mode** is read from configuration only, and the UI cannot override it (FR-019a).

## Project Structure

### Documentation (this feature)

```text
specs/001-data-layer-model-interface/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── data_api.md
│   ├── forecaster.md
│   └── config_schema.md
├── checklists/requirements.md
└── tasks.md             # created by /speckit-tasks
```

### Source Code (repository root)

```text
configs/
├── assets.yaml          # 10 assets + 4 factors
├── data.yaml            # cache, cleaning, panel, holdout
└── experiment.yaml      # seed, horizon

src/
├── __init__.py
├── config.py            # YAML → frozen dataclasses + validation (ConfigError)
├── seed.py              # set_seed()
├── data/
│   ├── __init__.py
│   ├── errors.py
│   ├── assets.py        # registry, alias resolution
│   ├── fetch.py         # Fetcher protocol, YFinanceFetcher
│   ├── _cache.py        # Parquet + meta, coverage gaps, atomic write (internal)
│   ├── cleaning.py      # missing/≤0 handling, jump detection, spike-reversal, QualityReport
│   ├── holdout.py       # HoldoutPolicy, access log
│   ├── factors.py       # factor transforms, lagged as-of join, ffill limit, rolling vol
│   ├── transforms.py    # FittedTransform, StandardScaler
│   └── loader.py        # load_series(), build_panel() — public entry points
└── models/
    ├── __init__.py
    ├── base.py          # BaseForecaster, NotFittedError, check_conformance
    └── naive.py         # NaiveForecaster (reference)

tests/
├── conftest.py          # FakeFetcher, synthetic OHLCV builders, tmp config/cache dirs
├── fixtures/            # small CSVs (BTC 7d, FX weekday, SPX with holiday, CL with ≤0)
├── test_config.py
├── test_seed.py
├── data/
│   ├── test_errors.py
│   ├── test_assets.py
│   ├── test_fetch.py        # offline: monkeypatched yfinance
│   ├── test_cache.py
│   ├── test_cleaning.py
│   ├── test_holdout.py
│   ├── test_factors.py      # leakage: lag, as-of, trailing windows
│   ├── test_transforms.py   # leakage: scaler params invariant to test data
│   ├── test_loader_series.py
│   ├── test_loader_cache.py
│   ├── test_loader_panel.py
│   └── test_live_download.py   # @pytest.mark.network
└── models/
    ├── test_base.py         # conformance check catches a deliberately leaky model
    └── test_naive.py

pyproject.toml           # pytest config (pythonpath, network marker, default -m)
requirements.txt
```

**Structure Decision**: this is a single project that follows the layout in `CLAUDE.md` and the
constitution. The feature fills in `src/data/` and the shared `src/models/base.py`.
`src/validation`, `src/strategy` and `src/app` are left to later features.

## Complexity Tracking

No violations.
