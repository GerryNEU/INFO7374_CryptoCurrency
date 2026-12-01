---

description: "Task list for 001 Data Layer & Unified Model Interface"
---

# Tasks: Data Layer & Unified Model Interface

**Input**: Design documents from `specs/001-data-layer-model-interface/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: REQUIRED. Constitution Principle VII (NON-NEGOTIABLE) requires pytest tests for every
module, plus dedicated leakage tests for time-split code. Test tasks come before the
implementation they cover and must FAIL first.

**Organization**: tasks are grouped by user story from spec.md. Story labels keep the spec's
numbering. Phases run in priority order:

1. US1 (P1)
2. US2 (P1)
3. US4 (P1)
4. US5 (P1)
5. US3 (P2)

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependencies on incomplete tasks).
- **[Story]**: US1–US5 from spec.md.
- Paths are relative to the repository root.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: create the package skeleton, dependencies and test configuration.

- [X] T001 Create the package skeleton:
  - empty `src/__init__.py`, `src/data/__init__.py` and `src/models/__init__.py`
  - empty `tests/__init__.py`, `tests/data/__init__.py` and `tests/models/__init__.py`
  - the `tests/fixtures/` directory
- [X] T002 [P] Create `requirements.txt` with pandas, numpy, yfinance (>=0.2.54), pyarrow, PyYAML
  and pytest, as listed in research.md R2 and R10.
- [X] T003 [P] Create `pyproject.toml`:
  - project metadata;
  - `[tool.pytest.ini_options]` with `pythonpath=["."]`, a `network` marker, and
    `addopts="-m 'not network'"`, as in research.md R10.
- [X] T004 [P] Check that `.gitignore` covers `data/` (raw cache and `holdout_access.log`), and
  add `.pytest_cache/` if it is missing, in `.gitignore`.
- [X] T005 [P] Update `CLAUDE.md` before any code is written, so implementation follows constitution v2.0.0 (constitution governance):
  - the model interface becomes `fit(train_df)` / `predict(test_df)`;
  - add the purge gap, holdout lock, transaction-cost and notebook rules to match constitution
    v2.0.0;
  - add `configs/data.yaml` and `configs/experiment.yaml` and the `price_source` /
    holdout-mode notes.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: config, errors, the asset registry, the fetcher seam, the holdout truncation and the
shared test fixtures. Every story depends on these. The holdout lock is foundational because
Constitution II forbids any development code path from reaching holdout data, even temporarily.

**⚠️ CRITICAL**: no user-story work can begin until this phase is complete.

### Config files

- [X] T006 [P] Create `configs/assets.yaml` with the 10 assets and 4 factors exactly as in
  contracts/config_schema.md. The fields are:
  - `Asset.ticker`, `Asset.name`, `Asset.asset_class`, `Asset.calendar`, `Asset.has_volume`
    and `Asset.aliases` (data-model.md);
  - `Factor.key`, `Factor.ticker`, `Factor.transform` and `Factor.lag` (data-model.md).
- [X] T007 [P] Create `configs/data.yaml` and `configs/experiment.yaml` exactly as in
  contracts/config_schema.md. They must include `holdout.cutoff: 2026-06-01` and
  `holdout.mode: dev`, which are `Holdout Policy.cutoff` and `Holdout Policy.mode` in
  data-model.md.

### Tests first

- [X] T008 [P] Write `tests/test_config.py`. It must cover the following:
  - the valid configs load;
  - each validation rule in contracts/config_schema.md raises `ConfigError` naming the file and
    key. The rules are:
    - not exactly 10 assets;
    - duplicate ticker, alias or factor key;
    - `lag < 0`, `horizon < 1` or `jump_k <= 0`;
    - a bad `holdout.mode`;
    - a non-date `cutoff`.
  - `load_config(config_dir=...)` reads from a temporary directory.
- [X] T009 [P] Write `tests/test_seed.py`. It checks that calling `set_seed(42)` twice gives
  identical draws from `random` and `numpy`, and that the call does not fail when torch is
  absent.
- [X] T010 [P] Write `tests/data/test_assets.py`. It must cover the following:
  - `list_assets()` returns the 10 assets;
  - `resolve_asset("JPY=X")` returns `USDJPY=X`;
  - an unknown ticker raises `UnknownAssetError`;
  - FX assets have `has_volume=False` and BTC has `calendar="7d"`.

  The cited fields are `Asset.aliases`, `Asset.has_volume` and `Asset.calendar` in
  data-model.md.
- [X] T011 [P] Write `tests/data/test_holdout.py` for the truncation core. In `dev` mode it must
  check that:
  - a range that crosses the cutoff is truncated to `date < cutoff`, and
    `truncated_by_holdout` is True;
  - a range entirely on or after the cutoff raises `HoldoutViolationError`;
  - `fetch_end(end)` returns `min(end, cutoff − 1 day)` in `dev` mode and `end` in `final_eval`
    mode (spec FR-018).

  The cited field is `Holdout Policy.cutoff` in data-model.md.

- [X] T012 [P] Write `tests/data/test_fetch.py`, offline: monkeypatch `yfinance.download`. It must
  check that `YFinanceFetcher`:
  - passes `end + 1 day`, `auto_adjust=False` and `multi_level_index=False`;
  - renames the columns to the `Raw Price Record` columns (data-model.md);
  - normalizes a tz-aware index to a tz-naive index named `date`;
  - flattens a MultiIndex column frame if one is returned anyway;
  - raises `DataUnavailableError` naming the ticker and range on an empty frame or a provider
    exception.

  This covers Constitution VII for `src/data/fetch.py`.
- [X] T013 [P] Write `tests/data/test_errors.py`. It checks that every error in
  contracts/data_api.md exists, subclasses a common `DataLayerError` (or `ValueError` for
  `ConfigError`), and carries the message passed to it.

### Implementation

- [X] T014 [P] Implement `src/data/errors.py`:
  - a base class `DataLayerError(Exception)`;
  - `UnknownAssetError`, `InvalidDateRangeError`, `HoldoutViolationError`,
    `DataUnavailableError` and `NotFittedError`, all subclassing `DataLayerError`;
  - `ConfigError`, subclassing `ValueError`;
  - each with the conditions from contracts/data_api.md.
- [X] T015 Implement `src/config.py`:
  - frozen dataclasses `AssetCfg`, `FactorCfg`, `CleaningCfg`, `PanelCfg`, `HoldoutCfg`,
    `DataCfg`, `ExperimentCfg` and `Config`;
  - `load_config(config_dir="configs") -> Config`;
  - every validation rule from contracts/config_schema.md.

  The enum fields are validated against data-model.md: `Asset.asset_class`, `Asset.calendar`,
  `Factor.transform` and `Holdout Policy.mode`.
- [X] T016 [P] Implement `src/seed.py: set_seed(seed: int)`. It seeds `random` and `numpy`, and
  `torch` only if it can be imported (research.md R10).
- [X] T017 Implement `src/data/assets.py`: `list_assets()` and `resolve_asset()`, backed by
  `load_config()`. Alias uniqueness follows `Asset.aliases` in data-model.md.
- [X] T018 [P] Implement `src/data/fetch.py`:
  - a `Fetcher` Protocol with an inclusive `end`;
  - `YFinanceFetcher` that calls `yf.download` with `interval="1d"`, `auto_adjust=False`,
    `actions=False`, `progress=False`, `multi_level_index=False` and `end+1 day`;
  - renaming the columns to `open, high, low, close, adj_close, volume`;
  - normalizing the index to a tz-naive index named `date`;
  - raising `DataUnavailableError` when the provider returns an empty frame.

  This follows research.md R1. The column names are `Raw Price Record` columns in
  data-model.md.
- [X] T019 Implement `src/data/holdout.py`:
  - a `HoldoutPolicy` built from `HoldoutCfg`, with `apply(df, ticker, start, end) ->
    (df, truncated: bool)`;
  - the mode is read from config only, with no override argument.
  - `fetch_end(end)` clamps download ranges in `dev` mode (research.md R2 and R7).

  This follows research.md R7. The cited fields are `Holdout Policy.cutoff` and
  `Holdout Policy.mode` in data-model.md. The `final_eval` access log is added in US5.
- [X] T020 Write `tests/conftest.py` with these fixtures:
  - `FakeFetcher`: records its calls and serves frames from `tests/fixtures/*.csv`;
  - `tmp_config_dir`: copies `configs/` into a temporary directory and allows overrides such as
    `holdout.mode` and `cache_dir`;
  - `synthetic_ohlcv(n, calendar, seed)`: a builder for random OHLCV frames.
- [X] T021 [P] Create the CSV fixtures in `tests/fixtures/`:
  - `btc_7d.csv`: about 120 days of calendar-day data, including one spike that reverses the
    next day and one large move that does not reverse;
  - `eurusd_weekday.csv`: weekdays only, with zero volume;
  - `spx_weekday_holiday.csv`: weekdays with one US holiday;
  - `cl_negative.csv`: contains a `close <= 0` row;
  - `eth_late_start.csv`: starts later than the BTC fixture;
  - `factor_long_gap.csv`: contains a gap of more than 4 days.

**Checkpoint**: `pytest tests/test_config.py tests/test_seed.py tests/data/test_assets.py
tests/data/test_holdout.py tests/data/test_fetch.py tests/data/test_errors.py` passes.

---

## Phase 3: User Story 1 - Load a clean daily series for any guideline asset (Priority: P1) 🎯 MVP

**Goal**: `load_series(ticker, start, end)` returns a cleaned price and log-return table with a
quality report, for all 10 assets.

**Independent Test**: with `FakeFetcher`, each fixture asset loads. Log returns equal the
differences of log closes. The spike is corrected and the non-reverting move is only flagged.
Weekday assets have no weekend rows. The quality report lists every action with its date and
rule.

### Tests for User Story 1 ⚠️ (write first, must fail)

- [X] T022 [P] [US1] Write `tests/data/test_cleaning.py`. It must cover the following:
  - **Missing close.** It is dropped with reason `missing_close` and never forward-filled
    (FR-007).
  - **`close <= 0`.** The price row is kept; `log_return` is NaN on that row and the next, with
    reason `log_return_undefined`.
  - **Duplicate dates.** The last row is kept.
  - **Jump detection.** The dispersion window covers past bars only, needs at least
    `jump_min_periods` bars, and uses `jump_k`.
  - **Spike-reversal.** The close is replaced by the prior close, `flag_corrected` is set, and
    `QualityReport.corrected` holds an entry with the original and new close.
  - **Non-reverting jump.** `flag_jump` is set and the value is unchanged.
  - **Last bar.** The final bar of a series is never corrected; it can only be flagged as a
    jump (spec Edge Cases).
  - **No-look-ahead check.** Appending future rows does not change the jump detection result
    for any bar at or before *t−1*, because the correction at *t* may only use *t+1*.

  The cited fields are `Clean Series.close`, `Clean Series.flag_jump`,
  `Clean Series.flag_corrected` and `Data Quality Report.corrected` in data-model.md.
- [X] T023 [P] [US1] Write `tests/data/test_loader_series.py`. It must cover the following:
  - `load_series` with `FakeFetcher` returns columns `close`, `close_raw`, `log_return`,
    `flag_jump`, `flag_corrected`, plus `volume` only when the asset has volume;
  - `close_raw` equals the provider value;
  - with `price_source="raw"`, `close` equals `close_raw` and `log_return` is recomputed on it;
  - a start date before the first available data gives the actual start in the report;
  - `start > end` raises `InvalidDateRangeError`;
  - an unknown ticker raises `UnknownAssetError`;
  - the end date is inclusive.

  The cited fields are `Clean Series.close_raw`, `Clean Series.log_return` and
  `Clean Series.volume` in data-model.md, together with contracts/data_api.md guarantee 5.

### Implementation for User Story 1

- [X] T024 [US1] Implement `QualityReport` as a dataclass in `src/data/cleaning.py`. It holds
  every field of `Data Quality Report` in data-model.md:
  - `ticker`, `requested_start`, `requested_end`, `actual_start`, `actual_end`, `n_rows`;
  - `truncated_by_holdout`, `dropped`, `corrected`, `jumps`, `filled`, `unavailable`.

  Every list entry carries a date and a rule or reason (SC-006).
- [X] T025 [US1] Implement `clean_series(raw_df, cfg: CleaningCfg, price_source) ->
  (DataFrame, QualityReport)` in `src/data/cleaning.py`. Follow research.md R5 and R6:
  - sort the rows and remove duplicate dates;
  - drop missing closes;
  - handle `close <= 0`;
  - detect jumps with a trailing MAD;
  - correct spike-reversals only when `price_source="corrected"`;
  - keep `close_raw`;
  - recompute `log_return` from the selected close.

  This produces `Clean Series.close`, `close_raw`, `log_return`, `flag_jump` and
  `flag_corrected` (data-model.md).
- [X] T026 [US1] Implement `load_series` in `src/data/loader.py`. Follow contracts/data_api.md,
  with no cache yet. The function:
  - resolves the asset;
  - validates the dates;
  - calls `fetcher.fetch`, which defaults to `YFinanceFetcher`;
  - applies `HoldoutPolicy`;
  - runs `clean_series`;
  - drops `volume` when `Asset.has_volume` is false and records it in
    `QualityReport.unavailable`;
  - fills in the report's actual span and `truncated_by_holdout`.

  The cited fields are `Asset.has_volume`, `Clean Series.volume` and
  `Data Quality Report.unavailable` in data-model.md.

**Checkpoint**: US1 works offline. `pytest tests/data/test_cleaning.py
tests/data/test_loader_series.py` passes.

---

## Phase 4: User Story 2 - Reuse cached raw data instead of re-downloading (Priority: P1)

**Goal**: raw data is cached in Parquet files, so repeat and sub-range requests make zero
fetches. A wider range fetches only the missing head or tail. `refresh=True` forces a fresh
download.

**Independent Test**: with `FakeFetcher` and a temporary `cache_dir`:

- the second identical call makes zero fetches;
- a sub-range request makes zero fetches;
- a wider range fetches only the missing interval;
- `refresh` re-fetches;
- a failed fetch leaves the cache file unchanged.

### Tests for User Story 2 ⚠️

- [X] T027 [P] [US2] Write `tests/data/test_cache.py`. It must cover the following:
  - the slug mapping (e.g. `EURUSD=X` becomes `EURUSD_X`, `^GSPC` becomes `GSPC`);
  - the Parquet file and the `.meta.json` file are written together, and the meta holds
    `ticker`, `covered_start`, `covered_end`, `fetched_at` and `yfinance_version`;
  - coverage gap computation for the head, the tail, both, and none;
  - merges where newer rows win;
  - an atomic write (temporary file plus rename) leaves the old file intact when the fetcher
    raises;
  - rows dated on or after today (UTC) are never written.

  The cited fields are the `Raw Price Record` meta fields and invariants in data-model.md.
- [X] T028 [P] [US2] Write `tests/data/test_loader_cache.py`. It checks the loader's call
  counts on `FakeFetcher`:
  - a repeat call makes 0 fetches;
  - a sub-range request makes 0 fetches;
  - a wider range makes exactly 1 fetch, covering only the missing span;
  - `refresh=True` re-fetches the full range;
  - in `dev` mode, no fetch call requests an end date on or after the holdout cutoff, even when
    the user asks for data up to today (spec FR-018);
  - after a `dev` load, switching the temporary config to `final_eval` triggers exactly one
    fetch, which covers only the holdout tail;
  - a cached load of about 5.5k rows takes under 1 s (SC-002). Measure the median of 3 runs
    and fail only above 1 s, to keep the test stable across machines.

### Implementation for User Story 2

- [X] T029 [US2] Implement `src/data/_cache.py`. Follow research.md R2. Its implementation covers
  these fields of `Raw Price Record` in data-model.md: the columns, the meta fields
  (`Raw Price Record.covered_start`, `.covered_end`, `.fetched_at`, `.yfinance_version`) and
  the no-today-row invariant. It provides:
  - `slug(ticker)`;
  - `read(ticker) -> (df, meta) | None`;
  - `missing_intervals(meta, start, end)`;
  - `merge_and_write(ticker, new_df, start, end)`, which writes atomically, drops rows dated on
    or after today (UTC), and keeps the **fetched** coverage as the meta range. When the end was
    clamped by `HoldoutPolicy.fetch_end`, `covered_end` is the clamped date, not the user's
    requested end. That way, switching to `final_eval` later fetches the holdout tail;
  - `invalidate(ticker)`.
- [X] T030 [US2] Integrate the cache into `load_series` in `src/data/loader.py`:
  - read the cache;
  - clamp the fetch end with `HoldoutPolicy.fetch_end`, and pass the clamped end to
    `merge_and_write` as the coverage end;
  - fetch only the missing intervals, or everything when `refresh=True`;
  - merge and write;
  - slice the requested range;
  - then apply the existing holdout and cleaning steps.

  The cache directory comes from `DataCfg.cache_dir`.

**Checkpoint**: US1 and US2 both pass, and repeat runs are served from the cache.

---

## Phase 5: User Story 4 - A single model contract shared by GARCH, Kalman, RNN and LSTM (Priority: P1)

**Goal**: provide `BaseForecaster`, `check_conformance` (including the perturbation leakage test)
and the `NaiveForecaster` reference, as defined in contracts/forecaster.md.

**Independent Test**: `NaiveForecaster` passes `check_conformance` for both targets and for
`horizon` in {1, 3}. A deliberately leaky test model, one that peeks at `test_df` row *t*, fails
the perturbation check.

### Tests for User Story 4 ⚠️

- [X] T031 [P] [US4] Write `tests/models/test_base.py`. It must check that:
  - `BaseForecaster` cannot be instantiated directly;
  - an invalid `target` or a `horizon < 1` raises `ValueError`;
  - `from_config(target, exp_cfg)` sets `horizon` from `ExperimentCfg.horizon` (FR-024);
  - `check_conformance` catches each of these violations:
    - an output index different from `test_df.index`;
    - an extra column;
    - missing `attrs`;
    - `predict` before `fit` not raising `NotFittedError`;
    - mutation of `test_df`;
    - a **leaky model** that reads `test_df` at row *t*, caught by the perturbation test.

  The cited fields are the `Forecast Table` index, `y_pred`, `sigma`/`lower`/`upper` and
  `attrs` in data-model.md.
- [X] T032 [P] [US4] Write `tests/models/test_naive.py`. It checks that:
  - `NaiveForecaster` passes `check_conformance` with `target` in {"price", "log_return"} and
    `horizon` in {1, 3};
  - `y_pred[t]` equals the target value at position `i − horizon`, falling back to the last
    training value for the first `horizon` rows.

### Implementation for User Story 4

- [X] T033 [US4] Implement `src/models/base.py`:
  - `Target`, `TARGET_COLUMN` and `OPTIONAL_COLUMNS`;
  - abstract `BaseForecaster(target, horizon, **hyperparams)` with `fit`, `predict` and
    `is_fitted`;
  - a helper `_finalize_output(df)` that enforces the `Forecast Table` schema and `attrs`
    (data-model.md);
  - a `from_config(target, exp_cfg=None, **hyperparams)` classmethod that reads the horizon from
    `ExperimentCfg` (FR-024; contracts/forecaster.md);
  - re-export `NotFittedError` from `src/data/errors.py`.
- [X] T034 [US4] Implement `check_conformance(model, train_df, test_df, *, n_probe=5)` in
  `src/models/base.py`. It enforces checks 1–4 of contracts/forecaster.md. The perturbation step
  replaces every `test_df` row at position `i − horizon + 1` or later with random noise (seeded
  with `ExperimentCfg.seed` through `set_seed`) and compares `y_pred.iloc[i]` within a tolerance of 1e-12.
- [X] T035 [US4] Implement `NaiveForecaster` in `src/models/naive.py`. It uses the
  information-set rule from contracts/forecaster.md.

**Checkpoint**: the model contract is frozen. The GARCH, Kalman, RNN and LSTM features can now be
specified against it in parallel.

---

## Phase 6: User Story 5 - Holdout protection and leakage-safe transforms by default (Priority: P1)

**Goal**:
- `final_eval` mode is unlocked only through config, and every access is logged;
- truncation is visible to callers;
- `StandardScaler` fits only on the frame passed to it.

**Independent Test**:
- in `dev` mode, `load_series` up to "today" stops before 2026-06-01, and the report flags it;
- with a temporary config set to `holdout.mode: final_eval`, holdout rows are returned and one
  JSON line is appended to the access log;
- scaler parameters are identical after the test data is changed arbitrarily.

### Tests for User Story 5 ⚠️

- [X] T036 [P] [US5] Extend `tests/data/test_holdout.py`. It must check that:
  - `final_eval` through `tmp_config_dir` returns rows on or after the cutoff;
  - each access appends `{ts, ticker, start, end}` to `access_log`;
  - `load_series` has **no** `mode` parameter (the test inspects its signature, as FR-019a
    requires).

  The `build_panel` checks for the same rules are in T041.

  The cited fields are `Holdout Policy.mode` and `Holdout Policy.access_log` in data-model.md.
- [X] T037 [P] [US5] Write `tests/data/test_transforms.py`. It must check that:
  - `transform` before `fit` raises `NotFittedError`;
  - `fit` on the training data, then `transform` on the test data, gives the z-score computed
    with the training mean and std;
  - **leakage test:** changing the test data leaves `params_` bit-identical;
  - `fit_transform` gives the same result as `fit` followed by `transform`.

### Implementation for User Story 5

- [X] T038 [US5] Extend `src/data/holdout.py` with `final_eval` handling:
  - append a JSON-lines entry to `HoldoutCfg.access_log`, creating the parent directory if
    needed;
  - make sure `load_series` sets `QualityReport.truncated_by_holdout`.

  The cited fields are `Holdout Policy.access_log` and
  `Data Quality Report.truncated_by_holdout` in data-model.md.
- [X] T039 [P] [US5] Implement `src/data/transforms.py`. Follow research.md R8:
  - a `FittedTransform` Protocol;
  - `StandardScaler` with `params_ = {"mean", "std"}`, guarding against `std == 0`;
  - raise `NotFittedError` when `transform` is called before `fit`.

**Checkpoint**: all P1 stories are done. Constitution II enforcement is in place and tested.

---

## Phase 7: User Story 3 - Build a merged feature panel with external factors (Priority: P2)

**Goal**: `build_panel(ticker, start, end)` joins the target with the DXY, VIX, S&P 500 and ETH
factors on the target calendar. Factors get a one-bar lag, a backward as-of join and a forward
fill of at most 4 days, all flagged. The panel also includes the volume and rolling-volatility
features.

**Independent Test**: with the fixtures:
- BTC's Saturday, Sunday and Monday rows carry Friday's SPX, VIX and DXY values, with the
  weekend rows marked `__filled`;
- the EURUSD panel has no weekend rows;
- the long-gap factor is `__unavailable` beyond 4 days;
- ETH is unavailable before it starts;
- there is no look-ahead in any column.

### Tests for User Story 3 ⚠️

- [X] T040 [P] [US3] Write `tests/data/test_factors.py`. It must cover the following:
  - the `log_return` and `level` transforms are computed on the factor's own calendar;
  - the lagged backward as-of join, including the BTC Sat/Sun/Mon → Friday case from US3 #1;
  - `__filled` and `__unavailable` flags, with the `ffill_max_days=4` limit;
  - a late-starting factor gives `__unavailable` and its rows are not dropped;
  - `lag` set per factor;
  - **leakage test:** changing a factor's observations dated after `ref_date(t)` leaves row *t*
    unchanged;
  - **leakage test:** rolling `vol_{w}` at row *t* is unchanged when rows after *t* are changed.
  - **SC-003:** every row and factor is in exactly one of three states: present (not filled),
    filled, or unavailable (NaN with the `__unavailable` flag).

  The cited fields are `Feature Panel.{k}`, `Feature Panel.{k}__filled`,
  `Feature Panel.{k}__unavailable`, `Factor.lag` and `Factor.transform` in data-model.md.
- [X] T041 [P] [US3] Write `tests/data/test_loader_panel.py`. It must check that:
  - the `build_panel` index equals the clean target's dates (FR-013);
  - the EURUSD panel has no weekend rows;
  - the `factors=[...]` subset works;
  - `volume` is absent and reported unavailable for FX;
  - `QualityReport.filled` and `unavailable` are populated;
  - `price_source` propagates to the panel's `close` and `log_return`.
  - `build_panel` has **no** `mode` parameter (FR-019a);
  - in `dev` mode the factor sources are also truncated before the cutoff (FR-018);
  - a range shorter than the largest rolling window gives NaN `vol_{w}`, records the feature in
    `QualityReport.unavailable`, and emits a warning (spec Edge Cases).

### Implementation for User Story 3

- [X] T042 [US3] Implement `src/data/factors.py`. Follow research.md R4:
  - `factor_series(raw_df, transform)`;
  - `attach_factor(target_index, factor_series, lag, ffill_max_days) -> (values, filled,
    unavailable)`, using `pd.merge_asof(direction="backward")` against the reference dates;
  - `rolling_vol(log_return, windows)`, trailing only;
  - `log_volume(volume)`.

  This produces the `Feature Panel` columns and the derived `volume` and `vol_{w}` columns
  (data-model.md).
- [X] T043 [US3] Implement `build_panel` in `src/data/loader.py`, following
  contracts/data_api.md:
  - load the target with `load_series`;
  - load each configured factor through the same cache and holdout path, without the target
    cleaning step;
  - attach the factors with their configured lag;
  - add `vol_{w}`;
  - merge `filled` and `unavailable` into the `QualityReport`.
  - warn and record in `unavailable` when the range is shorter than a rolling window.

**Checkpoint**: all five user stories are independently functional.

---

## Phase 8: Polish & Cross-Cutting Concerns

- [X] T044 [P] Write `tests/data/test_live_download.py`, marked `@pytest.mark.network`. It loads
  all 10 assets for 2023-01-01..2023-12-31 with `YFinanceFetcher` and a temporary cache, then
  checks that the frames are non-empty and that the Parquet and meta files exist (quickstart.md
  §2).
- [X] T045 Run the full offline suite `pytest`, then `pytest -m network
  tests/data/test_live_download.py`, then the manual check in quickstart.md §3. Record any
  deviations in `specs/001-data-layer-model-interface/quickstart.md`.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup and blocks all stories.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on US1, because it edits `load_series` in `src/data/loader.py`.
- **US4 (Phase 5)**: depends only on Foundational. It touches only `src/models/`, so it can run
  in parallel with US1, US2 and US5.
- **US5 (Phase 6)**:
  - T039 (transforms) depends only on Foundational;
  - T036 and T038 depend on US1, because they need `load_series`.
  - US5 no longer tests `build_panel`. Those checks moved to T041 in US3.
- **US3 (Phase 7)**: depends on US2, because factors reuse the cache path, and on US5's holdout
  logging.
- **Polish (Phase 8)**: depends on all stories.

### Within Each Story

Tests are written first and must fail. Then the implementation follows in the listed order.
Tasks that edit `src/data/loader.py` (T026, T030, T043) are sequential.

### Parallel Opportunities

- Phase 1: T002, T003, T004 and T005 can run together.
- Phase 2: the config files (T006, T007) and all tests (T008–T013) can run together. After that,
  T014, T016, T018 and T021 can run together.
- After Phase 2:
  - US4 (T031–T035) and the US5 transforms (T037, T039) can proceed alongside US1.
  - Within each story, the test tasks marked [P] can run together.

---

## Parallel Example: after Phase 2

```bash
# Stream A (data path):
Task: "T022 [US1] tests/data/test_cleaning.py"
Task: "T023 [US1] tests/data/test_loader_series.py"
# Stream B (model contract, independent files):
Task: "T031 [US4] tests/models/test_base.py"
Task: "T032 [US4] tests/models/test_naive.py"
# Stream C (transforms, independent file):
Task: "T037 [US5] tests/data/test_transforms.py"
Task: "T039 [US5] src/data/transforms.py"
```

---

## Implementation Strategy

### MVP First

1. Phase 1 and Phase 2: the holdout truncation is already enforced at this point.
2. Phase 3 (US1): clean series for all 10 assets. **STOP and validate** with the offline tests.
3. Phase 5 (US4): freeze the model contract. This unblocks the four model features.

### Incremental Delivery

US1 → US2 (cache) → US4 (contract) → US5 (final-eval mode + transforms) → US3 (factor panel) →
Polish.

Commit after each task or checkpoint. Every checkpoint must keep `pytest -m "not network"`
green.

---

## Notes

- `[P]` means a different file with no dependency on an incomplete task.
- Data-model field constraints are cited, not copied. data-model.md is canonical.
- Constitution gates are re-checked at every checkpoint. No code may read holdout data in `dev`
  mode, and no transform may be fit outside the training window.
