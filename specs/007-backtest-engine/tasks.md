---

description: "Task list for feature 007 backtest-engine"
---

# Tasks: Backtest Engine

**Input**: Design documents from `specs/007-backtest-engine/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/backtest_api.md,
contracts/config_schema.md, quickstart.md

**Tests**: Required. Constitution VII mandates a test module per `src/` module and a dedicated
leakage test; the spec's success criteria (SC-001 … SC-005, SC-007) are test-defined. Write each
story's tests first and confirm they fail before implementing.

**Organization**: Tasks are grouped by user story so each story can be implemented and tested on its
own.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on unfinished tasks)
- **[Story]**: User story the task belongs to (US1 … US4)
- Notation (decision row `k = d − h`, `s_k`, `P_t`, `E_t`, `g_t`, `Δ_t`) is defined in research.md.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Config file and empty packages.

- [X] T001 Create `configs/backtest.yaml` exactly as in contracts/config_schema.md (cost 0.001, long_short, band 0.0, close_next, flat, rf 0.0, min_days 60, annualization 7d: 365 / weekday: 252).
- [X] T002 [P] Create packages `src/strategy/__init__.py` (docstring only for now) and `tests/strategy/__init__.py`.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Settings, errors, result types, the `open_raw` column and test helpers that every story
uses.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T003 [P] Write `tests/strategy/test_settings.py`: the real `configs/backtest.yaml` loads into `BacktestSettings` with the defaults in data-model.md; each failure in contracts/config_schema.md raises `ConfigError` whose message starts with `backtest.yaml: <key>:` — missing key, unknown key, negative `cost_per_side` (data-model.md BacktestSettings.cost_per_side), negative `dead_band` (BacktestSettings.dead_band), bad `signal_mode` / `fill` / `missing_forecast` choices (BacktestSettings.signal_mode, BacktestSettings.fill, BacktestSettings.missing_forecast), `min_days` < 2 or a bool (BacktestSettings.min_days), `annualization` missing the `weekday` key or with a value < 1 (BacktestSettings.annualization); `with_overrides(fill="open_next")` returns a validated copy and rejects bad values; `annualization_factor("BTC-USD") == 365` and `annualization_factor("EURUSD=X") == 252` (also via alias `JPY=X`); editing the YAML factor changes the result. Write the YAML edits into the temp config dir from `tests/conftest.py`.
- [X] T004 [P] Implement `src/strategy/errors.py` with `BacktestError(ValueError)`.
- [X] T005 Implement `src/strategy/settings.py`: frozen `BacktestSettings` with every field validated per its canonical rule — data-model.md BacktestSettings.cost_per_side, BacktestSettings.signal_mode, BacktestSettings.fill, BacktestSettings.dead_band, BacktestSettings.missing_forecast, BacktestSettings.risk_free_rate, BacktestSettings.min_days, BacktestSettings.annualization — `load_backtest_settings(config_dir=None)` following the `src/app/settings.py` pattern (`resolve_config_dir`, required/unknown key checks, `ConfigError("backtest.yaml: …")`), the check that every `calendar` in `load_config().assets` has an `annualization` key (research R8), `with_overrides(**kw)`, and `annualization_factor(ticker, settings=None) -> int` via `resolve_asset(ticker).calendar`, raising `ConfigError` naming the asset and calendar when unmapped. No numeric literals for costs or factors. Make T003 pass.
- [X] T006 [P] Implement `src/strategy/results.py`: frozen dataclasses `BacktestDescription` (every field in data-model.md BacktestDescription, `to_dict()` with ISO dates and JSON-ready values, one-line `__str__` like `RunDescription`), `BacktestResult` (description, ledger, summary) and `BacktestComparison` (table, results, baseline_label), all `eq=False` where they hold DataFrames.
- [X] T007 [P] Pass the provider open through in `src/data/cleaning.py` as a new `open_raw` column (unchanged, not spike-corrected, float64; absent if the raw frame has no `open`), placed after `close_raw`; add a module docstring line saying so (research R7). Update `tests/data/test_loader_series.py` `BASE` to include `open_raw` and add an assertion that `open_raw` equals the fixture's raw open while `close` may differ on a corrected spike. Check that no model reads `open_raw` (`grep -rn open_raw src/models` returns nothing).
- [X] T008 [P] Write `tests/strategy/conftest.py` helpers: `price_frame(closes, opens=None, calendar="7d", start="2024-01-01")` returning a frame with `close` and `open_raw` on a 7-day or weekday index; `forecast_series(prices, values, horizon, first_target)` placing `y_pred` values on target dates; `make_wf_result(prices, forecast, target, horizon, model="m", evaluation="walk_forward")` building a minimal `WalkForwardResult` (records with `fold, y_true, y_pred, scored`; a `RunDescription` with `fold_spec={"scheme": "expanding", ...}`) for the higher-level API tests.

**Checkpoint**: settings load, `open_raw` exists, result types and test helpers ready.

---

## Phase 3: User Story 1 - Backtest one model's out-of-sample forecasts (Priority: P1) 🎯 MVP

**Goal**: Forecasts → directions → staggered-sleeve exposure → t+1 fills → gross return, cost, net
return and equity in a daily ledger, with a gross/net summary of the non-annualized measures.

**Independent Test**: A ≥ 20-day hand-worked synthetic case (entry, exit, flip, hold, gap) matches
the engine's ledger to 1e-12 for h = 1 and h = 5 under both fills; perturbing data after day *t*
changes nothing at or before *t*.

### Tests for User Story 1 ⚠️

> Write these first and confirm they fail.

- [X] T009 [P] [US1] Write `tests/strategy/test_signals.py` (research R2, R3, R6): implied move is `y_pred` for `log_return` and `log(y_pred / C_k)` for `price` (with `C_k` the close at the decision row `d − h`, not `d − 1`, checked with h = 5); sign rule; `|m| == dead_band` gives 0 (spec FR-003, data-model.md BacktestSettings.dead_band); `long_only` maps −1 to 0 (BacktestSettings.signal_mode); non-positive `y_pred` or `C_k` for price → missing; `flat` policy gives 0 for missing decisions, `hold` repeats `s_{k−h}` recursively and leaves never-decided sleeves at 0 (BacktestSettings.missing_forecast); exposure equals the rolling mean over *h* with the right shift for `close_next` (`P_t` uses `s_{t−h−1}..s_{t−2}`) and `open_next` (`E_t` uses `s_{t−h}..s_{t−1}`) (BacktestSettings.fill); h = 1 reduces to `s_{t−2}` / `s_{t−1}`; exposure ramps 1/h, 2/h, … over the first *h* days and stays in [−1, 1].
- [X] T010 [P] [US1] Write `tests/strategy/test_engine.py` hand-worked cases (SC-001): build a 24-day price path and a forecast sequence with an entry, a hold, a long→short flip, an exit to flat and a 3-day gap with no forecasts; compute the expected ledger by hand in the test (explicit small arithmetic, not by calling engine helpers) for (h=1, close_next), (h=1, open_next), (h=5, close_next), (h=5, open_next); assert every ledger column in data-model.md Ledger matches to 1e-12. Also assert the ledger invariants from data-model.md Ledger (`net == gross − cost`, `equity_net == cumprod(1 + net)`, `|position| <= 1`, `trade` sums to 0 so the first entry and last exit are charged) and that a flip with cost 0.001 costs `0.002 · (1 + g)`.
- [X] T011 [P] [US1] Write the remaining engine tests in `tests/strategy/test_engine.py`: cost 0 ⇒ net == gross column-wise and `total_return` equal (SC-003); with the default cost, `equity_net[-1] == Π(1+g)(1 − c·|Δ|)` (SC-003); undefined-return days (a non-positive previous close, as on CL=F) force exposure 0 that day with `gross_return == 0`, charge the exit at the non-positive close `C_{t−1}` and the re-entry at the next fill point (under both fills), change nothing before `t−1` (no look-ahead), are flagged `flag_undefined_return` and counted in the description (spec Edge Cases, research R6); a missing/non-positive open under `open_next` fills at the close, `flag_open_fallback` set and counted; `open_next` without `open_raw` → `BacktestError`; forecast dates not in `prices`, a first decision row before the price start, or fewer than `min_days` days → `BacktestError` (data-model.md BacktestSettings.min_days); identical inputs give identical ledgers (FR-019); `backtest(make_wf_result(...))` equals `run_backtest` on the same `y_pred` and fills `model`, `validation_scheme` and `evaluation` from the `RunDescription`, for both `walk_forward` and `final_holdout` evaluations.
- [X] T012 [P] [US1] Write `tests/strategy/test_leakage.py` (FR-007, SC-002, contracts/backtest_api.md guarantee 1): for h ∈ {1, 5, 10} × fill ∈ {close_next, open_next} × target ∈ {price, log_return} and several cut rows *t*, perturb every price at rows `> t` (close and `open_raw`) and every forecast decided at rows `>= t` (target rows `>= t + h`) with random noise; assert `position, trade, gross_return, cost, net_return, equity_gross, equity_net` at rows `<= t` are bit-identical. Add a negative control showing that perturbing a forecast decided at `t − 1` does change row `t` or `t + 1`.

### Implementation for User Story 1

- [X] T013 [US1] Implement `src/strategy/signals.py`: `implied_move(forecast, prices, target, horizon)` indexed by decision row, `directions(move, settings)` (band per data-model.md BacktestSettings.dead_band, mode per BacktestSettings.signal_mode, missing per BacktestSettings.missing_forecast: NaN→0 under `flat`, stride-*h* forward fill under `hold`, vectorized by grouping on `k mod h`), and `exposure(signal, horizon, fill)` returning the held exposure series per research R3, with the shift set by data-model.md BacktestSettings.fill and the result bounded by data-model.md Ledger.position (`|position| <= 1`). Make T009 pass.
- [X] T014 [US1] Implement `src/strategy/engine.py` `run_backtest(forecast, prices, *, asset, target, horizon, settings=None, meta=None)`: validate inputs (contracts/backtest_api.md), define the span (first fill row → last target row), compute exposure via `signals`, undefined-return handling (research R6: strategy forced flat, `g_t = 0`, exit at the observed non-positive close `C_{t−1}`, re-entry at the next fill point; NaN close in the span → `BacktestError`) and open-fallback handling (R6), gross returns per fill rule (R4), trades and costs with `cost = c·|Δ|·(1+g)` including first entry and final exit (R5), equity columns, flag columns, and the ledger with exactly the columns of data-model.md Ledger, honouring its invariants (Ledger.position in [−1, 1]; Ledger.net_return = Ledger.gross_return − Ledger.cost; Ledger.equity_net = cumprod(1 + Ledger.net_return)); fewer than data-model.md BacktestSettings.min_days days raises `BacktestError` (buy-and-hold columns filled in US3; leave them out of the column list until T024). Return a `BacktestResult` with a `BacktestDescription` (counts of missing-forecast, undefined-return and open-fallback days; `meta` defaults "unknown").
- [X] T015 [US1] Implement `backtest(result, prices, *, settings=None)` in `src/strategy/engine.py`: take `result.records["y_pred"]`, `description.target/horizon/asset/model/evaluation` and `fold_spec["scheme"]`, then call `run_backtest`. Make T010–T012 pass.
- [X] T016 [US1] Implement the non-annualized measures in `src/strategy/performance.py` (research R9; data-model.md PerformanceSummary): `total_return`, `max_drawdown`, `turnover`, `n_rebalance_days`, `exposure_share`, `mean_abs_exposure`, `hit_rate` (NaN with no exposure days), `total_cost`, `n_days`; build the summary frame with columns `strategy_net`, `strategy_gross` and wire it into `run_backtest`. Add `tests/strategy/test_performance.py` cases for these measures on small hand-computed return series, including NaN for undefined values (division by zero, no exposure days, non-positive final equity; FR-014).
- [X] T017 [US1] Re-export `run_backtest`, `backtest`, `BacktestResult`, `BacktestDescription`, `BacktestError`, `BacktestSettings`, `load_backtest_settings` from `src/strategy/__init__.py` with `__all__`.

**Checkpoint**: single-model backtests with exact ledgers and leakage guarantees. MVP.

---

## Phase 4: User Story 2 - Annualized, asset-aware performance summary (Priority: P1)

**Goal**: Annualized return, volatility, Sharpe and Calmar from the asset's calendar factor.

**Independent Test**: The same daily stream backtested as BTC-USD and as EURUSD=X differs exactly by
the configured factors; editing the factor changes results; an unmapped calendar fails clearly.

### Tests for User Story 2 ⚠️

- [ ] T018 [P] [US2] Add to `tests/strategy/test_performance.py` (spec clarification 5, research R9): `annual_return == eq^(N/n) − 1`, `annual_vol == std(ddof=1)·√N`, `sharpe == mean(r − rf/N)/std·√N` with rf 0 and rf 0.05 (data-model.md BacktestSettings.risk_free_rate), `calmar == annual_return / max_drawdown`; std 0 → Sharpe NaN; max drawdown 0 → Calmar NaN; final equity ≤ 0 → annual return NaN.
- [ ] T019 [P] [US2] Add to `tests/strategy/test_engine.py` (SC-004, US2 scenarios): identical returns on a BTC-USD-labelled and a EURUSD=X-labelled run give `annual_vol` ratio √(365/252) and Sharpe ratio √(365/252); the description records `annualization_factor` and `calendar`; editing `annualization.7d` in the temp `backtest.yaml` changes BTC results with no code change; a temp `assets.yaml`/`backtest.yaml` pair with an unmapped calendar raises `ConfigError` naming the asset and calendar (data-model.md BacktestSettings.annualization).

### Implementation for User Story 2

- [ ] T020 [US2] Add `annual_return`, `annual_vol`, `sharpe`, `calmar` to `src/strategy/performance.py`, taking the factor as an argument (no literals), and have `run_backtest` pass `annualization_factor(asset, settings)` and record `annualization_factor`, `calendar`, `risk_free_rate` in the description. Make T018–T019 pass.

**Checkpoint**: summaries are comparable across assets.

---

## Phase 5: User Story 3 - Benchmark and labelled run report (Priority: P2)

**Goal**: Buy-and-hold over the same days (gross and net), a complete description, and CSV/JSON
exports that round-trip.

**Independent Test**: Benchmark spans the same days with exactly two cost charges; every FR-015
field is present; exports re-read to the same numbers.

### Tests for User Story 3 ⚠️

- [ ] T021 [P] [US3] Add buy-and-hold tests to `tests/strategy/test_engine.py` (FR-013, research R10): benchmark ledger rows equal the strategy's days; exposure 1 throughout; exactly two non-zero cost entries (first and last day) under both fills, also on a CL=F-style path with undefined-return days; `buy_hold_gross.total_return == C_T/C_{fill} − 1` for close fill on a path without undefined days; on an undefined-return day the benchmark keeps exposure 1, `bh_gross_return == 0` and no cost, while the strategy is forced flat (spec FR-013, research R10); summary columns are `strategy_net, strategy_gross, buy_hold_net, buy_hold_gross` (data-model.md PerformanceSummary).
- [ ] T022 [P] [US3] Add report tests to `tests/strategy/test_engine.py` (SC-005, FR-015): `description.to_dict()` contains every field of data-model.md BacktestDescription, none empty for a `backtest()` run; `evaluation` reflects `walk_forward` vs `final_holdout` input; under `open_next`, `notes` mentions that open prices are not spike-corrected; `str(description)` names asset, model, dates, scheme, fill and cost.
- [ ] T023 [P] [US3] Write `tests/strategy/test_export.py` (FR-017, contracts/backtest_api.md Exports): `ledger_csv` has a leading ISO `date` column and re-reads (`pd.read_csv`) to a frame equal to the ledger at full precision; `summary_json` parses, holds `description` and `summary`, writes NaN as `null`, and rebuilds a summary frame equal to the original (NaN-aware).

### Implementation for User Story 3

- [ ] T024 [US3] Add the buy-and-hold columns (data-model.md Ledger `bh_*`) to `run_backtest` in `src/strategy/engine.py`, reusing the same gross/cost functions with constant exposure 1; buy-and-hold is exempt from forced flat (zero return, no extra cost on undefined-return days, research R10), and add the `buy_hold_*` summary columns. Fill `notes` for `open_next`. Make T021–T022 pass.
- [ ] T025 [US3] Implement `src/strategy/export.py` with `ledger_csv(result) -> str` and `summary_json(result) -> str`; re-export both from `src/strategy/__init__.py`. Make T023 pass.

**Checkpoint**: results are benchmarked, labelled and exportable.

---

## Phase 6: User Story 4 - Compare several models on one backtest footing (Priority: P3)

**Goal**: One call backtests every model in a `ComparisonResult` and returns a leaderboard table.

**Independent Test**: Two synthetic forecast sets plus the baseline give one row each plus
`buy_and_hold`, identical spans, and rows equal to single-model backtests.

### Tests for User Story 4 ⚠️

- [ ] T026 [P] [US4] Write `tests/strategy/test_compare.py` (FR-018, research R11): build a `ComparisonResult` from two `make_wf_result` results plus a baseline-labelled one; `backtest_comparison` table rows are the labels in input order, then `buy_and_hold`; columns are `<measure>_net` and `<measure>_gross` for the headline measures (data-model.md BacktestComparison.table); each model row equals `backtest()` on that result; `results` holds each `BacktestResult`; mixed horizons or different spans → `BacktestError`; `baseline_label` carried over.

### Implementation for User Story 4

- [ ] T027 [US4] Implement `src/strategy/compare.py` `backtest_comparison(comparison, prices, *, settings=None) -> BacktestComparison` and re-export it from `src/strategy/__init__.py`. Make T026 pass.

**Checkpoint**: the 008 leaderboard has its data source.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [ ] T028 [P] Add an all-assets test in `tests/strategy/test_engine.py` (SC-007): for each of the 11 tickers in `configs/assets.yaml`, run `run_backtest` on a synthetic price frame on that asset's calendar (and on the `cl_negative` fixture for CL=F) and assert it completes and uses `annualization[calendar]`.
- [ ] T029 [P] Add a network-marked end-to-end test `tests/strategy/test_e2e_network.py` (`@pytest.mark.network`) following quickstart.md step 2 on a short BTC-USD range with `garch` and `kalman` (log_return, h = 1): rows, identical `n_days`, net ≤ gross total return.
- [ ] T030 Run quickstart.md step 3 timing by hand (five years of BTC forecasts, one and five models) and note the measured times in `specs/007-backtest-engine/quickstart.md` (SC-006).
- [ ] T031 [P] Update `CLAUDE.md`: add a "Strategy layer" bullet under Architecture Conventions (public API, `configs/backtest.yaml`, fill rules, sleeves, `open_raw`), add `backtest.yaml` to the configs comment in Directory Structure, and set roadmap row 007 Status to "Done".
- [ ] T032 Run `pytest` (fast offline suite) and `pytest -m network tests/strategy` and fix any failures; confirm `grep -rnE "\b(252|365|0\.001)\b" src/strategy` finds no literals.

---

## Dependencies & Execution Order

### Phase dependencies

- **Setup (Phase 1)** → **Foundational (Phase 2)** → user stories.
- **US1 (Phase 3)** depends on Foundational only. It is the MVP.
- **US2 (Phase 4)** depends on US1 (`run_backtest`, `performance.py`).
- **US3 (Phase 5)** depends on US1; independent of US2 except that T024 and T020 both edit
  `run_backtest` (do them sequentially).
- **US4 (Phase 6)** depends on US1 (`backtest`); best after US2/US3 so the table has all measures.
- **Polish (Phase 7)** after all stories.

### Within each story

Tests first (fail) → implementation → re-run tests. `signals.py` before `engine.py`; `engine.py`
before `performance.py` wiring; exports after the summary is complete.

### Parallel opportunities

- T002 alongside T001.
- Foundational: T003, T004, T006, T007, T008 in parallel; T005 after T003/T004.
- US1 tests T009–T012 in parallel (T010 and T011 share a file: write them in one sitting or in
  sequence).
- US2 tests T018/T019 in parallel; US3 tests T021–T023 in parallel (T021/T022 share a file).
- Polish T028, T029, T031 in parallel.

## Parallel Example: User Story 1

```text
Task: "T009 [US1] signals tests in tests/strategy/test_signals.py"
Task: "T010 [US1] hand-worked ledger tests in tests/strategy/test_engine.py"
Task: "T012 [US1] leakage tests in tests/strategy/test_leakage.py"
```

## Implementation Strategy

### MVP first (User Story 1)

1. Phases 1–2.
2. Phase 3 (US1): exact ledgers, costs, leakage test.
3. Stop and validate: `pytest tests/strategy` and the hand-worked case.

### Incremental delivery

1. US1 → single-model gross/net ledger (MVP).
2. US2 → annualized, cross-asset comparable summaries.
3. US3 → benchmark, report fields, exports.
4. US4 → multi-model leaderboard for 008.
5. Polish → all-assets test, network smoke test, timing, CLAUDE.md.

Commit after each phase, as in 006.
