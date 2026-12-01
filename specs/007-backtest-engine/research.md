# Research: Backtest Engine (007)

All spec clarifications are already resolved (spec → Clarifications). This file records the design
decisions that turn them into an engine. Notation used throughout:

- Rows of the price frame are indexed by position `0..n-1` on the asset's own calendar.
- `C_t`, `O_t`: close and open of row *t*. `R_t = C_t / C_{t-1} − 1` (close-to-close simple return).
- A forecast record at target row `d` with horizon `h` is **decided** at row `k = d − h`
  (`src/models/base.py`: a forecast at row *i* uses rows `<= i − h`; `runner._reference` uses the
  same positional shift).
- `s_k ∈ {−1, 0, +1}`: the direction of the forecast decided at row *k*.
- `c`: cost rate per side.

## R1. Where the engine lives and what it consumes

- **Decision**: New package `src/strategy/` with a pure-pandas/NumPy engine. Inputs are a
  `WalkForwardResult` (from `walk_forward`, `compare_models().results[...]` or `final_evaluation`)
  and the cleaned price frame the result was computed on. A lower-level `run_backtest()` takes a
  plain forecast series instead, so hand-worked tests do not have to build a `WalkForwardResult`.
- **Rationale**: `final_evaluation` already returns a `WalkForwardResult`, so walk-forward and holdout
  inputs share one path (clarification 4). `RunDescription` already carries asset, model, target,
  horizon, fold spec and `evaluation`, which covers most of FR-015. The engine never calls the loader,
  so it cannot reach the holdout (FR-001).
- **Alternatives**: taking a `BaseForecaster` and running validation inside the engine (rejected:
  duplicates 002 and couples the engine to model fitting); taking only `records` (rejected: loses the
  description and price history before the first test row, which the price-target reference needs).

## R2. Implied move and signal (FR-002, FR-003)

- **Decision**: `m_k = y_pred` for log-return models; `m_k = log(y_pred / C_k)` for price models,
  where `C_k` is the close in the supplied price frame at the decision row. Then
  `s_k = sign(m_k)` if `|m_k| > dead_band`, else 0; in `long_only` mode negatives become 0.
  A non-positive `y_pred` or `C_k` for a price model makes the forecast **missing** (R6).
- **Rationale**: one unit for both targets (clarification 3). `C_k` is the last price known at
  decision time and is the same column the model was trained on.
- **Alternatives**: comparing to `C_{d−1}` (rejected: for h > 1 that is in the future of the
  decision).

## R3. Staggered sleeves (FR-006)

- **Decision**: the strategy position is the rolling mean of the last *h* decided directions,
  shifted by the fill delay:
  - close fill (`close_next`): exposure over return day *t* is `P_t = (1/h) Σ_{k=t−h−1}^{t−2} s_k`
    (decided at *k*, filled at `C_{k+1}`, held for *h* return days `k+2..k+h+1`);
  - open fill (`open_next`): exposure from the open of *t* to the open of *t+1* is
    `E_t = (1/h) Σ_{k=t−h}^{t−1} s_k` (decided at *k*, filled at `O_{k+1}`).
  Computed with one rolling sum over `s` (O(n)). Sleeves that have not yet received a decision count
  as 0, so exposure ramps up over the first *h* days.
- **Rationale**: exactly the clarified rule; with *h* = 1 it reduces to `P_t = s_{t−2}` /
  `E_t = s_{t−1}`. Equal 1/h weights on capital at rebalance time; the sum is netted (R5).
- **Alternatives**: tracking each sleeve's own equity (drifting weights). Rejected: path-dependent,
  harder to hand-verify, and the spec defines the position as the sum of fixed 1/h sleeves.

## R4. Daily gross return under each fill rule (FR-004, FR-009)

- **Decision**:
  - close fill: `g_t = P_t · R_t`.
  - open fill: overnight `a_t = E_{t−1} · (O_t / C_{t−1} − 1)`, intraday `b_t = E_t · (C_t / O_t − 1)`,
    `g_t = (1 + a_t)(1 + b_t) − 1`. The newly entered fraction earns only open-to-close on its fill
    day; unchanged exposure earns close-to-close, as the spec's assumption states.
- **Rationale**: simple returns times position is the true P&L for short and fractional exposure
  (clarification 2).
- **Leakage**: both formulas use only `s_k` with `k <= t−1` (open) or `k <= t−2` (close) for day *t*'s
  exposure. The leakage test perturbs prices and forecasts strictly after row *t* and asserts
  positions, trades and returns up to row *t* (inclusive of the trade decided on day *t* being
  **not** visible before *t+1*) are unchanged.

## R5. Costs and the net-return identity (FR-008, FR-009)

- **Decision**: trades happen at fill points. Let `Δ_t` be the absolute change in exposure traded on
  day *t* (close fill: `|P_{t+1} − P_t|` at `C_t`; open fill: `|E_t − E_{t−1}|` at `O_t`). Day *t*'s
  equity factor is `(1 + g_t)(1 − c·Δ_t)`. Record `cost_t = c · Δ_t · (1 + g_t)` so that
  `net_t = g_t − cost_t` holds exactly and `equity_net_t = Π(1 + net)`.
- **First and last day**: exposure before the first backtest day and after the last day is 0, so the
  first entry and the final exit are charged. For open fill, the last day additionally pays
  `c·|E_T|` for the exit at `C_T`, folded into the same day's cost.
- **Zero-cost comparison (FR-010)**: gross columns *are* the zero-cost run (cost 0 ⇒ net = gross,
  SC-003). They are always reported next to net and labelled "gross (zero cost)". No separate run is
  needed.
- **Alternatives**: `net = g − cΔ` with equity drift ignored (rejected: compounding would then not
  match the ledger exactly).

## R6. Missing forecasts, gaps and undefined returns (Edge Cases, FR-020)

- **Decision**:
  - The backtest span is every price row from the first fill row of the first forecast through the
    last forecast's target row. Rows in that span without a forecast are **missing**.
  - Policy `flat` (default): `s_k = 0`. Policy `hold`: `s_k = s_{k−h}` (the same sleeve keeps its last
    direction), applied recursively; a sleeve with no earlier decision stays 0. Gaps between
    walk-forward test windows are handled by the same policy (flat by default, which is what the
    spec's gap edge case describes).
  - A day *t* whose simple return is undefined (`C_{t−1} <= 0`; a bad open is handled by the open
    fallback below) has strategy exposure forced to 0 for that day. No P&L is booked (`g_t = 0`). The
    forced exit happens at `C_{t−1}` — the moment the non-positive close is observed, under both fill
    rules, so it uses no later data — and the re-entry at the next regular fill point after day *t*
    (`C_t` for close fill, `O_{t+1}` for open fill). Both are ordinary `Δ` trades; costs are a fraction
    of equity, so no price is needed. A NaN close inside the span raises `BacktestError` (the cleaned
    series has no such rows, so this only guards hand-built inputs). This happens on CL=F in April 2020. Counted as `n_undefined_return_days`.
    Buy-and-hold is exempt (R10).
  - Missing or non-positive open on day *t* under `open_next`: that day's trade fills at `C_t`
    instead, so `a_t = E_{t−1} · R_t` and `b_t = 0` (the old exposure is held all day, the new one
    starts at the close). Counted as `n_open_fallback_days`.
- **Rationale**: never invent a forecast or a return; always report how many days were affected.

## R7. Open prices (FR-004 open rule)

- **Decision**: `clean_series` passes the provider open through unchanged as a new column
  `open_raw`. It is not spike-corrected, and the report says so when `fill: open_next`. The models
  do not read it (they use `target_column` only), so existing forecasts are unaffected. The loader
  column test (`tests/data/test_loader_series.py`) is updated.
- **Rationale**: the cleaned series currently drops `open`, so the open rule has no input without
  this. Naming it `open_raw` mirrors `close_raw` and signals that it is uncleaned.
- **Alternatives**: correcting open spikes with the close rule (rejected: out of scope, and the
  reversal test is defined on close-to-close returns); reading raw cache files from the engine
  (rejected: breaks "engine never loads data").

## R8. Annualization (FR-012, US2)

- **Decision**: `configs/backtest.yaml → annualization` maps each calendar in `CALENDARS`
  (`7d`, `weekday`) to periods per year (365, 252). The factor is looked up from
  `resolve_asset(ticker).calendar`. A calendar missing from the mapping raises `ConfigError` naming
  the asset and calendar; the settings loader also checks that every calendar used in
  `assets.yaml` is mapped. No numeric factor appears in `src/`.
- **Rationale**: the calendar field already encodes the trading week; futures use `weekday` in
  `assets.yaml`.

## R9. Performance measures (FR-011, FR-014, clarification 5)

- **Decision**: computed per return stream (strategy gross, strategy net, buy-and-hold gross, net):
  total return `Π(1+r) − 1`; annualized return `(Π(1+r))^(N/n) − 1`; annualized vol
  `std(r, ddof=1)·√N`; Sharpe `mean(r − rf/N) / std(r, ddof=1) · √N`; max drawdown
  `max(1 − eq / cummax(eq))` with eq starting at 1; Calmar `ann_return / max_dd`. Plus turnover
  `Σ Δ`, `n_rebalance_days` (Δ > 0), exposure share (`|P| > 0`), mean `|P|`, hit rate over non-zero
  exposure days (`g > 0`), total cost `Σ cost`. Undefined values (std 0, max_dd 0, no exposure days,
  equity ≤ 0 for the power) are NaN, rendered "undefined". Fewer than `min_days` rows raises
  `BacktestError`.
- **Rationale**: standard conventions the graders recognise; NaN rather than 0/inf per FR-014.

## R10. Buy-and-hold benchmark (FR-013)

- **Decision**: exposure 1 over exactly the strategy's backtest days, same fill rule, entry charged on
  the first fill and exit on the last day — exactly two cost charges. It is **not** forced flat on
  undefined-return days: it keeps exposure 1, books `bh_gross_return = 0` for that day and pays no
  extra cost (spec FR-013, Edge Cases).

## R11. Multi-model comparison (FR-018, US4)

- **Decision**: `backtest_comparison(ComparisonResult, prices)` backtests every label (naive baseline
  included), checks that all have the same horizon and backtest span, and returns one table:
  rows = labels + `buy_and_hold`, columns = net and gross measures. Each row equals the single-model
  result (tested).

## R12. Exports (FR-017)

- **Decision**: ledger → CSV (one row per day, ISO dates), summary + description → JSON (NaN →
  `null`), mirroring 006's CSV/JSON exports. A round-trip test re-reads both and compares numbers.

## R13. Performance (SC-006)

- **Decision**: fully vectorized; no per-day Python loop except the `hold` policy's forward fill by
  stride *h* (vectorized via grouping rows by `k mod h`). Five years of daily rows is ~1.8k rows;
  target well under 1 s per model. A timing test is not added to the fast suite; the quickstart
  measures it.
