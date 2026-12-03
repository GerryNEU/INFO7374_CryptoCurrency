# Feature Specification: Volatility-Targeted Position Sizing

**Feature Branch**: `012-vol-target-sizing`

**Created**: 2026-12-02

**Status**: Implemented

**Input**: Issue GerryNEU/INFO7374_CryptoCurrency#23: "Size positions by forecast volatility
instead of using sign-only positions (±1 / 0)." Builds on #17 (spec 011, PR #27).

## Why

Section 7 of the report lists "no position sizing by forecast confidence or volatility" as a
limitation and "volatility-targeted position sizing from GARCH's `σ_t`" as an extension.
`src/strategy/signals.py` uses only the sign of the forecast.

## Clarifications

- **Rule.** `size_k = min(target_vol / (σ̂_k · √A), max_leverage)`, where `A` is the asset's
  annualization factor (`backtest.yaml → annualization`). The sized decision `s_k · size_k`
  replaces `s_k` in the staggered sleeves, so with `h` sleeves the exposure stays within
  `[−max_leverage, max_leverage]`. The bound holds per sleeve and for the total. For `h > 1` the
  total is not bounded by the sign-only total, because opposite sleeves of different size no longer
  cancel. (Codex review)
- **Which σ̂.** `vol_source: forecast` uses the forecast's own `sigma`. The value for target row
  `d` was made at `k = d − h`, so it is placed at decision row `k`. This needs the log-return
  target, because a price-target `sigma` is in price units. `vol_source: ewma` uses the RiskMetrics
  EWMA of the closes with the #17 baseline settings (`configs/volatility.yaml`). Row `k` uses log
  returns up to row `k`, and the seed uses only returns at or before the first decision row (or
  the first row with a return, if that is later). It works for any model, including direction
  classifiers.
- **Missing σ̂.** A decision without a volatility forecast goes flat and is counted in
  `n_missing_vol_days`. This includes decisions before the EWMA has its first return; the
  backtest does not fail. (Codex review)
- **Manifest.** Under `vol_target` with `vol_source: ewma`, the EWMA settings it uses
  (`ewma_lambda`, `ewma_init_obs`) are part of the fingerprint. (Codex review)
- **Replay.** `src/analysis/sizing.py` loads prices from the saved grid's own start date, not the
  current `comparison_start`, so replaying a saved grid gives the same history. (Codex review)
- **Unchanged.** A signal on day `t` trades at `t + 1`, as before. Fills, sleeves, missing-forecast
  policy and buy-and-hold are unchanged. Costs scale with `|Δposition|` because the engine already
  charges `c · traded`.
- **Default and manifest.** `sizing: sign` is the default and reproduces the 007 ledgers exactly
  (same columns; the `size` column is added only under `vol_target`). While `sizing: sign`, the
  sizing keys are left out of the 009 manifest fingerprint, so the frozen manifest shows no new
  drift.
- **Holdout.** Results are reported on development data only.

## User Story 1 - Compare sign-only and vol-targeted sizing (P1)

The analyst runs `python -m src.analysis.sizing`. The saved 009 walk-forward forecasts are
backtested again (no refit) under sign, vol-target with the EWMA and vol-target with the model's
own `σ`, gross and net, next to unsized and vol-targeted buy-and-hold.

**Acceptance**

1. Positions stay within the leverage cap at every horizon.
2. Sizes use no future data: perturbing later `sigma` values or later closes leaves earlier sizes
   and positions unchanged.
3. `sizing: sign` gives the same ledger as before this feature, and the sign rows of the new table
   equal the 009 trading table.
4. Gross and net results are reported for each sizing, with buy-and-hold, on development data.

## Out of scope

- Sizing by forecast confidence (class probabilities, interval width).
- UI knobs for sizing. The app passes `backtest.yaml`'s sizing through unchanged.
- Leverage above 1 in the report runs, and a target-vol sweep.
