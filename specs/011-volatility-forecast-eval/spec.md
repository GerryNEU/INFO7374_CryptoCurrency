# Feature Specification: Volatility Forecast Evaluation

**Feature Branch**: `011-volatility-forecast-eval`

**Created**: 2026-12-02

**Status**: Implemented

**Input**: Issue GerryNEU/INFO7374_CryptoCurrency#17: "Score volatility forecasts directly. Add
rolling-window and EWMA variance baselines, plus the QLIKE loss, so GARCH's `sigma` can be
evaluated." Chosen in the vote on #24.

## Why

The report concludes that GARCH's value "lies in `sigma` and the prediction intervals", and that
it is useful for volatility, not direction. Nothing in the pipeline tests that claim:
`src/validation/metrics.py` scores only `y_pred` (RMSE, MAE, MAPE, directional accuracy), and
GARCH's `y_pred` for log returns is the constant `mu`. This feature scores the `sigma` column.

## Clarifications

- **Target.** Only the `log_return` target is scored. For the price target GARCH's `sigma` is a
  price-unit log-normal standard deviation, which has no simple realized counterpart.
- **What is forecast.** For test row `i` at horizon `h`, GARCH's `sigma` is the one-day volatility
  of row `i` given information up to row `i - h`. The baselines forecast the same quantity, and
  the realized proxy is the squared log return of row `i`. Every horizon in {1, 5, 10} is scored.
- **Second moment.** `r^2` measures `E[r^2] = sigma^2 + mu^2`, not the centred variance. Every
  model is scored on `sigma^2 + y_pred^2`. The baselines assume a zero mean (`y_pred = 0`), as in
  the issue, and GARCH's `mu^2` (about 1e-6 a day) is added, so the comparison is exact rather
  than approximate. (Codex review)
- **Raw prices.** The default spike correction decides whether day `t` was a one-day spike from
  the close of `t + 1`, so corrected returns leak one day of future information into every
  forecast origin. The evaluation loads `price_source: raw` (`configs/volatility.yaml`). On the
  current development data the correction changes no return in any of the five coins, so the
  published numbers are the same either way. The 009 grid still uses `corrected`. Changing that
  is out of scope here because it would move the frozen manifest. (Codex review)
- **Holdout.** The final holdout (2026-06-01 on) was read once in spec 009. New results are
  reported on development data only, as for the direction classifiers.
- **Assets.** Crypto-only scope (PR #25): BTC-USD, ETH-USD, SOL-USD, BNB-USD, XRP-USD. The issue's
  "optionally gold and FX" is replaced by the other in-scope coins.

## User Scenarios & Testing

### User Story 1 - Score GARCH's volatility forecasts against simple baselines (P1)

The analyst runs `python -m src.analysis.volatility`. For each configured asset and horizon,
GARCH, a 20-day rolling variance and a RiskMetrics EWMA (lambda = 0.94) run on the same
walk-forward folds (`configs/validation.yaml`). The analyst gets one table with variance MAE and
QLIKE per model on identical target dates, the difference from the EWMA reference, and the share
of folds each model wins, plus a chart of BTC's forecast volatility.

**Acceptance**

1. All models are scored on the same rows: a row counts only if every model has a finite,
   positive variance forecast and the actual return exists.
2. Each baseline forecast at origin `t` uses returns up to `t` only. Perturbing later rows does
   not change it, and the input prices are raw (no correction that looks at `t + 1`).
3. The run refuses to start outside `holdout.mode: dev` and never reads holdout rows.
4. The frozen 009 manifest is not affected: no fingerprinted setting changes.

## Requirements

- **FR-001** Two variance baselines, rolling and EWMA, implement the unified forecaster contract
  (`y_pred` = 0, `sigma` = forecast volatility). They support the `log_return` target only, pass
  `check_conformance`, and are not registered (so they stay out of the UI and the 009 grid).
- **FR-002** `variance_mae(y, p)` and `qlike(y, p) = mean(log p + y / p)`. They score only rows
  with a non-missing `y` and reject non-positive or non-finite forecasts on those rows.
- **FR-003** `compare_volatility(models, df, asset=...)` runs the given models and both baselines
  on one fold plan and returns per-model and per-fold scores.
- **FR-004** Baseline settings and the evaluation grid (assets, horizons, models, reference) live
  in `configs/volatility.yaml`, not in code.
- **FR-005** Results are saved as `reports/tables/dev_volatility.{csv,md}` with the standard label
  line, and as `reports/figures/dev_volatility_btc_h1.png`.

## Out of scope

- Statistical tests of the loss difference (e.g. Diebold-Mariano) and realized measures from
  intraday data.
- Using the volatility forecasts in trading. That is issue #23 (volatility-targeted position
  sizing), which builds on this feature.
