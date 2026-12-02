# Implementation Plan: Volatility Forecast Evaluation

**Branch**: `011-volatility-forecast-eval` | **Spec**: [spec.md](spec.md) | **Issue**: #17

## Summary

Make the two baselines ordinary forecasters that output `sigma`, so they reuse `walk_forward`
and its fold plans unchanged. A new scorer turns the `sigma` column of each
`WalkForwardResult.records` into a variance forecast and compares it with `y_true ** 2`.

## Design

| Piece | File | Notes |
|---|---|---|
| Baselines and config loader | `src/models/volatility.py` | `RollingVarianceForecaster` (`rolling_var`), `EwmaVarianceForecaster` (`ewma`). `fit` keeps the training returns; `predict` runs the recursion over train + test and reads the one-step forecast at origin `i - h`. A missing return is skipped (rolling) or holds the state (EWMA). The EWMA seed is the mean squared return of the first `ewma_init_obs` training returns. |
| Losses | `src/validation/metrics.py` | `variance_mae`, `qlike`. |
| Scoring | `src/validation/volatility.py` | `compare_volatility` mirrors `compare_models` (shared plan, baselines always added). `volatility_table` checks the results share target, horizon and folds, keeps the common rows, and builds the per-model and per-fold tables. |
| Analysis entry point | `src/analysis/volatility.py` | `run_volatility_eval` loads each asset's development frame (`load_dev_frame`, dev-mode guard inside) from `comparison_start`, builds the configured models through the registry, and saves the table and chart. `python -m src.analysis.volatility`. |
| Settings | `configs/volatility.yaml` | `baselines` (window 20, lambda 0.94, seed 20 obs, min 20 obs) and `evaluation` (assets, horizons, models, reference). |

### Constitution check

- **II Leakage.** The baselines fit nothing on test rows; row `i` uses returns up to `i - h`
  (dedicated perturbation tests, also run on GARCH). Data comes from `load_dev_frame` only.
- **III Interface.** The baselines return only `y_pred` and `sigma`, both declared columns.
- **V Configuration.** Every number is in `configs/volatility.yaml`.
- **Locked holdout and manifest.** `analysis.yaml` and the registry are untouched, so
  `current_settings()` and the active manifest fingerprint do not change.

### Why the baselines are not registered

`src/analysis/settings.py` treats every registry key as a grid model, and the registry tests
expect every forecaster to support both targets. The naive baseline in `compare_models` is
already built directly, and the variance baselines follow that precedent.
