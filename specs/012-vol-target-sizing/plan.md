# Implementation Plan: Volatility-Targeted Position Sizing

**Branch**: `012-vol-target-sizing` | **Spec**: [spec.md](spec.md) | **Issue**: #23

| Piece | File | Notes |
|---|---|---|
| Settings | `configs/backtest.yaml`, `src/strategy/settings.py` | New keys `sizing`, `target_vol`, `max_leverage`, `vol_source` (validated; `with_overrides` accepts them). |
| Volatility per decision row | `src/strategy/signals.py` | `forecast_vol` (sigma by target date → decision row `d − h`), `ewma_vol` (closes, reusing `src.models.volatility.ewma_variance`), `vol_scale`. |
| Engine | `src/strategy/engine.py` | `_sizes` turns the volatility into sizes (0 before the first decision, NaN → flat and counted); `s · size` goes into `sleeve_exposure`. `run_backtest(..., sigma=)`; `backtest()` passes `records["sigma"]` when present. |
| Description | `src/strategy/results.py` | `sizing`, `target_vol`, `max_leverage`, `vol_source`, `n_missing_vol_days` (defaults = sign), shown in `str()`. |
| Manifest | `src/analysis/manifest.py` | Sizing keys are omitted from the fingerprint while `sizing: sign`. |
| Analysis | `src/analysis/sizing.py` | `sizing_table` re-backtests the saved grid (`load_grid`) on the same development frame; `python -m src.analysis.sizing`. |

## Constitution check

- **II No look-ahead.** Sizes at decision row `k` use only `sigma` made at `k` or closes up to `k`
  (tests perturb later values). The `t + 1` execution rule is untouched.
- **IV Costs.** Gross and net are both reported; costs follow `|Δposition|`.
- **V Configuration.** Every sizing number is in `configs/backtest.yaml` (EWMA settings in
  `configs/volatility.yaml`).
