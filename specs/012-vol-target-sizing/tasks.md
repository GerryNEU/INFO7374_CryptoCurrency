# Tasks: Volatility-Targeted Position Sizing (012)

- [x] T001 Sizing keys in `configs/backtest.yaml` and `BacktestSettings` (validation, `with_overrides`)
- [x] T002 `forecast_vol`, `ewma_vol`, `vol_scale` in `src/strategy/signals.py`
- [x] T003 Engine: sized sleeves, `size` ledger column under `vol_target`, `sigma` passed through `backtest()`
- [x] T004 `BacktestDescription` sizing fields and `str()`
- [x] T005 Manifest: omit sizing keys while `sizing: sign`
- [x] T006 `tests/strategy/test_sizing.py`: cap, no look-ahead (forecast and EWMA), sign unchanged, costs, missing sigma, errors, settings
- [x] T007 `src/analysis/sizing.py` and `tests/analysis/test_sizing.py` (sign rows equal the grid, benchmarks, dev-mode guard, fingerprint)
- [x] T008 Run on the saved development grid; report subsection and section 7 update
- [x] T009 Full `pytest` suite green
