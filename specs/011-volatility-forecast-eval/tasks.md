# Tasks: Volatility Forecast Evaluation (011)

- [x] T001 `configs/volatility.yaml` with `baselines` and `evaluation` blocks
- [x] T002 `src/models/volatility.py`: config loader, `rolling_variance`, `ewma_variance`, both forecasters
- [x] T003 `tests/models/test_volatility.py`: hand values, conformance, sigma leakage (baselines and GARCH), config validation, missing returns
- [x] T004 `variance_mae` and `qlike` in `src/validation/metrics.py`, with hand-value tests in `tests/validation/test_metrics.py`
- [x] T005 `src/validation/volatility.py` (`compare_volatility`, `volatility_table`) and exports in `src/validation/__init__.py`
- [x] T006 `tests/validation/test_volatility.py`: shared rows and folds, direct-computation parity, error cases, GARCH beats both baselines on simulated GARCH data
- [x] T007 `src/analysis/volatility.py` and `tests/analysis/test_volatility.py` (dev-mode guard, outputs)
- [x] T008 Run on development data and save `reports/tables/dev_volatility.*` and `reports/figures/dev_volatility_btc_h1.png`
- [x] T009 Report: add the table and chart to `docs/report/final_report.template.md` and re-render `docs/final_report.md`
- [x] T010 Full `pytest` suite green
