# Tasks: significance, interval calibration, cost sensitivity

- [X] T001 Methods and tests: `src/validation/significance.py`, `tests/validation/test_significance.py`
- [X] T002 Settings: `configs/significance.yaml` with validation in `load_significance_settings`
- [X] T003 Analysis module and CLI: `src/analysis/significance.py`, `tests/analysis/test_significance.py`
- [X] T004 Run on the saved results: `reports/tables/{dev,holdout}_{dm,coverage}`, `dev_cost_sensitivity`, `dev_break_even`, `reports/figures/dev_cost_sensitivity_h1.png`
- [X] T005 Report: section 5 and 6 subsections, conclusion, reproduce step; `tests/analysis/test_report.py` contract names
- [X] T006 Findings: verdicts and tables in `src/app/findings.py`; tests; fixtures; `docs/ui/real/findings.png`
- [X] T007 Gates: pytest, web typecheck/lint/test/build/e2e
