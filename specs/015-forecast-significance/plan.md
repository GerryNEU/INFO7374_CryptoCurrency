# Implementation Plan: significance, interval calibration, cost sensitivity

**Branch**: `015-forecast-significance` | **Spec**: [spec.md](spec.md)

- `src/validation/significance.py`: `diebold_mariano` (squared/absolute loss, Bartlett long-run
  variance with `h − 1` lags, HLN correction, Student-t on `n − 1`), `interval_coverage`, `kupiec_pof`.
- `src/analysis/significance.py`: `dev_results` (`load_grid`), `holdout_results` (`load_holdout` of the
  active manifest's latest completed run), `dm_table` (benchmarks `naive` and `zero`), `coverage_table`
  (level from each model's config), `cost_sensitivity_table` + `break_even_table` (with buy-and-hold),
  `cost_figure`, CLI writing `dev_dm`, `holdout_dm`, `dev_coverage`, `holdout_coverage`,
  `dev_cost_sensitivity`, `dev_break_even` and `dev_cost_sensitivity_h1.png`.
- `configs/significance.yaml`.
- Report template: section 5 subsections (significance, intervals, costs), section 6 holdout
  subsection, revised log-return bullet and conclusion, reproduce step.
- `src/app/findings.py`: optional spec-015 tables, `significance_verdicts`.

## Constitution Check (v2.2.0)

| Principle | Status |
|---|---|
| II. Holdout | Pass: holdout part reads saved forecasts of the one recorded run, labelled post hoc; cost sensitivity is dev-only behind `require_dev_mode` |
| IV. Costs | Pass: cost grid includes the default 0.1%; gross (0%) and net reported |
| V. Config | Pass: `configs/significance.yaml` |
| VII. Tests | Pass: `tests/validation/test_significance.py` (known processes, size), `tests/analysis/test_significance.py`, findings tests |
