# Contract: notebooks and committed outputs

## Run order

| # | Notebook | Required mode | Reads | Writes |
|---|----------|---------------|-------|--------|
| 1 | `notebooks/01_btc_eda.ipynb` | `dev` | BTC-USD `[eda_start, cutoff)` | `reports/figures/eda_*.png`, `reports/tables/eda_*.{csv,md}` |
| 2 | `notebooks/02_model_comparison.ipynb` | `dev` | BTC-USD `[comparison_start, cutoff)` | `reports/dev/`, `reports/figures/dev_*.png`, `reports/tables/dev_*`, `reports/manifests/` (last cell: `freeze`) |
| 3 | `notebooks/03_holdout_evaluation.ipynb` | `final_eval` | active manifest, BTC-USD `[comparison_start, today)` | `reports/holdout/`, `reports/figures/holdout_*.png`, `reports/tables/holdout_*`, `docs/final_report.md` |

Between 2 and 3 the author edits `configs/data.yaml → holdout.mode: final_eval`; after 3, back to
`dev`. Notebook 3's last markdown cell says so; notebooks 1 and 2 raise `AnalysisModeError` in
their first code cell if the mode is wrong.

## Cell rules (FR-006, checked by `tests/notebooks/test_static.py`)

- First code cell: parameters only — `PROFILE = "report"` (and `FORCE = False`, `TODAY = None` in
  notebook 3 — `TODAY` is passed as `run_holdout(today=...)`, `None` meaning UTC today;
  `RUN_GRID = True` in notebook 2: when False, it reloads `reports/dev/` via `load_grid()` instead
  of refitting).
- Second code cell: imports from `src.` only (plus `pandas`, `matplotlib.pyplot`, `IPython.display`).
- No `def`, `class` or `lambda` in any code cell; no arithmetic on result frames beyond selecting
  rows/columns for display (`.loc`, `.head`, `.round`, `.style`).
- Every displayed metric table is the frame passed to `save_table`, so what the notebook shows and
  what the report embeds are the same object.

## Expected figures and tables (names used by the report template)

EDA: `eda_price`, `eda_returns`, `eda_hist_qq`, `eda_acf_returns`, `eda_acf_sq_returns`,
`eda_rolling_vol`; tables `eda_summary`, `eda_stationarity`, `eda_ljung_box`, `eda_arch_lm`.

Development: `dev_forecast_leaderboard`, `dev_backtest_net`, `dev_backtest_gross`,
`dev_failures` (empty table when none), `dev_garch_params`, `dev_garch_diagnostics`,
`dev_kalman_diagnostics`; figures `dev_forecast_<model>_<target>_h1`, `dev_equity_<model>_<target>_h1`.

Holdout: `holdout_forecast_metrics`, `holdout_vs_walk_forward`, `holdout_backtest`; figures
`holdout_forecast_<model>_<target>_h1`, `holdout_equity_<model>_<target>_h1`, `holdout_vs_wf_rmse`.

## Git tracking (FR-009a, Q5)

Tracked: `notebooks/*.ipynb` (with outputs), `reports/**`, `docs/report/final_report.template.md`,
`docs/final_report.md`, `configs/analysis.yaml`. Ignored (unchanged): `data/` (raw cache,
`holdout_access.log`, `final_eval_runs.log`), `.ipynb_checkpoints/`.
