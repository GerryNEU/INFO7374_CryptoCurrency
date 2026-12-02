# Contract: `configs/analysis.yaml`

Parsed by `src/analysis/settings.py::load_analysis_settings(profile="report", config_dir=None)`.
The config directory follows the project rule (`config_dir` → `INFO7374_CONFIG_DIR` →
`configs/`). Unknown keys, wrong types or out-of-range values raise `ConfigError` naming
`analysis.yaml` and the dotted key. Relative output paths resolve against the parent of the config
directory (the project root by default, `tmp_path` in tests).

```yaml
# Analysis settings (spec 009). Every number used by src/analysis comes from here.
asset: BTC-USD
price_source: corrected          # corrected | raw
alpha: 0.05                      # significance level for every verdict (reject iff p < alpha)
ljung_box_lags: [5, 10, 20]
arch_lm_lags: 10
acf_max_lag: 40
rolling_vol_window: 30           # rows of the asset's own calendar
adf_regression:
  log_price: ct                  # c | ct | n
  log_return: c
diagnostics:                     # in-sample residual diagnostics (FR-004); no literals in code (constitution V)
  target: log_return             # price | log_return
  horizon: 1                     # 1 | 5 | 10 (residuals are taken from the fit; horizon only builds the model)

outputs:
  figures: reports/figures
  tables: reports/tables
  dev: reports/dev
  manifests: reports/manifests
  holdout: reports/holdout
  report_template: docs/report/final_report.template.md
  report_out: docs/final_report.md

profiles:
  report:                        # default; produces the numbers in the report
    eda_start: 2014-09-17
    comparison_start: 2018-01-01
    grid:                        # FR-010: 16 required cells; naive is always added per (target, horizon)
      - {models: [garch, kalman, rnn, lstm], targets: [price, log_return], horizons: [1]}
      - {models: [garch, kalman],            targets: [price, log_return], horizons: [5, 10]}
  quick:                         # smoke runs and the notebook-execution test
    eda_start: 2023-01-01
    comparison_start: 2023-01-01
    grid:
      - {models: [garch, kalman], targets: [log_return], horizons: [1]}
    outputs_root: data/processed/quick   # gitignored; never overwrites reports/ or docs/
```

Rules:

- `grid` entries expand to the cartesian product of `models × targets × horizons`; duplicate cells
  after expansion → `ConfigError`. `naive` in `models` → `ConfigError` (it is added automatically).
- `horizons` ⊆ {1, 5, 10}; `targets` ⊆ {price, log_return}; `models` ⊆ registry keys.
- `eda_start ≤ comparison_start < holdout.cutoff` (cutoff from `data.yaml`).
- A profile may override any top-level analysis key except `outputs`. A profile may instead set
  `outputs_root`: every `outputs` path is then re-rooted under it (e.g. `reports/figures` →
  `data/processed/quick/reports/figures`, `docs/final_report.md` →
  `data/processed/quick/docs/final_report.md`), and `report_template` is still read from its
  original location. Only the `report` profile writes to the tracked `reports/` and `docs/`.
  Tests write their own `analysis.yaml` in a temporary config directory.
- RNN/LSTM at horizons 5 and 10 are enabled by adding them to a `report` grid entry (FR-010
  "MAY"); the report states the grid that produced it.

No other config file changes. Existing files are read, not modified: `data.yaml` (cutoff, mode),
`experiment.yaml` (seed), `validation.yaml` (fold settings), `backtest.yaml` (costs, signals),
`models/*.yaml` (hyperparameters), `assets.yaml` (calendar → annualization).
