# Quickstart: validating feature 009

Run guide for proving the feature works end to end. APIs: [contracts/analysis_api.md](contracts/analysis_api.md);
notebooks and outputs: [contracts/notebooks.md](contracts/notebooks.md); settings:
[contracts/config_schema.md](contracts/config_schema.md).

## Prerequisites

```bash
source .venv/bin/activate
uv pip install -r requirements.txt     # adds matplotlib, ipykernel, nbformat, nbclient, tabulate
pip install jupyterlab                 # optional, only to edit notebooks interactively
grep -A3 '^holdout:' configs/data.yaml # mode must be dev for steps 1–3
```

## 1. Offline test suite (no network, minutes)

```bash
pytest tests/analysis                  # stats verdicts (fast reps), guard, manifest, holdout guards, report render
pytest tests/notebooks/test_static.py  # no def/class/lambda in notebook code cells
pytest                                 # whole fast suite still green
```

Expected: all pass. Key tests to eyeball:

- `test_guard.py`: with `holdout.mode: final_eval`, `load_eda_series`, `run_grid`,
  `fit_for_diagnostics` and `freeze` raise `AnalysisModeError` and the `FakeFetcher` has **zero**
  calls.
- `test_holdout.py`: refusal in dev mode, without a manifest, and with a changed
  `backtest.cost_per_side` (the error lists `backtest.cost_per_side`); second call reloads without
  fetcher calls; `force=True` re-runs, records `forced: true`, and `n_completed_runs == 2`.
- `test_leakage.py`: every frame produced by the EDA and comparison paths ends before the cutoff,
  and perturbing post-cutoff rows in the fake source changes no development output.

## 2. Slow checks

```bash
pytest -m slow tests/analysis/test_stats.py   # 200-rep verdict rates (SC-003)
pytest -m slow tests/notebooks/test_execute.py # executes the 3 notebooks on the quick profile, offline
```

Expected: verdict-rate assertions pass; all three notebooks execute without error; outputs land in
`tmp_path`, not in `reports/`.

## 3. Real run, development data (author)

```bash
jupyter lab notebooks/01_btc_eda.ipynb          # or: python -m nbclient-style headless run
jupyter lab notebooks/02_model_comparison.ipynb # RUN_GRID=True first time (1–3 h, RNN/LSTM); later False
```

Check:

- `reports/tables/eda_stationarity.md`: log price "non-stationary" (ADF not rejected), log return
  "stationary"; `eda_ljung_box.md`: squared returns autocorrelated.
- `reports/tables/dev_forecast_leaderboard.md`: 16 cells (or failures listed in `dev_failures`),
  naive present in every (target, horizon); every table starts with its label line.
- Last dates in all EDA/dev tables are `2026-05-31` or earlier.
- `reports/manifests/ACTIVE` exists and names a `manifest-<fp12>.json`.

## 4. Holdout run (author, once)

```bash
# edit configs/data.yaml: holdout.mode: final_eval
jupyter lab notebooks/03_holdout_evaluation.ipynb   # FORCE=False
# edit configs/data.yaml: holdout.mode: dev
```

Check:

- `reports/holdout/runs.jsonl` has one `started` and one `completed` line for the fingerprint.
- Re-running notebook 3 (still in `final_eval`) prints "reloaded saved results" and adds no line.
- `reports/tables/holdout_vs_walk_forward.md` shows `_wf` and `_holdout` columns side by side.
- `docs/final_report.md` regenerated; `python -m src.analysis.report` succeeds (no missing tables or
  figures) and the holdout section shows the fingerprint and "1 completed run, not forced".
- `streamlit run src/app/streamlit_app.py` works again after switching back to `dev`.

## 5. Reproducibility spot check (SC-007)

On a fresh clone with the same cached `data/raw/`: run notebook 2 with `PROFILE="quick"` and
`RUN_GRID=True` twice, copying `data/processed/quick/reports/dev/grid.json` between runs, and diff
the metrics — GARCH, Kalman and naive identical; RNN/LSTM (if added to the quick grid) within
floating-point tolerance. The quick profile never touches `reports/` or `docs/`.
