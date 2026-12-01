# Quickstart: validate the Kalman forecaster (004)

## Prerequisites

1. **Data layer in git (research R0).** On `main`, `.gitignore` must ignore `/data/` rather than
   `data/`, and `src/data/` and `tests/data/` must be committed. Merge `main` into
   `004-kalman-forecaster`, then check:
   ```bash
   python -c "import src.config, src.data.loader"   # must not raise
   ```
2. **Environment.**
   ```bash
   source .venv/bin/activate
   uv pip install -r requirements.txt   # now includes statsmodels>=0.14 (pulls scipy)
   python -c "import statsmodels; print(statsmodels.__version__)"   # >= 0.14
   ```
3. **Config.** `configs/models/kalman.yaml` exists with the defaults in
   [contracts/config_schema.md](contracts/config_schema.md).

## Scenario checks

| # | What it proves | Command | Expected |
|---|----------------|---------|----------|
| 1 | Contract and leakage for 2 targets × 3 horizons × 2 state models (SC-001, SC-004) | `pytest tests/models/test_kalman.py -k conformance` | 12 passed |
| 2 | Filtered only: append-rows test, smoother spy, no `smooth` token (FR-011, R2) | `pytest tests/models/test_kalman.py -k "leak or smooth or append"` | all pass |
| 3 | Parameter recovery (SC-002, SC-003) | `pytest tests/models/test_kalman.py -k recover` | all pass; variances within 25% (50% for slope) |
| 4 | Multi-step sigma grows with `h` (FR-016) | `pytest tests/models/test_kalman.py -k horizon` | pass |
| 5 | Innovations ≈ N(0, 1) and leak-free (US6) | `pytest tests/models/test_kalman.py -k innovation` | pass |
| 6 | Config validation (FR-021, FR-022) | `pytest tests/models/test_kalman.py -k config` | pass |
| 7 | Edge cases: missing rows, non-positive prices, short or constant training window, non-convergence warning | `pytest tests/models/test_kalman.py -k edge` | pass |
| 8 | Interval coverage (SC-007) | `pytest tests/models/test_kalman.py -k coverage` | coverage between 0.92 and 0.98 |
| 9 | Whole module is fast and offline (SC-009) | `pytest tests/models/test_kalman.py --durations=5` | under 30 s total, no network |
| 10 | Full suite still green | `pytest` | all pass |

## Manual end-to-end check (walk-forward against naive)

Run this in a Python shell once the data layer is available. It downloads data, so it is not part
of the offline suite.

```python
from src.data.loader import load_series
from src.models.kalman import KalmanForecaster
from src.validation import compare_models

df, _report = load_series("BTC-USD", "2020-01-01", "2025-12-31")   # returns (frame, quality report)
k = KalmanForecaster.from_config("price")
result = compare_models([k], df, asset="BTC-USD")   # the naive baseline is added automatically
print(result.table[["rmse", "rmse_ratio"]])         # kalman and "naive (baseline)" rows
```

Expected:
- the run completes with no `NaN` forecasts;
- the Kalman RMSE ratio to naive is close to 1 on BTC prices (local level on log price is almost a
  random walk);
- `k.summary` is not available on the template. The validation layer deep-copies the template for
  each fold, so use a separately fitted instance to inspect `summary`.

Observed on 2026-12-01 (BTC-USD 2020-01-01 to 2025-12-31, 61 expanding folds of 30 rows, RMSE
ratio to naive):

| Target | State model | h=1 | h=5 |
|--------|-------------|-----|-----|
| price | local level | 0.9996 | 1.0003 |
| price | local linear trend | 1.0046 | 1.0248 |
| log return | local level | 0.6966 | 0.7091 |
| log return | local linear trend | 0.6993 | 0.7119 |
