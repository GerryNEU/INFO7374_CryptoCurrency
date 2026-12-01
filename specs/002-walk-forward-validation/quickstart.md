# Quickstart: Walk-Forward Validation with Purge Gap

This guide shows how to check that the feature works from end to end. The API is described in
[contracts/validation_api.md](./contracts/validation_api.md) and the settings in
[contracts/config_schema.md](./contracts/config_schema.md).

## Prerequisites

```bash
source .venv/bin/activate
pip install -r requirements.txt     # no new dependencies in this feature
```

`configs/validation.yaml` must exist (see the config contract). `holdout.mode` in
`configs/data.yaml` stays `dev` for everything except scenario 5.

## 1. Offline test suite

```bash
pytest tests/validation            # folds, metrics, runner, compare, leakage, final_eval
pytest                             # whole offline suite, including feature 001
```

All the tests pass, and none of them use the network.

## 2. Folds match the spec (US1, SC-001)

```python
import pandas as pd
from src.validation import make_fold_spec, make_folds
idx = pd.date_range("2020-01-01", periods=1000, freq="D")
plan = make_folds(idx, make_fold_spec(1, scheme="expanding", train_size=500, test_size=50))
len(plan.folds), len(plan.folds[-1].test), len(plan.folds[0].purge)   # → (10, 49, 1)
make_fold_spec(2, purge_gap=1)   # → FoldConfigError: purge_gap=1 is smaller than horizon=2
```

## 3. Walk-forward on cached BTC data (US2, SC-004)

```python
from src.data.loader import load_series
from src.models.naive import NaiveForecaster
from src.validation import walk_forward
df, _ = load_series("BTC-USD", "2016-01-01", "2026-05-31")
res = walk_forward(NaiveForecaster.from_config("log_return"), df, asset="BTC-USD")
print(res.description)          # asset, dates, target, horizon, scheme, n_folds≈110, seed, walk_forward
res.fold_metrics.head(); res.aggregate; res.mean_of_folds
```

This takes under 5 s once the data is cached. Each test date appears once in `res.records`.
With a `"price"` target, `mape` is also reported. For the naive baseline on a price target,
`dir_acc` is NaN (N/A) and `n_dir_excluded` equals `n_scored`.

## 4. Comparison against the baseline (US3, SC-006)

```python
from src.validation import compare_models
cmp = compare_models([NaiveForecaster.from_config("log_return")], df, asset="BTC-USD")
cmp.table[["rmse", "mae", "rmse_ratio", "mae_ratio"]]   # 2 rows; the baseline row's ratios are 1.0
```

Mixing a `"price"` model with a `"log_return"` model raises a `ValueError` that lists each
model's target.

## 5. Final holdout evaluation (US4, SC-007), run on a temporary config only

The automated test for this scenario is `tests/validation/test_final_eval.py`. Run it by hand
only after the models are frozen.

1. In `dev` mode, `final_evaluation(...)` raises `HoldoutModeError`, and nothing is downloaded
   or fitted.
2. Set `holdout.mode: final_eval` and call
   `final_evaluation(template, "BTC-USD", "2016-01-01", "2026-11-30")`. The result says
   `evaluation == "final_holdout"`, and one line is appended to `data/final_eval_runs.log`.
3. Call it again with the same model, target and horizon. It warns `HoldoutReuseWarning`, and
   the log now has 2 lines.
4. Set `holdout.mode` back to `dev`.

## 6. Leakage check (FR-018, SC-002)

```python
from src.validation import check_walk_forward_leakage
check_walk_forward_leakage(NaiveForecaster.from_config("price"), df)   # passes
```

The test suite also runs the check on a model whose `prepare` step builds a feature with
`shift(-1)`. That check must raise `AssertionError` for every seed it is given.
