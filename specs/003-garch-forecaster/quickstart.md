# Quickstart: GARCH(1,1) Forecaster

**Feature**: `003-garch-forecaster` | [Plan](./plan.md) | [API contract](./contracts/garch_api.md)

This guide is for validating the feature end to end. The exact formulas are in
[research.md](./research.md) (R1–R6) and the attributes in [data-model.md](./data-model.md).

## Prerequisites

1. Prerequisite **P0** is merged to `main`, and this branch is rebased onto it. P0 fixes the
   `.gitignore` rule `data/` → `/data/` and commits `src/data/` and `tests/data/` (research R11).
   Without it, `src.models.base` cannot be imported in this worktree.
2. The environment:

   ```bash
   source .venv/bin/activate
   uv pip install -r requirements.txt      # now includes arch>=7.0, scipy>=1.11
   python -c "import arch; print(arch.__version__)"
   ```

## 1. Offline test suite (all stories)

```bash
pytest tests/models/test_garch.py -q                 # unit + conformance + recovery
pytest tests/models/test_garch_walk_forward.py -q    # US5: runs through feature 002
pytest -q                                            # whole offline suite still green
```

**Expected**:
- Everything passes in under 60 s (SC-007).
- The recovery test reports at least 9 of 10 seeds within tolerance (SC-001).
- The coverage test reports a 95% coverage between 0.92 and 0.98 (SC-002).

## 2. Interactive check on simulated data (US1, US3)

In a Python shell, using the simulation helper in `tests/models/garch_sim.py`:

- simulate 3,000 returns with `μ = 5e-4`, `ω = 1e-5`, `α = 0.08` and `β = 0.90`, then build a
  frame with a `log_return` column;
- `m = GarchForecaster("log_return", 1).fit(train)` on the first 2,500 rows;
- inspect `m.fitted_`.

**Expected**:
- `alpha ≈ 0.08 ± 0.05` and `beta ≈ 0.90 ± 0.05`.
- `persistence < 1`.
- `init_variance_mode == "unconditional"`.
- `conditional_volatility.iloc[0]**2 ≈ omega / (1 − alpha − beta)`.

Then build the model again with `init_variance="guideline"`. The first in-sample variance should
now equal `omega / (1 − alpha)`, which is much smaller.

`m.predict(test)` returns `y_pred`, `sigma`, `lower` and `upper`. `sigma` jumps after the largest
absolute test return and decays afterwards.

## 3. Price target and horizons (US2, US4)

On the BTC fixture (`tests/fixtures/btc_7d.csv`, loaded through the feature-001 loader with the
`FakeFetcher`), build `GarchForecaster("price", h)` for `h ∈ {1, 5, 10}`, then fit and predict.

**Expected**:
- `y_pred` equals the close `h` rows earlier times `exp(h·μ̂)`, so a plot shows a drift line that
  lags the price.
- The intervals widen with `h` and in volatile stretches.
- `check_conformance(model, train, test)` passes for every `h`.

## 4. Walk-forward (US5)

`walk_forward(GarchForecaster.from_config("log_return"), df, asset="BTC-USD")` and
`compare_models([GarchForecaster.from_config("price")], df, asset="EURUSD=X")`, both on fixture
data, run to completion.
- Every fold has finite forecasts.
- The naive baseline appears in the comparison.

## 5. Live smoke test (optional, network)

```bash
pytest -m network tests/models/test_garch_walk_forward.py
```

This runs GARCH on recent real BTC-USD data through `load_series`, in dev mode, so the holdout
stays locked. It asserts only that the run completes and that the persistence is below 1.
