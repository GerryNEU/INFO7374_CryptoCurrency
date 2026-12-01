# Quickstart: RNN and LSTM Forecasters

This guide checks that the feature works. For the API, see
[contracts/recurrent_api.md](./contracts/recurrent_api.md). For settings, see
[contracts/config_schema.md](./contracts/config_schema.md).

## Prerequisites

1. `src/data/` is tracked in git. The `.gitignore` fix is research R0 and task T001:
   `git ls-files src/data | head` must list files.
2. Set up the environment:
   ```bash
   source .venv/bin/activate
   uv pip install -r requirements.txt      # now includes torch (CPU wheel)
   python -c "import torch; print(torch.__version__)"
   ```

## 1. Fast suite (default run, each test under 5 s)

```bash
pytest tests/models                      # excludes slow and network tests
pytest tests/models -k conformance       # 12 combinations: {rnn,lstm} × {price,log_return} × {1,5,10}
```

Expected: everything passes, and the whole suite for this feature finishes in under 60 s
(SC-005, SC-006).

## 2. Full-training checks (`slow`, no time limit)

```bash
pytest -m slow tests/models
```

Expected:

- On the AR(1) series with φ = 0.5, both models have an RMSE at least 10% below the always-zero
  forecast and within 15% of the oracle (SC-002).
- Coverage of the 95% interval is between 88% and 99% (SC-008).
- The walk-forward comparison on a price series reports finite, positive forecasts and their
  RMSE/MAE ratios to the naive baseline (SC-007).

## 3. Manual smoke test on BTC (network)

```python
from src.data.loader import load_series
from src.models.lstm import LSTMForecaster
from src.validation import compare_models
from src.models.rnn import RNNForecaster

df, _ = load_series("BTC-USD", "2019-01-01", "2025-12-31")
models = [LSTMForecaster.from_config("price"), RNNForecaster.from_config("price")]
result = compare_models(models, df, asset="BTC-USD")   # naive baseline added automatically
print(result.table)                                     # rmse_ratio / mae_ratio vs naive

m = LSTMForecaster("log_return", 5).fit(df.iloc[:-60])
print(m.summary)                                        # epochs, best_epoch, sigma_r, collapsed
print(m.predict(df.iloc[-60:]).head())                  # y_pred, sigma, lower, upper
```

Expected:

- Production training (up to 200 epochs with early stopping) completes.
- The `rmse_ratio` for the price target is close to 1. A ratio at or above 1 is a legitimate
  result and is reported plainly.
- `summary.collapsed` may be `True` on BTC daily returns. That is a finding, not an error.

## 4. Leakage spot-check

```bash
pytest tests/models -k "leak or split or scaler or samples"
```

Expected: the windowing, purge-gap (`≥ h`), scaler and perturbation tests all pass (SC-003).
