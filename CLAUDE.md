# CLAUDE.md

This file gives Claude Code guidance for working in this repository.

## Project Goal

This is a personal final project for **INFO7374 Trading System Engineering** (Prof. Yizhen Zhao).

The project forecasts daily **prices** or **log returns** with four model families: **GARCH, Kalman Filter, RNN and LSTM**. Bitcoin (`BTC-USD`) is the main asset studied, but the pipeline must work for every ticker in the course guideline. On top of the forecasts, the project adds:

1. **Backtesting**: turn model forecasts into trading signals and measure how a strategy performs out of sample.
2. **A Streamlit UI**: the user picks an asset, a start date and an end date, a model, and a target (price or log return). The UI then shows the forecasts, error metrics and backtest results.

The source guideline is `docs/Final Project Guideline_FX_Cryptocurrency.pdf`. If anything here disagrees with that PDF, the PDF wins.

## Guideline Summary

### Required functionality
- A UI where the user chooses the **asset**, **start date** and **end date**, and predicts either the **price itself** or its **log return**.
- Models: **GARCH, Kalman Filter, RNN, LSTM**.
- Data comes from Yahoo Finance via `yfinance`, as daily bars (`interval="1d"`).

### Asset universe (all of these must be selectable in the UI)
| Class       | Name              | Ticker       |
|-------------|-------------------|--------------|
| Crypto      | Bitcoin           | `BTC-USD`    |
| Commodity   | Gold futures      | `GC=F`       |
| Commodity   | Crude oil futures | `CL=F`       |
| FX          | EUR/USD           | `EURUSD=X`   |
| FX          | GBP/USD           | `GBPUSD=X`   |
| FX          | USD/JPY           | `USDJPY=X`   |
| FX          | USD/CHF           | `USDCHF=X`   |
| FX          | AUD/USD           | `AUDUSD=X`   |
| FX          | USD/CAD           | `USDCAD=X`   |
| FX          | NZD/USD           | `NZDUSD=X`   |

> Page 3 of the guideline also lists the aliases `JPY=X`, `CAD=X`, `CHF=X` and an extra pair, **USD/CNY `CNY=X`**. The canonical list is the table above. It lives in `configs/assets.yaml`. Decide there whether to include `CNY=X`.

### Data conventions from the guideline
- `yf.download(ticker, start, end, interval="1d", auto_adjust=False)`. **`end` is exclusive.**
- Use the `Close` column.
- Log return: `r_t = np.diff(np.log(Close))`. The returns series is one observation shorter than the price series.

### Model specifications from the guideline
- **GARCH(1,1)**:
  `r_t = μ + σ_t ε_t`,
  `σ_t² = ω + α (r_{t-1} − μ)² + β σ_{t-1}²`,
  with initial value `σ_1² = ω / (1 − α)`.
  Implement with `arch`. GARCH models returns and volatility natively. For price targets, rebuild the price path from the forecast returns.
- **Kalman Filter** (linear Gaussian state space):
  measurement `y_t = Z α_t + ε_t` with `ε_t ~ N(0, H)`,
  transition `α_t = T α_{t-1} + η_t` with `η_t ~ N(0, Q)`.
  Implement with `statsmodels` (e.g. `UnobservedComponents` / `MLEModel`) or a small NumPy filter.
- **RNN**:
  `a(t) = b + W h(t−1) + U x(t)`,
  `h(t) = f(a(t))`,
  `o(t) = c + V h(t)`.
- **LSTM**: input, forget and output gates; candidate memory `C̃(t)`; cell update `c(t) = f∘c(t−1) + i∘C̃(t)`; hidden state `h(t) = o∘tanh(c(t))`; output `y(t) = h(t) W_y + b_y`.
- The guideline writes `softmax` on the RNN and LSTM output. That applies to classification, for example predicting up or down. For **regression** (price or return), use a **linear output** and MSE loss. A direction classifier is an optional extension.

### Additions beyond the guideline (this project)
- Backtesting engine and trading strategies (`src/strategy/`).
- Bitcoin-focused analysis notebooks.

## Directory Structure

```
configs/                  # YAML configs: assets.yaml, model hyperparameters, backtest settings
data/
  raw/                    # Cached yfinance downloads (gitignored)
  processed/              # Cleaned / feature datasets (gitignored)
src/
  data/                   # Download, caching, cleaning, price→log-return transforms, train/test splits
  models/                 # garch.py, kalman.py, rnn.py, lstm.py, plus a common BaseForecaster interface
  validation/             # Walk-forward / rolling-origin evaluation, metrics (RMSE, MAE, MAPE, directional accuracy)
  strategy/               # Signal generation from forecasts, backtest engine, performance stats
  app/                    # Streamlit UI (entry point: src/app/streamlit_app.py)
notebooks/                # Exploratory analysis and reports (BTC focus); import from src/, don't duplicate logic
tests/                    # pytest suite mirroring src/ (tests/data, tests/models, ...)
docs/                     # Course guideline and project write-ups
```

## Architecture Conventions

- **Common model interface.** Every model in `src/models/` implements the same interface: `fit(train_series)`, `predict(horizon or test_index)`, and a `target` of either `"price"` or `"log_return"`. The UI, validation code and backtester depend only on this interface.
- **No look-ahead bias.** Splits are strictly chronological. Scalers and normalizers are fit on training data only. Signals made on day *t* can only trade at *t+1*. Never shuffle time-series data.
- **Calendars differ by asset.** BTC trades 7 days a week. FX trades 5 days a week, and futures follow exchange holidays. Do not hard-code 252 or 365. Derive the annualization factor from the asset class in `configs/assets.yaml`.
- **Reproducibility.** Seed NumPy and PyTorch (`torch.manual_seed`). Read hyperparameters from `configs/`, not from literals scattered through the code.
- **Caching.** Cache yfinance downloads under `data/raw/`. Wrap data loading in the Streamlit app with `st.cache_data` so the UI does not re-download on every interaction.
- Keep notebooks thin. Reusable logic belongs in `src/`.

## Technology Stack

- **Python** 3.11+ (virtualenv in `.venv/`)
- **yfinance**: market data
- **pandas / NumPy**: data handling
- **arch**: GARCH
- **statsmodels**: Kalman filter / state-space models, plus diagnostics such as ADF and Ljung-Box
- **PyTorch**: RNN and LSTM
- **Streamlit**: UI (Plotly or matplotlib for charts)
- **pytest**: tests

## Common Commands

```bash
# Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the UI
streamlit run src/app/streamlit_app.py

# Run tests
pytest                              # full suite
pytest tests/models                 # one package
pytest tests/models/test_garch.py -k fit   # single test
pytest -m "not network"             # skip tests that hit Yahoo Finance
pytest --cov=src                    # with coverage (pytest-cov)
```

### Testing conventions
- Unit tests use **synthetic or fixture data** under `tests/fixtures/`. They must not call the network. Mark any test that hits yfinance with `@pytest.mark.network`.
- Test models on known processes. For example, simulate a GARCH(1,1) and check that the fitted parameters land near the true values, and run the Kalman filter on a random walk plus noise.
- Validation and strategy tests must check that **no future data leaks**, i.e. that the signal at *t* uses only data up to *t*.
- Keep the RNN and LSTM tests fast: tiny networks, a few epochs, CPU only.

## Spec Kit

This repo uses Spec Kit (`.specify/`). Feature specs, plans and tasks go through the `speckit-*` skills. The constitution is at `.specify/memory/constitution.md`.
