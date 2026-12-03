# INFO7374 CryptoCurrency: forecasting and trading with GARCH, Kalman Filter, RNN and LSTM

[![tests](https://github.com/GerryNEU/INFO7374_CryptoCurrency/actions/workflows/tests.yml/badge.svg)](https://github.com/GerryNEU/INFO7374_CryptoCurrency/actions/workflows/tests.yml)

Final project for **INFO7374 Trading System Engineering** (Prof. Yizhen Zhao).

The project forecasts daily **prices** or **log returns** for cryptocurrencies with
four model families (**GARCH(1,1), Kalman filter, RNN, LSTM**). It turns the forecasts into
trading signals, backtests them out of sample net of transaction costs, and puts everything behind
a Streamlit UI. Bitcoin (`BTC-USD`) is the asset studied in the report.

- **Final report:** [`docs/final_report.md`](docs/final_report.md)
- **Course guideline:** [`docs/Final Project Guideline_FX_Cryptocurrency.pdf`](docs/Final%20Project%20Guideline_FX_Cryptocurrency.pdf)

## Features

- **5 cryptocurrencies** selectable in the UI: Bitcoin `BTC-USD` (the focus asset), Ethereum
  `ETH-USD`, Solana `SOL-USD`, BNB `BNB-USD` and XRP `XRP-USD`. This is the cryptocurrency team's
  project (a separate team covers FX); the guideline's FX pairs and commodity futures stay
  configured but hidden (`in_scope: false` in `configs/assets.yaml`).
- **Models:** GARCH(1,1) (`arch`), a local-level Kalman filter fitted by maximum likelihood
  (`statsmodels`, filtered states only), and RNN / LSTM regressors (PyTorch). Each supports both
  targets and horizons of 1, 5 and 10 days. Softmax **direction classifiers** (down / flat / up),
  built on the RNN and LSTM, are also included.
- **Validation:** purged walk-forward folds, error metrics (RMSE, MAE, MAPE, directional
  accuracy), and an automatic comparison with the naive "tomorrow = today" baseline.
- **Backtesting:** a signal on day *t* trades at *t+1*, costs are charged at 0.1% per side, gross
  and net results are reported side by side against buy-and-hold, and the annualization factor
  follows each asset's trading calendar.
- **Locked final holdout:** data from 2026-06-01 on is not read during development
  (`configs/data.yaml → holdout`).

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # or: uv pip install -r requirements.txt
```

To reproduce the exact environment the project was accepted with (Python 3.12), install the
pinned versions instead: `pip install -r requirements.lock`.

Market data is downloaded from Yahoo Finance on first use and cached under `data/raw/`.

## Run the UI

```bash
streamlit run src/app/streamlit_app.py
```

Then open <http://localhost:8501>. In the sidebar, pick the **asset**, **start / end date**,
**model**, **target** (price or log return), horizon and evaluation scheme, then press **Run**.

| Tab            | Shows                                                                                  |
|----------------|----------------------------------------------------------------------------------------|
| Forecast       | Out-of-sample forecasts against actuals, error metrics against the naive baseline, a forward forecast, CSV/JSON export |
| Backtest       | Equity curve, drawdown and position of the strategy, gross vs net statistics against buy-and-hold |
| Compare models | Leaderboard of several models on the same folds, with an overlaid equity chart         |

The **Backtest settings** panel in the sidebar (signal mode, dead band, fill, cost) recomputes only
the backtests, without refitting the models. The app runs only while `holdout.mode` is `dev`.

## Tests

```bash
pytest                  # fast offline suite (default excludes slow and network tests)
pytest -m slow          # full-training model tests and notebook execution
pytest -m network       # live Yahoo Finance smoke tests
pytest --cov=src        # with coverage
```

GitHub Actions runs the fast suite on Python 3.11 and 3.12 for every pull request and every push
to `main` (`.github/workflows/tests.yml`, CPU-only PyTorch).

## Reproduce the report

```bash
python -m src.analysis.report     # re-render docs/final_report.md from the saved tables and figures
python -m src.analysis.volatility # score GARCH sigma vs rolling/EWMA baselines (dev data; writes reports/tables/dev_volatility*)
python -m src.analysis.sizing     # sign-only vs vol-targeted sizing on the saved dev forecasts (writes reports/tables/dev_sizing*)
```

The full pipeline (EDA → walk-forward grid → freeze → one-time holdout run) is described in
section 8 of the [final report](docs/final_report.md#8-how-to-reproduce).

## Project layout

```
configs/     YAML settings: assets, data and holdout, experiment, validation, backtest, app, models/
src/data/        download, cache, cleaning, price → log-return transforms
src/models/      BaseForecaster interface, GARCH, Kalman, RNN, LSTM, direction classifiers, registry
src/validation/  walk-forward folds, metrics, model comparison, final holdout evaluation
src/strategy/    signals, backtest engine, performance statistics
src/app/         Streamlit UI (streamlit_app.py) and its UI-free service layer
src/analysis/    BTC EDA statistics, comparison grid, frozen manifest, holdout run, report rendering
notebooks/   01_btc_eda, 02_model_comparison, 03_holdout_evaluation (call src/ only)
reports/     saved tables, figures, manifests and holdout results
tests/       pytest suite mirroring src/
docs/        guideline, report template and rendered final report
```

Design rules (unified model interface, leakage prevention, locked holdout, transaction costs) are
in `.specify/memory/constitution.md`; feature specs are under `specs/`.

## License

See [LICENSE](LICENSE).
