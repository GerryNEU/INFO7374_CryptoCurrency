# INFO7374 CryptoCurrency: forecasting and trading with GARCH, Kalman Filter, RNN and LSTM

[![tests](https://github.com/GerryNEU/INFO7374_CryptoCurrency/actions/workflows/tests.yml/badge.svg)](https://github.com/GerryNEU/INFO7374_CryptoCurrency/actions/workflows/tests.yml)

Final project for **INFO7374 Trading System Engineering** (Prof. Yizhen Zhao).

The project forecasts daily **prices** or **log returns** for cryptocurrencies with
four model families (**GARCH(1,1), Kalman filter, RNN, LSTM**). It turns the forecasts into
trading signals, backtests them out of sample net of transaction costs, and puts everything behind
a web UI (React + FastAPI), with the original Streamlit UI kept as a fallback. Bitcoin (`BTC-USD`) is
the asset studied in the report.

![Forecast page on real BTC data](docs/ui/real/forecast.png)

- **Final report:** [`docs/final_report.md`](docs/final_report.md)
- **UI screenshots and design notes:** [`docs/ui/`](docs/ui/README.md)
- **Presentation (English / 中文):** [`docs/presentation/`](docs/presentation/index.html): the story for the audience and a system-design route for the team. Serve the repo root (`python -m http.server`) and open `/docs/presentation/`.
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

Requires Python 3.11+ and, for the web UI, Node 22+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # or: uv pip install -r requirements.txt
npm --prefix web ci                  # web UI dependencies (once)
```

To reproduce the exact environment the project was accepted with (Python 3.12), install the
pinned versions instead: `pip install -r requirements.lock`.

Market data is downloaded from Yahoo Finance on first use and cached under `data/raw/`.

## Run the UI

**Web app (primary).** Build it once, then serve the app and its API from one address:

```bash
npm --prefix web run build
python -m src.api                    # http://127.0.0.1:8000
```

For development with hot reload, run `uvicorn src.api.main:app --reload` and
`npm --prefix web run dev` (http://localhost:5173). To try it without network access or real data,
`python -m tests.api.e2e_server --port 8765` serves the same app on synthetic prices.

| Page     | Shows |
|----------|-------|
| Overview | Latest close and change for each coin, quick start |
| Forecast | Pick the **asset**, **start / end date**, **model**, **target** (price or log return), horizon and evaluation scheme, then **Run**: fold-by-fold progress with Stop, KPIs against the naive baseline, actual vs forecast with prediction intervals, metrics, a forward forecast, data quality, CSV/JSON export |
| Backtest | The same forecasts traded at the next bar after costs: net, gross and buy-and-hold equity, drawdown and exposure, gross vs net statistics; settings re-trade without refitting |
| Compare  | Several models on one shared fold plan: Sharpe ranking, equity overlay, sortable leaderboard (net or gross) |
| Models   | The guideline's equations next to what is implemented and why, and each model's current settings |
| Findings | The frozen holdout's answers (does anything beat naive or buy-and-hold after costs?), with every table and its provenance |

Every number is produced once on the server (`src/app/views.py`) and shown verbatim, so the web app
and the Streamlit app agree to the last digit. The UI runs only while `holdout.mode` is `dev`.

**Streamlit app (fallback).**

```bash
streamlit run src/app/streamlit_app.py   # http://localhost:8501
```

## Tests

```bash
pytest                  # fast offline suite (default excludes slow and network tests)
pytest -m slow          # full-training model tests and notebook execution
pytest -m network       # live Yahoo Finance smoke tests
pytest --cov=src        # with coverage

npm --prefix web run typecheck && npm --prefix web run lint && npm --prefix web test && npm --prefix web run build
npm --prefix web run e2e  # Playwright end-to-end and accessibility checks (run `npx playwright install chromium` once)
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
section 9 of the [final report](docs/final_report.md#9-how-to-reproduce).

## Project layout

```
configs/     YAML settings: assets, data and holdout, experiment, validation, backtest, app, models/
src/data/        download, cache, cleaning, price → log-return transforms
src/models/      BaseForecaster interface, GARCH, Kalman, RNN, LSTM, direction classifiers, registry
src/validation/  walk-forward folds, metrics, model comparison, final holdout evaluation
src/strategy/    signals, backtest engine, performance statistics
src/app/         UI service layer (service, backtesting, views, findings) and the Streamlit fallback
src/api/         FastAPI adapter for the web UI: routes, background jobs with progress and Stop
web/             React web UI (Vite, TypeScript, Lightweight Charts) and its Playwright tests
src/analysis/    BTC EDA statistics, comparison grid, frozen manifest, holdout run, report rendering
notebooks/   01_btc_eda, 02_model_comparison, 03_holdout_evaluation (call src/ only)
reports/     saved tables, figures, manifests and holdout results
tests/       pytest suite mirroring src/
docs/        guideline, report template, rendered final report, UI screenshots (docs/ui/)
```

Design rules (unified model interface, leakage prevention, locked holdout, transaction costs) are
in `.specify/memory/constitution.md`; feature specs are under `specs/`.

## License

See [LICENSE](LICENSE).
