# CLAUDE.md

This file gives Claude Code guidance for working in this repository.

## Project Goal

This is a personal final project for **INFO7374 Trading System Engineering** (Prof. Yizhen Zhao).

The project forecasts daily **prices** or **log returns** with four model families: **GARCH, Kalman Filter, RNN and LSTM**. This is the **cryptocurrency team's** project; FX is covered by a separate FX team. Bitcoin (`BTC-USD`) is the main asset studied, and the UI offers BTC plus four major coins. On top of the forecasts, the project adds:

1. **Backtesting**: turn model forecasts into trading signals and measure how a strategy performs out of sample.
2. **A web UI**: the user picks an asset, a start date and an end date, a model, and a target (price or log return). The UI then shows the forecasts, error metrics and backtest results. The primary UI is a React app (`web/`) over a FastAPI adapter (`src/api/`, feature 013); the Streamlit app stays as a fallback.

The source guideline is `docs/Final Project Guideline_FX_Cryptocurrency.pdf`. If anything here disagrees with that PDF, the PDF wins.

## Guideline Summary

### Required functionality
- A UI where the user chooses the **asset**, **start date** and **end date**, and predicts either the **price itself** or its **log return**.
- Models: **GARCH, Kalman Filter, RNN, LSTM**.
- Data comes from Yahoo Finance via `yfinance`, as daily bars (`interval="1d"`).

### Asset universe (crypto team scope)
The guideline PDF is shared by two teams: an FX team and this cryptocurrency team. **Decision (2026-12-02):** this project's UI and sweeps cover cryptocurrencies only.

| Scope        | Class     | Name      | Ticker    |
|--------------|-----------|-----------|-----------|
| In (focus)   | Crypto    | Bitcoin   | `BTC-USD` |
| In           | Crypto    | Ethereum  | `ETH-USD` |
| In           | Crypto    | Solana    | `SOL-USD` |
| In           | Crypto    | BNB       | `BNB-USD` |
| In           | Crypto    | XRP       | `XRP-USD` |

- The guideline lists only BTC as a crypto; ETH, SOL, BNB and XRP are this team's additions so the asset picker is a real choice.
- The other guideline assets (gold `GC=F`, crude oil `CL=F`, the seven FX pairs and USD/CNY `CNY=X`, aliases `JPY=X`, `CAD=X`, `CHF=X`) stay in `configs/assets.yaml` with `in_scope: false`. `list_assets()` hides them; `resolve_asset()` still resolves them, so flipping the flag brings one back.
- `ETH-USD` is also the `eth` factor; `build_panel` skips a default factor whose ticker is the target itself.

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
  **Decision (initial variance):** the guideline's `ω / (1 − α)` is the unconditional variance of **ARCH(1)**. For GARCH(1,1) the unconditional variance is `ω / (1 − α − β)`. With BTC's typical β ≈ 0.8–0.9, the two differ by a large factor. Support both through a config option (`configs/models/garch.yaml`):
  - `init_variance: unconditional` (**default**) uses `ω / (1 − α − β)`;
  - `init_variance: guideline` uses `ω / (1 − α)`.
  Set it via `arch`'s `backcast` (see research in 003). Cover both with tests, and explain the difference in the report.
  **Expectation (price target):** the mean equation is the constant `μ`, so the rebuilt price path is basically a straight line with drift. That is expected behaviour, not a bug. GARCH's value is in `sigma` and the prediction intervals.
- **Kalman Filter** (linear Gaussian state space):
  measurement `y_t = Z α_t + ε_t` with `ε_t ~ N(0, H)`,
  transition `α_t = T α_{t-1} + η_t` with `η_t ~ N(0, Q)`.
  Implement with `statsmodels` (e.g. `UnobservedComponents` / `MLEModel`) or a small NumPy filter.
  - **Filtered only, never smoothed (NON-NEGOTIABLE).** The Kalman smoother uses the whole sample, future rows included. Forecasts and signals must come from filtered or predicted states only (`filtered_state`, `forecast`). They must never come from `smoothed_state`. `statsmodels` returns both, so the spec and the tests must guard against this.
  - **Parameters by maximum likelihood.** `Q`, `H` and other variances are estimated by MLE on the training window. They are not hard-coded constants. Fixed values are allowed only in tests.
  - **Standardized innovations.** Expose the one-step standardized innovations `v_t / √F_t` from the filter. The constitution forbids model-specific `predict` columns, so expose them through a separate method on the Kalman forecaster, not through `predict`. Later features (gain switching, deviation signals) build on them.
- **RNN**:
  `a(t) = b + W h(t−1) + U x(t)`,
  `h(t) = f(a(t))`,
  `o(t) = c + V h(t)`.
- **LSTM**: input, forget and output gates; candidate memory `C̃(t)`; cell update `c(t) = f∘c(t−1) + i∘C̃(t)`; hidden state `h(t) = o∘tanh(c(t))`; output `y(t) = h(t) W_y + b_y`.
- The guideline writes `softmax` on the RNN and LSTM output. That applies to classification. For **regression** (price or return), use a **linear output** and MSE loss. Feature 005 covers regression only, on purpose. The softmax **three-class** classifier (down / flat / up, flat band set in config) is feature 010. It is a source of trading signals.
- **RNN/LSTM price target.** A network trained directly on price almost always learns "tomorrow ≈ today". Its error looks small but it has no predictive power. For `target="price"`, predict log returns internally and rebuild the price, as GARCH does. Always compare against the naive "tomorrow = today" baseline.
- **RNN/LSTM size and early stopping.** 2–3 layers, about 16 hidden units (in `configs/models/<name>.yaml`). The early-stopping validation set is cut chronologically from the **end** of the training window, never sampled at random.
- **Multi-step horizons.** Strategies use T+5 and T+10, so every model must support `horizon ∈ {1, 5, 10}` (h-step-ahead forecasts, purge gap ≥ h), not only `horizon: 1`.

### Additions beyond the guideline (this project)
- Backtesting engine and trading strategies (`src/strategy/`).
- Bitcoin-focused analysis notebooks.

## Roadmap

Each feature maps to one `/speckit-specify` → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement` cycle. Each one must be independently testable and leave `main` runnable when merged. **Must** = needed for the guideline grade. **Bonus** = do it if time allows.

| #   | Feature                     | Scope                                                                                                                                                          | Depends on            | Type  | Status   |
|-----|-----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------|-------|----------|
| 001 | data-layer-model-interface  | Download and cache data, clean it, price→log-return, lock the holdout. Defines `BaseForecaster`, `check_conformance` and the naive baseline.                    | —                     | Must  | Merged   |
| 002 | walk-forward-validation     | Purged walk-forward folds, error metrics, multi-model comparison, one-time final holdout evaluation.                                                           | 001                   | Must  | Merged   |
| 003 | garch-forecaster            | GARCH(1,1) for both targets. Initial variance `ω/(1−α−β)` by default, with an option for the guideline's `ω/(1−α)`. Multi-step h ∈ {1,5,10}. Rebuilds the price path from forecast returns (a drift line is expected). Outputs `sigma` and intervals. | 001                   | Must  | Merged   |
| 004 | kalman-forecaster           | Linear Gaussian state space (local level or local linear trend) for both targets. Filtered only (no smoother). Q/H by MLE. Exposes standardized innovations. Multi-step h ∈ {1,5,10}. Tests recover known parameters on a random walk plus noise. | 001                   | Must  | Merged   |
| 005 | rnn-lstm-forecasters        | Shared sequence windowing, a scaler fit on the training window only, and a PyTorch trainer. RNN and LSTM with linear output and MSE loss. 2–3 layers, ~16 units. Chronological early stopping. Price target = return then rebuild, checked against the naive baseline. Multi-step h ∈ {1,5,10}. | 001                   | Must  | Merged   |
| 006 | streamlit-forecast-ui       | User picks asset, dates, model and target. Shows the forecast chart, metrics and report metadata. Builds the model registry. Adds `CNY=X` to `assets.yaml`.     | 001, 002, ≥1 model    | Must  | Merged   |
| 007 | backtest-engine             | Turns forecasts into signals traded at t+1. Charges 0.1% per side. Reports gross and net stats. Annualization comes from the asset class.                       | 001, 002              | Bonus | Merged   |
| 008 | ui-backtest-comparison      | Adds a backtest tab (equity curve, gross vs net) and a multi-model leaderboard to the UI.                                                                      | 006, 007              | Bonus | Merged   |
| 009 | btc-analysis-report         | BTC EDA and diagnostics notebooks (ADF, Ljung-Box), the frozen-model holdout run and the final report. Imports from `src/` only.                               | 002–005 (008 optional) | Bonus | Merged   |
| 010 | direction-classifier        | Softmax three-class (down / flat / up) classifier, an extension of the RNN/LSTM in 005. A source of trading signals.                                            | 002, 005              | Bonus | Merged   |
| 011 | volatility-forecast-eval    | Issue #17. Rolling and EWMA variance baselines (`src/models/volatility.py`, not registered), `variance_mae` and `qlike`, `compare_volatility` on shared folds, `python -m src.analysis.volatility` on development data only. Settings in `configs/volatility.yaml`. | 002, 003, 009         | Bonus | Merged   |
| 012 | vol-target-sizing           | Issue #23. `backtest.yaml → sizing` (`sign` or `vol_target`) scales each decision by `min(target_vol / σ̂·√A, max_leverage)`; `σ̂` from the forecast's `sigma` (log return) or an EWMA of the closes. Sizing keys leave the manifest fingerprint while `sizing: sign`. `python -m src.analysis.sizing` re-backtests the saved dev grid. | 007, 009, 011         | Bonus | In review |
| 013 | react-frontend              | Primary UI: React (Vite + TS) SPA in `web/` over a FastAPI adapter in `src/api/`. Framework-free view layer (`src/app/views.py`, `formatting.py`, `copy.py`) shared with Streamlit so both show identical numbers. Background jobs (one worker, fold-boundary Stop, SSE progress, reattach after reload). Overview landing page. Streamlit stays as fallback. Constitution v2.2.0. | 006, 008, 010        | Must  | Merged    |
| 014 | ui-models-findings          | Models page (guideline equations, implementation notes, live settings) and Findings page (holdout verdicts computed from the saved tables, provenance), real-data screenshots in `docs/ui/real/`, report section 8 "User interface", README. | 013, 009              | Bonus | In review |
| 015 | forecast-significance       | Diebold–Mariano tests vs naive and a zero-return forecast, prediction-interval coverage with Kupiec's test (walk-forward and saved holdout forecasts, labelled post hoc), and dev-only cost sensitivity with break-even costs. `src/validation/significance.py`, `python -m src.analysis.significance`, `configs/significance.yaml`; report sections 5–6 and two Findings verdicts. | 009, 014              | Bonus | In review |
| 016 | presentation                | Bilingual (EN/中文) static presentation site in `docs/presentation/`: Route A for the audience (overview + data, models, validation, trading, product), Route B system design for the team. Every number is generated from `reports/tables` by `python -m src.analysis.presentation` into `shared/results.js` (tested current). | 014, 015              | Bonus | In review |

**Parallel work (git worktrees).** 003, 004 and 005 depend only on 001, so they can run alongside 002. Once 002 is merged, 006 and 007 can run in parallel. 008 and 010 can run in parallel after that. 009 comes last.
- To avoid merge conflicts, each model keeps its own config file at `configs/models/<name>.yaml`. Model features do not touch shared files; the model registry is built in 006.
- Conflicts in `requirements.txt` are expected (`arch` from 003, `torch` from 005). Resolve them by hand when merging.

## Directory Structure

```
.github/workflows/        # CI: tests.yml runs the fast pytest suite on Python 3.11/3.12 for every PR and push to main
configs/                  # YAML configs: assets.yaml (assets + factors), data.yaml (cache, cleaning, panel, holdout), experiment.yaml (seed, horizon), validation.yaml (walk-forward folds, purge gap, final-eval log), app.yaml (UI, backtest_ui bounds), backtest.yaml (costs, signal, fill, annualization, min_confidence), models/ (garch, kalman, rnn, lstm, rnn_dir, lstm_dir)
data/
  raw/                    # Cached yfinance downloads (gitignored)
  processed/              # Cleaned / feature datasets (gitignored)
src/
  data/                   # Download, caching, cleaning, price→log-return transforms, train/test splits
  models/                 # garch.py, kalman.py, rnn.py, lstm.py, plus a common BaseForecaster interface
  validation/             # Walk-forward / rolling-origin evaluation, metrics (RMSE, MAE, MAPE, directional accuracy)
  strategy/               # Signal generation from forecasts, backtest engine, performance stats
  app/                    # UI service layer (service, backtesting, views, formatting, copy, overview) + Streamlit fallback (streamlit_app.py)
  api/                    # FastAPI adapter for the web UI (013): routes, jobs (SSE progress, Stop), in-memory stores
  analysis/               # BTC EDA statistics, comparison grid, frozen manifest, holdout run, report rendering (009)
notebooks/                # 01_btc_eda, 02_model_comparison, 03_holdout_evaluation; call src/analysis only (no def/class/lambda)
reports/                  # Tracked outputs: figures/, tables/, dev/ (saved grid), manifests/, holdout/ (runs.jsonl + results)
tests/                    # pytest suite mirroring src/ (tests/data, tests/models, ...)
web/                      # React + Vite + TypeScript web UI (013): src/{api,components,pages,state,theme}, e2e/ (Playwright)
docs/                     # Course guideline, report template (docs/report/), rendered docs/final_report.md, ui/ (UI design notes and real-data screenshots in ui/real/), presentation/ (bilingual presentation site, 016)
```

## Architecture Conventions

The constitution (`.specify/memory/constitution.md`, v2.2.0) is authoritative. If this file disagrees with it, the constitution wins. The rules below are its working summary.

- **Unified model interface (NON-NEGOTIABLE).** Every model subclasses `BaseForecaster` in `src/models/base.py` and implements `fit(train_df) -> self` and `predict(test_df) -> DataFrame`.
  - **Output.** `predict` returns a frame indexed by `test_df.index`. It has a required `y_pred` column, optionally `sigma`, `lower` and `upper`, and `attrs = {model, target, horizon}`.
  - **Target and horizon.** Each model declares `target` as either `"price"` (column `close`) or `"log_return"`. The horizon comes from `configs/experiment.yaml` through `from_config()`.
  - **Conformance.** Every model must pass `check_conformance`, which includes a perturbation leakage test.
  - **Consumers.** The UI, validation code and backtester depend only on this interface.
  - **Direction classifier exception (constitution 2.1.0).** `src/models/direction.py: DirectionClassifier` is the one other declared contract: `predict` returns `p_down`, `p_flat`, `p_up`, `y_class`; it passes `check_classifier_conformance` (same leakage probe). Consumers reach it only through the registry and its declared result types.
- **Leakage prevention (NON-NEGOTIABLE).**
  - Scalers and every other feature transform are fit on the training window only (`src/data/transforms.py`).
  - Splits are chronological and never shuffled.
  - Walk-forward folds leave a purge gap of at least the forecast horizon between train and test.
  - A signal made on day *t* trades at *t+1* at the earliest.
- **Locked final holdout (NON-NEGOTIABLE).**
  - Data on or after `holdout.cutoff` (fixed at 2026-06-01 in `configs/data.yaml`) is never fetched, cached or returned while `holdout.mode: dev` is set.
  - The mode is read from config only. Loader functions have no `mode` argument.
  - Switching to `final_eval` is a config edit, made only after models are frozen. Every access in that mode is logged to `data/holdout_access.log`.
- **Data layer.** `src/data/loader.py` provides `load_series()` and `build_panel()`.
  - **Clean series.** Each series keeps the provider close as `close_raw` and the provider open, uncleaned, as `open_raw` (used only by the backtest's open fill; models never read it). One-day spikes that reverse the next day are corrected by default. Pass `price_source="raw"` for a series that is strictly faithful to real time.
  - **Factors.** Factor columns (DXY, VIX, S&P 500, ETH) are lagged one bar by default. They are forward-filled for at most 4 days, and each value is flagged `__filled` or `__unavailable`.
- **Direction classifiers (010).** `src/models/direction.py`: `RNNDirectionClassifier` / `LSTMDirectionClassifier` (registry keys `rnn_dir`, `lstm_dir`, `kind="classifier"`, target `"direction"`).
  - Labels: the h-step log move vs a flat band `k · σ_train · √h` (`labels.band_k` in `configs/models/<key>.yaml`), both from the training window only; weighted cross-entropy, softmax output.
  - Evaluation: `walk_forward_classifier()` (same fold plans as `walk_forward`) → `ClassificationResult` (accuracy, balanced accuracy, macro-F1, log loss, confusion matrix, per-fold bands and class counts, majority and persistence baselines); `final_classification()` is gated and logged like `final_evaluation()`; `check_classifier_walk_forward_leakage()`.
  - Trading: `run_class_backtest()` turns classes into ±1/0 (flat below `backtest.yaml → min_confidence`) and runs the forecaster engine path with the dead band off; `backtest()` dispatches on the result type.
  - App: classifiers are in the sidebar Model list; the Forecast tab shows scores only (no chart, no forward forecast); the target choice is ignored (`RunRequest.target == "direction"`); the Compare tab offers them but does not select them by default.
- **Validation layer.** `src/validation/` provides `walk_forward()` (refits a fresh model per fold; purge rows are history only), `compare_models()` (shared folds, naive baseline always added), `check_walk_forward_leakage()` and `final_evaluation()` (only in `holdout.mode: final_eval`, logged to `data/final_eval_runs.log`) and `comparison_table()` (the leaderboard table, shared by `compare_models` and the 008 comparison). Fold settings live in `configs/validation.yaml`.
- **App layer.** `src/models/registry.py` is the only way consumers reach models (`REGISTRY`, `build()`, `model_config()`; the naive baseline is registered but not user-selectable).
  - `src/app/service.py` holds all UI logic and never imports Streamlit: `validate_request()` (offline, before any download), `run_scored()` (both schemes go through `compare_models`; `quick_split` is a one-fold plan from `configs/app.yaml`), `run_forward()` (one unscored h-step forecast past the last date), `run()` and `store_run()` (a result is stored only after the whole run finishes).
  - `src/app/streamlit_app.py` only renders. Progress and Stop use the `on_fold` callback of `walk_forward`/`compare_models`. The app refuses to run when `holdout.mode` is not `dev`.
  - `src/app/backtesting.py` (no Streamlit) holds the 008 logic:
    - `BacktestKnobs`: signal mode, dead band, fill and cost > 0. Defaults come from `backtest.yaml`; bounds come from `app.yaml → backtest_ui`.
    - `backtest_run()` backtests a finished run's own forecasts, with no refit.
    - `run_comparison()` runs `walk_forward` one model at a time on one shared plan. A failing model is reported in `failed` and doesn't stop the others. A finished single-model run whose plan is identical is reused, not refit.
    - `leaderboard()` wraps `backtest_comparison` and adds the forecast metrics and notes. Its table is indexed by keys; display labels appear only in `measure_view` and the CSV.
    - Exports: `leaderboard_csv()` and `comparison_json()`.
  - The page has three tabs: Forecast | Backtest | Compare models. One "Backtest settings" sidebar panel drives both new tabs. A settings change recomputes only backtests, cached per `(request, knobs)`, and never refits.
  - **One source of numbers (013).** `src/app/views.py` (no Streamlit, no Plotly) builds every KPI, table and chart series as JSON-ready view models with raw `value` and display `text`; `src/app/formatting.py` holds the formatters (re-exported by `theme.py`), `src/app/copy.py` the shared labels and help texts, `src/app/overview.py` the coin cards. Both front ends use them, so they show identical digits (`tests/app/test_parity.py` checks the Streamlit page against the views).
- **HTTP API (013).** `src/api/` is a thin FastAPI adapter: `create_app()` in `main.py` (error envelope `{"error": {step, message, hint, issues}}`; 400 shape, 404, 409 active job, 422 input/knobs/backtest, 423 holdout locked, 502 data), `schemas.py` (wire types), `state.py` (`AppState`: runs, comparisons, LRU backtests/leaderboards/data; `run_id`/`comparison_id` = SHA-256 of the canonical request), `jobs.py` (`JobManager`: one worker thread; `on_fold` reports progress and raises `JobCancelled(BaseException)` after Stop, so cancellation is at fold boundaries; results stored before `finished`; `current()` for reattach after a reload), `routes/` (meta, validate, overview, runs + backtest + exports, comparisons + leaderboard + exports, jobs + SSE events). Every data/fit/backtest/comparison route depends on `require_dev`. Settings: `configs/app.yaml → api`. `python -m src.api.openapi` writes `web/src/api/openapi.json` (a test checks it is current); `python -m tests.api.export_fixtures` writes the web test fixtures (shape-checked by a test).
- **Web UI (013).** `web/` (Vite, React 19, TypeScript strict, Tailwind v4, Radix, TanStack Query, Zustand, Lightweight Charts v5, Motion). Financial-broadsheet style (paper default, night edition; Source Serif 4 + Inter; no newspaper branding); tokens in `web/src/theme/tokens.css`, series palette in `palette.ts` (validated with the data-viz validator). Pages: Overview, Forecast, Backtest, Compare, Models (guideline equations via KaTeX + `GET /api/models` settings), Findings (`src/app/findings.py` via `GET /api/findings`: frozen holdout verdicts and tables read only from `reports/`, no data access, spec 014); inputs and backtest knobs live in the URL query, which the nav carries (Backtest and Compare share knobs). The browser only formats and displays: every figure is the server's `text`. Tests: Vitest + RTL + MSW on real fixtures (`npm test`), vitest-axe on every page in both themes, Playwright e2e on `tests/api/e2e_server.py` (synthetic data, tiny nets) with axe contrast checks (`npm run e2e`).
- **Strategy layer.** `src/strategy/` turns validation results into backtests; settings live in `configs/backtest.yaml` (`load_backtest_settings()`).
  - `backtest(WalkForwardResult, prices)` (walk-forward or final holdout), `backtest_comparison(ComparisonResult, prices)` (leaderboard with buy-and-hold) and the low-level `run_backtest(forecast, prices, ...)`. The engine never loads data.
  - A forecast for row `d` is decided at `d − h` and fills at the close (`close_next`, default) or open (`open_next`) of the next row. Horizons > 1 use `h` staggered 1/h sleeves, so exposure is fractional in [−1, 1]. Missing forecasts go flat (or `hold`).
  - Returns are exposure × simple return; `cost = c · traded · (1 + gross)` so net = gross − cost exactly. A non-positive previous close (CL=F 2020) forces the strategy flat for that day; buy-and-hold keeps its position.
  - Exports: `ledger_csv()`, `summary_json()`. Leakage is guarded by `tests/strategy/test_leakage.py`.
- **Analysis layer.** `src/analysis/` (009) sits above `validation`/`strategy`, never imports `src.app`, and is used only by notebooks and tests. Settings: `configs/analysis.yaml` (`load_analysis_settings(profile)`; profiles `report` and `quick`, the latter re-rooted to the gitignored `data/processed/quick`).
  - `require_dev_mode()` is the first call of every EDA / comparison / freeze entry point (`load_eda_series`, `fit_for_diagnostics`, `run_grid`, `freeze`); they refuse in `final_eval` before any data access.
  - `stats.py` returns `TestResult`s (ADF, KPSS, Ljung-Box on x and x², ARCH-LM, Jarque-Bera; reject iff p < alpha). Diagnostics read only `GarchForecaster.fitted_` and `KalmanForecaster.standardized_innovations()`; their target/horizon come from `analysis.yaml → diagnostics`.
  - `run_grid()` runs models one at a time on one shared plan per (target, horizon), records failures, always adds naive; `save_grid()`/`load_grid()` persist it under `reports/dev/`.
  - `freeze()` writes `reports/manifests/manifest-<fp12>.json` (SHA-256 of the settings block only) and `ACTIVE`; never overwrites; records `prior_holdout_runs`. `diff_manifest()` lists drifted dotted paths.
  - `run_holdout(settings, force=False, today=None)`: mode `final_eval` → active manifest → no drift → reload the completed run unless `force`. One completed run per manifest; `forced` comes only from `reports/holdout/runs.jsonl`. The walk-forward join is used only when the saved grid's fingerprint equals the manifest's. Nothing in `src/analysis` edits `configs/data.yaml`.
  - `render_report()` / `python -m src.analysis.report` fills `docs/report/final_report.template.md` (`<!-- table:name -->`, `<!-- holdout:meta -->`) into `docs/final_report.md` and fails listing every missing table or figure.
- **Transaction costs (NON-NEGOTIABLE).** Every backtest charges costs, by default 0.1% per side, configured in `configs/`. Results report both gross and net performance.
- **Calendars differ by asset.** BTC trades 7 days a week. FX trades 5 days a week, and futures follow exchange holidays. Do not hard-code 252 or 365. Derive the annualization factor from the asset's calendar in `configs/assets.yaml` via `configs/backtest.yaml → annualization`.
- **Reproducibility.**
  - Seed everything with `src/seed.py: set_seed()`, using `experiment.yaml → seed`.
  - Hyperparameters, horizon, purge gap, holdout cutoff, cost rate and asset metadata live in `configs/` YAML, never as literals in code.
- **Caching.** Cache yfinance downloads under `data/raw/`. Wrap data loading in the Streamlit app with `st.cache_data` so the UI does not re-download on every interaction.
- **Notebooks are for exploration and plotting only.** All production logic lives in `.py` modules under `src/`. Notebooks import from `src/` and must not define logic that a result or the app depends on.

## Technology Stack

- **Python** 3.11+ (virtualenv in `.venv/`)
- **yfinance**: market data
- **pandas / NumPy**: data handling
- **arch**: GARCH
- **statsmodels**: Kalman filter / state-space models, plus diagnostics such as ADF and Ljung-Box
- **PyTorch**: RNN and LSTM
- **FastAPI + Pydantic + Uvicorn**: HTTP API for the web UI (`httpx2` for the test client)
- **Node 22, Vite, React 19, TypeScript 5.9, Tailwind v4, Lightweight Charts**: web UI in `web/` (lockfile committed; oxlint for lint)
- **Streamlit**: fallback UI (Plotly or matplotlib for charts)
- **pytest**: tests

## Common Commands

```bash
# Environment
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

# Run the web UI (013)
npm --prefix web ci                       # once
uvicorn src.api.main:app --reload         # API on 127.0.0.1:8000
npm --prefix web run dev                  # app on localhost:5173 (proxies /api)
npm --prefix web run build && python -m src.api   # demo: API + built app on one address
python -m tests.api.e2e_server --port 8765        # API + built app on synthetic data (no network)

# Web checks
npm --prefix web run typecheck && npm --prefix web run lint && npm --prefix web test && npm --prefix web run build
npm --prefix web run e2e                  # Playwright (needs `npx playwright install chromium` once)
python -m src.api.openapi && npm --prefix web run gen:api   # after changing API shapes
python -m tests.api.export_fixtures       # after changing view shapes

# Run the Streamlit fallback UI
streamlit run src/app/streamlit_app.py

# Run tests
pytest                              # offline fast suite (pyproject sets -m 'not network and not slow')
pytest tests/models                 # one package
pytest tests/app                    # UI service, views, parity, report, sweep and AppTest page tests
pytest tests/api                    # HTTP API, jobs, SSE, holdout lock, OpenAPI and fixture checks (013)
pytest tests/analysis tests/notebooks  # 009 analysis layer and notebook lint
python -m src.analysis.report       # re-render docs/final_report.md from saved tables/figures
pytest tests/models/test_base.py -k leaky   # single test
pytest -m network                   # live Yahoo Finance smoke tests only
pytest -m slow                      # full-training model tests, 200-rep verdict rates, notebook execution; no time limit
pytest --cov=src                    # with coverage (pytest-cov)
```

### Testing conventions
- Unit tests use **synthetic or fixture data** under `tests/fixtures/`. They must not call the network. Mark any test that hits yfinance with `@pytest.mark.network`.
- Test models on known processes. For example, simulate a GARCH(1,1) and check that the fitted parameters land near the true values, and run the Kalman filter on a random walk plus noise.
- Every module in `src/` has a test module. Any code that splits or windows data by time must have a dedicated **leakage test**, for example:
  - perturb future rows and assert that past outputs are unchanged;
  - check that the purge gap is at least the horizon;
  - check that default loading cannot reach the holdout.
- Tests never touch the real `data/` directory. `tests/conftest.py` points `INFO7374_CONFIG_DIR` at a temporary config with a temporary cache, and provides a `FakeFetcher`.
- Keep the RNN and LSTM tests fast: tiny networks, a few epochs, CPU only.

## Spec Kit

This repo uses Spec Kit (`.specify/`). Feature specs, plans and tasks go through the `speckit-*` skills. The constitution is at `.specify/memory/constitution.md`.
