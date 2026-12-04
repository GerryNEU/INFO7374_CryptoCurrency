# INFO7374 Crypto/FX Forecasting & Trading Constitution

## Core Principles

### I. Guideline Fidelity

The course guideline (`docs/Final Project Guideline_FX_Cryptocurrency.pdf`) is the source of truth
for scope.

- The system MUST support all four model families: GARCH, Kalman Filter, RNN and LSTM.
- Every model MUST support both targets: price and log return
  (`r_t = diff(log(Close))`).
- Every ticker in the guideline's asset universe MUST be selectable. That universe is BTC-USD,
  GC=F, CL=F, the seven major FX pairs and USD/CNY (`CNY=X`, listed on page 3 of the guideline).
  The canonical list lives in `configs/assets.yaml`.
- The UI MUST let the user choose an asset, start date, end date, model and target, and MUST show
  the forecasts, error metrics and backtest results. The UI framework is not prescribed by the
  guideline.
  - The primary UI is a React (Vite + TypeScript) front end served by a FastAPI backend
    (feature 013). The Streamlit app (`src/app/streamlit_app.py`) remains a supported fallback until
    013 is merged and declared stable. Removing it later is an ordinary feature and needs no
    amendment, provided the primary UI still meets this rule.
  - The API layer MUST be a thin adapter over `src/app/service.py` and `src/app/backtesting.py`. No
    model, validation, backtest or metric logic may live in the API or the front end; both UIs MUST
    produce identical numbers for the same request.
  - Every UI MUST refuse to run when `holdout.mode` is not `dev`.
  - Long runs MUST report per-fold progress and MUST support cancellation.
- Work beyond the guideline, such as backtesting and BTC-focused analysis, MUST NOT replace or
  weaken any required capability.

Rationale: this is a graded course project, and every required capability is part of the
assessment.

### II. Leakage Prevention & Data Partitioning (NON-NEGOTIABLE)

No forecast, evaluation or backtest may use information that would not have been available at the
decision time.

- **Train-window-only fitting.** Scalers, normalizers and every other feature transform MUST be
  fit only on the current training window.
  - Rolling statistics, lag features and target transforms are all covered by this rule.
  - A fitted transform MAY be applied to the test window. It MUST NOT be refit on test data,
    validation data or the full series.
- **Chronological order.** Splits MUST be chronological, and time-series data MUST never be
  shuffled.
- **Purge gap.** Every walk-forward fold MUST leave a purge gap between the last training
  observation and the first test observation.
  - The gap, measured in bars, MUST be at least the forecast horizon `h`.
  - The gap length MUST come from configuration.
  - The splitter MUST raise an error if the configured gap is smaller than `h`.
- **Locked final holdout.** The most recent 6 months of each asset's data form the final holdout
  set.
  - The holdout cutoff date MUST be fixed in `configs/`, so the holdout doesn't shift as new data
    arrives.
  - During development and hyperparameter tuning, no code path may read holdout data. That
    includes data loading, EDA, feature engineering, model selection and notebooks.
  - The data loader MUST exclude the holdout by default. It MAY load the holdout only through an
    explicit final-evaluation switch.
  - The holdout MAY be evaluated only after the model and its configuration are frozen, and the
    run MUST be recorded.
- **No look-ahead in trading.** A signal generated from data up to bar *t* MUST execute no earlier
  than bar *t+1*.

Rationale: leakage silently inflates both forecast accuracy and backtest returns. The purge gap
stops overlapping forecast horizons from leaking labels across folds. An untouched holdout is the
only unbiased estimate of performance once model selection is done.

### III. Unified Model Interface (NON-NEGOTIABLE)

Every model in `src/models/` MUST implement the same interface, defined once in a shared base
class:

- `fit(train_df) -> self`
- `predict(test_df) -> pd.DataFrame`

The output of `predict` MUST follow one standard schema:

- It MUST use a `DatetimeIndex` that matches the forecast timestamps for `test_df`.
- It MUST include a `y_pred` column.
- Optional columns, such as `sigma` and prediction-interval bounds, MUST have names declared in
  the base class.
- Model-specific output columns are not allowed.

Other rules for models:

- Each model MUST declare its `target`, either `"price"` or `"log_return"`.
- Models that work natively on returns, such as GARCH, MUST rebuild the price path when the
  target is price.
- RNN and LSTM regressors MUST use a linear output layer and MSE loss.
- **Direction-classification extension.** A softmax direction classifier is the one allowed
  exception to the single forecaster interface. It MUST:
  - subclass one shared, separately declared base class (`DirectionClassifier`) with
    `fit(train_df) -> self` and `predict(test_df) -> pd.DataFrame`;
  - return a frame indexed like `test_df` with exactly the declared columns `p_down`, `p_flat`,
    `p_up` (probabilities summing to 1) and `y_class` (−1, 0 or +1), and no other columns;
  - obey the same information-set rule as forecasters (row *i* uses only training data and test
    rows ≤ *i − h*), verified by its own conformance check with a perturbation leakage test.

  Consumers MAY depend on this contract as well as the forecaster contract, but only through the
  model registry and the classifier's declared result types.
- The UI, validation code and backtester MUST depend only on these declared interfaces and
  schemas.

Rationale: a single contract lets the four models be swapped, compared fairly and backtested by
the same code paths.

### IV. Realistic Backtesting with Transaction Costs (NON-NEGOTIABLE)

Every backtest MUST include transaction costs.

- The default cost is **0.1% per side** (10 bps), charged on the notional of every entry and every
  exit.
- The cost rate MUST be set in `configs/`.
- A zero-cost run MAY be shown only as a labelled comparison, alongside the net-of-cost result.
- Reported backtest results MUST state the following:
  - the asset
  - the date range
  - the validation scheme
  - the cost assumption
  - both gross and net performance

Rationale: strategies built on short-horizon forecasts trade often, so ignoring costs can turn a
losing strategy into an apparent winner.

### V. Reproducibility & Configuration (NON-NEGOTIABLE)

Every experiment MUST be reproducible from code plus configuration.

- Random seeds MUST be fixed for Python `random`, NumPy and PyTorch. The seed comes from
  configuration.
- All of the following MUST live in YAML files under `configs/`, never as literals in code:
  - hyperparameters
  - forecast horizon
  - purge gap
  - holdout cutoff
  - cost rate
  - asset metadata
  - backtest settings
- Annualization factors MUST come from each asset's class: BTC trades 7 days a week, FX 5 days a
  week, and futures follow exchange calendars. They MUST NOT be hard-coded.
- Downloaded data MUST be cached under `data/raw/`, and that directory MUST stay out of git.

Rationale: reported metrics have to be reproducible for grading and for honest comparison between
models.

### VI. Code Organization: Logic in `src/`, Notebooks for Exploration

- All production logic MUST live in `.py` modules under `src/`. That includes data loading,
  transforms, splitting, models, validation, strategies, backtesting, the UI service layer and the
  HTTP API (`src/api/`).
- The React front end under `web/` is presentation only: it renders what the API returns and
  validates input for usability, but MUST NOT compute any forecast, metric or backtest figure that
  is displayed as a result.
- Notebooks under `notebooks/` are limited to exploration and plotting.
- Notebooks MUST import from `src/`.
- Notebooks MUST NOT define logic that a result or the app depends on.

Rationale: code in notebooks cannot be tested, reused or reviewed reliably.

### VII. Test Coverage & Leakage Tests (NON-NEGOTIABLE)

- Every module in `src/` MUST have pytest tests under `tests/`, organized to mirror `src/`.
- Any code that splits or windows data by time MUST have dedicated leakage tests. That includes
  splitters, transform pipelines, feature builders, walk-forward loops and signal generation.
  These tests MUST prove all of the following:
  - no test-window data influences a fitted transform or a fitted model
  - the purge gap is at least the horizon
  - default data loading cannot reach the holdout
  - signals at *t* use only data up to *t*
- Unit tests MUST run offline on synthetic or fixture data.
- Any test that downloads from yfinance MUST be marked `@pytest.mark.network`.
- Model tests MUST check that known parameters are recovered from simulated processes.
- Neural-network tests MUST stay fast: tiny models, few epochs, CPU only.

Rationale: leakage bugs leave no visible trace in the results, so the only reliable guard is a
test written specifically to catch them.

## Technology & Data Constraints

- Language: Python 3.11+, with the virtualenv in `.venv/`.
- Data: `yfinance` daily bars, downloaded with
  `yf.download(ticker, start, end, interval="1d", auto_adjust=False)`. `end` is exclusive, and
  the `Close` column is the series to model.
- Libraries: `arch` for GARCH, `statsmodels` for state-space models and diagnostics, `PyTorch`
  for RNN and LSTM, `pandas`/`NumPy` for data handling, `FastAPI` + `Pydantic` for the HTTP API,
  and `Streamlit` for the fallback UI.
- Front end: Node (LTS), Vite, React and TypeScript under `web/`. Front-end dependencies are pinned
  through a committed lockfile.
- New core dependencies MUST be justified in the relevant plan.
- Layout: `configs/`, `data/`, `src/{data,models,validation,strategy,app,api}/`, `web/`,
  `notebooks/` and `tests/`, as described in `CLAUDE.md`.
- UI data loading MUST be cached so the UI does not re-download on every interaction: the API
  caches server-side; the Streamlit fallback keeps `st.cache_data`.

## Development Workflow & Quality Gates

- Features follow the Spec Kit flow: `/speckit-specify` → `/speckit-plan` → `/speckit-tasks` →
  `/speckit-implement`.
- Each plan MUST include a Constitution Check against Principles I–VII.
- Before merging, `pytest -m "not network"` MUST pass. When `web/` changes, its typecheck, build
  and test scripts MUST also pass.
- Any change that touches time splitting, transforms, models, validation or strategy code MUST
  include or update the tests that Principle VII requires.
- Work happens on feature branches, which are merged into `main`.
- Reported forecast metrics MUST state:
  - the asset
  - the date range
  - the target
  - the horizon
  - the validation scheme
  - whether the metrics come from walk-forward or from the final holdout

## Governance

- This constitution takes precedence over other project conventions. `CLAUDE.md` provides
  runtime development guidance and MUST stay consistent with it.
- If either document conflicts with the course guideline PDF, the guideline wins, and this
  constitution MUST be amended to match.
- Principles marked NON-NEGOTIABLE MUST NOT be waived through Complexity Tracking. They can change
  only through an amendment.
- An amendment MUST update this file, record a Sync Impact Report and bump the version:
  - MAJOR: a principle is removed or redefined.
  - MINOR: a principle or section is added, or guidance is materially expanded.
  - PATCH: wording is clarified.
- Every spec, plan and review MUST verify compliance.
- Deviations from principles that are not NON-NEGOTIABLE MUST be justified in the plan's
  Complexity Tracking section.

**Version**: 2.2.0 | **Ratified**: 2026-11-30 | **Last Amended**: 2026-12-03
