# Phase 0 Research: Data Layer & Unified Model Interface

Each entry is recorded as **Decision**, then **Rationale**, then **Alternatives considered**.

## R1. Downloading from Yahoo Finance

- **Decision**: call `yf.download` once per ticker with these settings:
  - `interval="1d"`, `auto_adjust=False`, `actions=False`
  - `progress=False`, `multi_level_index=False`
  - `end = requested_end + 1 day`, because yfinance treats `end` as exclusive

  Keep these columns: `Open, High, Low, Close, Adj Close, Volume`. Normalize the index to a
  tz-naive `DatetimeIndex` named `date`.

  All network access goes through a `Fetcher` protocol with a single method,
  `fetch(ticker, start, end) -> DataFrame`. Tests inject a fixture-backed fake fetcher, so unit
  tests never use the network (Constitution VII).
- **Rationale**:
  - This matches the guideline's own download snippet.
  - Recent yfinance versions return MultiIndex `(Price, Ticker)` columns even for one ticker.
    `multi_level_index=False` turns that off.
  - The injectable fetcher isolates provider quirks, such as rate-limit errors, empty frames and
    schema drift, in one place.
- **Alternatives considered**:
  - `yf.Ticker(t).history()` was rejected. It defaults to adjusted prices and attaches an
    exchange time zone, which adds a normalization step.
  - Batch-downloading several tickers in one call was rejected. A failure in one ticker hides
    the others, and the per-ticker cache becomes harder to maintain.

## R2. Raw cache format and incremental refresh

- **Decision**: store one Parquet file per ticker, `data/raw/{slug}.parquet`. The slug is the
  ticker with `=^.-` replaced by `_` (e.g. `EURUSD_X`, `GSPC`).

  Each Parquet file has a JSON sidecar, `{slug}.meta.json`, with these fields:
  - `ticker`
  - `covered_start` and `covered_end`: the requested range already fetched, not just the dates
    that had data
  - `fetched_at`
  - `yfinance_version`

  A request is handled in four steps:
  1. Compute the missing head and tail intervals against the covered range.
  2. Fetch only those intervals.
  3. Merge on `date`, with newer rows winning.
  4. Write atomically: write to a temporary file, then rename it.

  A `refresh=True` request ignores the cache.

  In `dev` mode, the end of every fetch is clamped to `holdout.cutoff − 1 day`, so holdout bars
  are never downloaded or cached (spec FR-018). After the switch to `final_eval`, the coverage
  logic fetches the missing tail as usual.

  Rows dated on or after the current UTC date are never written, because today's bar is still
  forming.
- **Rationale**:
  - Tracking the *requested* coverage rather than the data dates stops weekends, holidays and
    pre-listing periods from being re-fetched forever.
  - Parquet keeps column types and loads well under 1 s (SC-002).
  - The atomic rename means a failed download never corrupts the cache (Edge Case).
- **Alternatives considered**:
  - CSV was rejected: slower, and it loses types.
  - One combined store such as SQLite or HDF5 was rejected as more machinery than 13 tickers
    justify.
  - `requests-cache` at the HTTP layer was rejected: yfinance's internal HTTP calls are opaque,
    and caching them gives no range-level control.
- **New dependency**: `pyarrow`, the Parquet engine. Justified by the speed and type fidelity
  above.

## R3. Asset and factor tickers and calendars

- **Decision**: `configs/assets.yaml` lists the 10 guideline assets. Each entry has:
  - `ticker`, `name`, `asset_class`
  - `calendar` (`7d` or `weekday`)
  - `has_volume`
  - `aliases`

  The aliases are `JPY=X→USDJPY=X`, `CAD=X→USDCAD=X` and `CHF=X→USDCHF=X`. FX pairs have
  `has_volume: false`.

  The default factors are:

  | Factor | Ticker | Transform | Lag |
  |--------|--------|-----------|-----|
  | DXY | `DX-Y.NYB` | `log_return` | 1 |
  | VIX | `^VIX` | `level` | 1 |
  | S&P 500 | `^GSPC` | `log_return` | 1 |
  | ETH-USD | `ETH-USD` | `log_return` | 1 |

  The VIX level is meaningful on its own, while the other series are non-stationary in levels.
- **Rationale**: the spec requires that factors can be added or removed through configuration
  alone (FR-012, FR-027).
- **Alternatives considered**: the dollar index future `DX=F` was rejected. It has roll gaps
  that the spot index does not.

## R4. Calendar alignment, one-bar lag and forward-fill (FR-013–FR-015)

- **Decision**: the panel index is the cleaned target's own dates.

  For each factor:
  1. Compute its transform (`log_return` or `level`) on the factor's **own** calendar.
  2. For every target row *t*, let `prev(t)` be the previous target date. With `lag = L`, the
     reference date is the target date `L` rows before *t*.
  3. Attach the factor's latest observation dated on or before that reference date, using
     `pd.merge_asof(direction="backward")`.
  4. The value is valid only if `ref_date − obs_date ≤ ffill_max_days` (4 calendar days).
     Otherwise it is set to NaN and marked `unavailable`.
  5. It is flagged `filled` when `obs_date < ref_date`.
- **Rationale**:
  - The factor's return is computed on its own calendar, so a weekend-spanning S&P return is a
    real Friday→Monday return, not two synthetic zeros.
  - The as-of join with a backward direction and a lagged reference date makes look-ahead
    impossible by construction, and that property is easy to test.
  - This reproduces the Saturday/Sunday/Monday → Friday behaviour required by spec US3 #1.
- **Alternatives considered**:
  - Reindexing to the target calendar, forward-filling and then shifting was rejected. It
    computes factor returns on filled data, which creates zero returns on weekends.
  - Calendar-day shifting was rejected because it is wrong for weekday targets.

## R5. Anomalous-jump detection and spike-reversal correction (FR-008, FR-009)

- **Decision**:
  - **Dispersion.** `d_t = 1.4826 · MAD(r_{t−60..t−1})`. The window covers the past bars only,
    excluding *t*. It needs at least 20 observations, and no detection happens before then.
  - **Jump.** A bar is a jump when `|r_t| > k · d_t`, with `k = 8`.
  - **Spike-reversal.** A jump at *t* is treated as a data error when all of the following hold:
    - *t+1* is also a jump;
    - `sign(r_{t+1}) = −sign(r_t)`;
    - `|ln(P_{t+1}/P_{t−1})| ≤ tol · d_t`, with `tol = 1`.
  - **Raw close kept.** The original close is always kept as `close_raw` (FR-009a). With
    `price_source="raw"`, the correction is not applied, so the series is strictly real-time
    faithful. The `corrected` default is what the clarification chose.

    The correction sets `P_t := P_{t−1}`, sets the `corrected` flag and adds an entry to the
    report.
  - **Other jumps.** All other jumps get the `jump` flag and are left unchanged.
  - **Last bar.** The last bar of a series has no *t+1*, so it is never corrected. It can only
    be flagged as a jump (spec Edge Cases).
  - **Returns.** Log returns are recomputed after correction.
- **Leakage note (Constitution II)**: the correction uses bar *t+1* to fix bar *t*. We classify
  this as repairing a **provider recording error**: the market never traded at the spike price.
  It is not market information taken from the future. The safeguards are:
  - every correction is flagged per row and listed in the quality report;
  - corrections are expected to be rare;
  - the leakage tests for splitting and modelling (future features) work on the cleaned series
    as the "ground-truth history".

  This interpretation is surfaced to the user in the plan summary.
- **Rationale**: this is a robust, scale-free rule that works the same way for BTC, FX and
  futures, and it matches clarification Q1 = B.
- **Alternatives considered**:
  - A rolling standard deviation was rejected because outliers inflate it.
  - Hampel filtering on price levels was rejected because it changes real moves.

## R6. Missing values and invalid prices (FR-007, edge cases)

- **Decision**:
  - The target close is never forward-filled.
  - Rows whose `Close` is NaN are dropped and recorded as `dropped: missing_close`.
  - Rows with `Close ≤ 0` (CL=F on 2020-04-20) are kept for the price target. `log_return` is
    set to NaN on that row and on the next row, and both are recorded as
    `log_return_undefined`.
  - Duplicate dates keep the last row.
  - The index is sorted ascending.
- **Rationale**: this follows FR-007 and the edge case for the negative oil price. Keeping the
  price row preserves the guideline's "price" target.
- **Alternatives considered**: adding an offset to CL=F before taking the log was rejected. It
  changes what the returns mean.

## R7. Holdout lock (FR-018, FR-019)

- **Decision**:
  - `configs/data.yaml` sets `holdout.cutoff: 2026-06-01`, 6 months before development
    started on 2026-12-01. It is a fixed date and never computed from today.
  - `HoldoutPolicy` truncates **every** series returned by the loader, target and factors, to
    `date < cutoff`, unless `holdout.mode: final_eval` is set in `configs/data.yaml`.
  - The mode is read from configuration only, and there is no function argument to change it.
    The UI therefore cannot unlock the holdout by itself (clarification, FR-019a). Truncation
    is surfaced through `QualityReport.truncated_by_holdout`.
  - `HoldoutPolicy.fetch_end(end)` clamps download ranges in `dev` mode (see R2). The holdout is
    therefore enforced both at download time and at load time.
  - Every `final_eval` access appends a JSON line to `data/holdout_access.log` with the
    timestamp, ticker and range.
  - The policy sits inside the public loader and panel functions. Callers cannot get raw data
    any other way, because the cache module is internal (prefixed `_`).
- **Rationale**: there is a single choke point that is easy to test, which satisfies
  Constitution II.
- **Alternatives considered**:
  - Storing the holdout in a separate directory was rejected. Downloads would still fetch it,
    and nothing would stop a direct read.

## R8. Train-window-only transforms (FR-020)

- **Decision**: `src/data/transforms.py` provides a minimal `FittedTransform` protocol, with
  `fit(df) -> self`, `transform(df)` and `fit_transform(df)`.

  It includes a `StandardScaler` (per-column mean and std) that stores its fitted state in
  `self.params_`. `transform()` before `fit()` raises `NotFittedError`.

  This feature does not use scikit-learn.
- **Rationale**:
  - Only a z-score is needed now, so adding a large dependency for it is not worth it.
  - The protocol makes the leakage test simple: fit on train, change the test data, and check
    that the parameters are identical.
- **Alternatives considered**: `sklearn.preprocessing.StandardScaler` was rejected for now. The
  protocol lets it be wrapped later if the RNN/LSTM features need more.

## R9. Unified forecaster contract (FR-021–FR-026)

- **Decision**:
  - **Base class.** Abstract `BaseForecaster` with:
    - class attribute `name`;
    - constructor arguments `target ∈ {"price","log_return"}` and `horizon: int ≥ 1`, both
      from config;
    - `fit(train_df) -> self`;
    - `predict(test_df) -> pd.DataFrame`.
  - **Input frame.** A panel-shaped frame. The target column is `close` for price and
    `log_return` for log returns.
  - **Output frame.**
    - Indexed by `test_df.index`, so each row is the forecast *for* that date.
    - Required column `y_pred`. Optional standard columns `sigma`, `lower`, `upper`.
    - `df.attrs` holds `{"model", "target", "horizon"}`.
  - **Information-set rule.** The forecast for date *t* may use the training rows plus only the
    `test_df` rows dated at or before the target date `horizon` rows before *t*. Models
    condition on these rows as they arrive, without refitting.
  - **Conformance check.** `check_conformance(model, train_df, test_df)` verifies the following:
    1. the schema and index;
    2. the attrs;
    3. that calling `predict` before `fit` raises `NotFittedError`;
    4. a **perturbation leakage test**: for sampled *t*, change every `test_df` row after
       `t − horizon`, and `y_pred[t]` must stay identical.
  - **Reference model.** `NaiveForecaster`, the last observed value, is the reference
    implementation.
- **Rationale**:
  - Indexing by the forecast date lines `y_pred` up directly with `y_true` for metrics and
    backtests.
  - The perturbation check enforces Constitution II/VII for *every* model with one reusable
    test.
- **Alternatives considered**:
  - Indexing by the forecast origin was rejected. Every consumer would have to shift by the
    horizon, which invites off-by-one leaks.
  - Adding `target` and `horizon` as columns was rejected because they are constant metadata,
    and the spec forbids extra columns.

## R10. Configuration, seeds and test tooling

- **Decision**:
  - **Configuration files.** YAML files are loaded by `src/config.py` into frozen dataclasses
    that validate on load. There are three files:
    - `assets.yaml`: assets and factors;
    - `data.yaml`: cache, cleaning, fill limit, rolling windows, holdout and log path;
    - `experiment.yaml`: `seed` and `horizon`.
  - **Seeds.** `src/seed.py: set_seed(seed)` seeds `random` and `numpy`, and `torch` if it is
    installed.
  - **Project file.** `pyproject.toml` holds:
    - the pytest settings: `pythonpath=["."]`, `markers=["network: ..."]`,
      `addopts="-m 'not network'"`;
    - the project metadata.

    `requirements.txt` lists the runtime dependencies.
  - **Python version.** Python 3.12, which matches the existing `.venv`.
- **Rationale**: this satisfies Constitution V and the test commands in `CLAUDE.md`.
- **Alternatives considered**:
  - pydantic was rejected as an extra dependency; dataclasses plus explicit checks are enough.
  - Hydra was rejected as overkill.
