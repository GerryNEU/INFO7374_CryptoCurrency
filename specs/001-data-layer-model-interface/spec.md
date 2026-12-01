# Feature Specification: Data Layer & Unified Model Interface

**Feature Branch**: `001-data-layer-model-interface`

**Created**: 2026-11-30

**Status**: Draft

**Input**: User description: "数据层：从 yfinance 下载指南中所有 ticker 的日线数据（BTC-USD、GC=F、CL=F
和 7 个外汇对），支持指定起止日期；清洗缺失值和异常跳变；计算对数收益；合并因子（DXY、VIX、S&P 500、
ETH-USD、成交量、滚动波动率等），周末缺失的传统市场数据用前向填充。原始数据缓存到 data/raw/，避免重复
下载。同时定义四个模型共用的统一接口。"

## Clarifications

### Session 2026-11-30

- Q: How should detected anomalous jumps be handled?
  → A: Only a spike that reverses the next day counts as a data error and is corrected. All
  other jumps are kept and flagged, and nothing is clipped (FR-009).
- Q: How should external factors be aligned in time with the target?
  → A: Every external factor is lagged by one bar by default, configurable per factor (FR-015).
- Q: Should the data layer correct a one-day spike that reverses the next day with the prior
  close, given that detecting it needs the next bar?
  → A: Yes, correct it, but also keep the original close as a column. Downstream code chooses
  which one to use (FR-009, FR-009a).
- Q: Should the Streamlit UI be able to show and forecast data inside the most recent 6-month
  holdout?
  → A: Dev mode is the default. A final-evaluation switch in configuration enables the holdout,
  and every access is logged (FR-019a).
- Q: What date should the holdout cutoff be set to?
  → A: 2026-06-01. It is fixed and never moved (FR-018).

## User Scenarios & Testing *(mandatory)*

The primary user is the project author (a researcher/modeler). Secondary users are the
forecasting models, the validation/backtest code, and the Streamlit UI. All of them consume this
data layer.

### User Story 1 - Load a clean daily series for any guideline asset (Priority: P1)

The researcher chooses one of the 10 guideline assets and a start/end date. They receive a clean
daily table for that range. The table contains prices and daily log returns and has no
unexplained gaps or bad ticks.

**Why this priority**: every model, backtest and UI view depends on this. Without it nothing else
can be built or demonstrated.

**Independent Test**: request each of the 10 assets for a fixed date range. Each result covers
the requested range on the asset's own trading calendar. It has a log-return column that equals
the difference of log closing prices. It also has a data-quality summary.

**Acceptance Scenarios**:

1. **Given** no local data, **When** the researcher requests BTC-USD from 2020-01-01 to
   2024-12-31, **Then** they receive one row per calendar day in that range (end date
   inclusive), with closing price and log return, and the raw download is saved locally.
2. **Given** a request for EURUSD=X, **When** the data is returned, **Then** it contains
   weekday rows only, with no synthetic weekend rows.
3. **Given** a request whose start date is before an asset's first available date, **When** the
   data is returned, **Then** it starts at the first available date and the quality summary
   states the actual start.
4. **Given** a one-day spike that fully reverses the next day, **When** cleaning runs,
   **Then** the spike close is replaced by the prior valid close and recorded as a correction.
   A large move that does not reverse is kept and flagged.
5. **Given** raw data containing a missing close or an anomalous jump, **When** cleaning runs,
   **Then** each affected date is handled according to the cleaning rules (FR-007 to FR-009)
   and listed in the quality summary.

---

### User Story 2 - Reuse cached raw data instead of re-downloading (Priority: P1)

When the researcher repeats a request, or asks for a sub-range of data already fetched, the
system serves it from the local cache. It downloads only data that is genuinely missing.

**Why this priority**: repeated downloads are slow, can be rate-limited by the provider, and
break reproducibility, because the provider can revise history between downloads.

**Independent Test**: request the same asset/range twice and confirm the second request makes
no download. Request a wider range and confirm only the missing dates are fetched.

**Acceptance Scenarios**:

1. **Given** cached data for GC=F covering 2020–2023, **When** the researcher requests
   2021–2022, **Then** the result comes entirely from the cache with no download.
2. **Given** cached data covering 2020–2023, **When** the researcher requests 2020–2024,
   **Then** only the 2024 portion is downloaded and the cache is extended.
3. **Given** the researcher explicitly asks for a refresh, **When** the request runs, **Then**
   the cache entry is re-downloaded and replaced.

---

### User Story 3 - Build a merged feature panel with external factors (Priority: P2)

For a chosen target asset, the researcher gets one aligned table combining the following:

- the target series
- market factors: the US Dollar Index (DXY), the VIX volatility index, the S&P 500 and ETH-USD
- derived features: volume and rolling volatility

The table follows the target asset's trading calendar. Gaps in traditional-market factors, such
as weekends for crypto targets, are forward-filled.

**Why this priority**: factors enrich the RNN/LSTM inputs and the analysis, but univariate
forecasting (P1) already delivers the course requirement without them.

**Independent Test**: build a panel for BTC-USD over a range that includes weekends and a US
market holiday. Every row has factor values. Weekend and holiday values equal the last available
prior value. No factor value comes from a date after the row's date.

**Acceptance Scenarios**:

1. **Given** target BTC-USD, **When** the panel is built, **Then** with the default one-bar
   factor lag, the Saturday, Sunday and Monday rows all carry Friday's S&P 500, VIX and DXY
   values.
   - The Sunday and Monday rows are flagged as filled, because their reference dates (Saturday
     and Sunday) have no observation.
   - The Saturday row is **not** flagged, because its reference date (Friday) has an
     observation.
2. **Given** target EURUSD=X, **When** the panel is built, **Then** the panel follows the FX
   weekday calendar. ETH-USD weekend observations are not added as extra rows.
3. **Given** a factor with a gap longer than the maximum forward-fill length, **When** the panel
   is built, **Then** the gap is not filled and is reported in the quality summary.
4. **Given** a factor whose history starts later than the target (e.g. ETH-USD before late
   2017), **When** the panel is built, **Then** the earlier rows have that factor missing and
   flagged. Rows are not dropped silently.

---

### User Story 4 - A single model contract shared by GARCH, Kalman, RNN and LSTM (Priority: P1)

The researcher defines one contract that all four models follow. Each model is trained on a
training table and produces forecasts for a test table in one standard output format. The UI,
the validation code and the backtester can then treat models interchangeably.

**Why this priority**: the constitution makes this interface non-negotiable (Principle III). It
must exist before any model is built, so the four model features can be developed against it in
parallel.

**Independent Test**: a trivial reference model, such as a naive last-value forecaster, follows
the contract. A conformance check confirms that the forecast output has the standard columns,
is indexed by the test table's forecast dates, and declares its target type.

**Acceptance Scenarios**:

1. **Given** a model that follows the contract, **When** it is trained on a training table and
   asked to forecast a test table, **Then** it returns one forecast row per test date with the
   standard columns only.
2. **Given** a model declared for the "log_return" target, **When** its output is inspected,
   **Then** the output states the target type.
3. **Given** an attempt to forecast before training, **When** forecasting is requested,
   **Then** a clear error is raised.

---

### User Story 5 - Holdout protection and leakage-safe transforms by default (Priority: P1)

During development, the data layer never hands out the locked final holdout, which is the most
recent 6 months. Any fitted transform (e.g. scaling) is learned from the training window only.

**Why this priority**: constitution Principle II is non-negotiable. The data layer is the
single choke point where the holdout lock can be enforced.

**Independent Test**: with a holdout cutoff configured, a default request reaching past the
cutoff returns data only up to the cutoff. A transform fitted on a training window gives
identical results whether or not later data exists.

**Acceptance Scenarios**:

1. **Given** a configured holdout cutoff, **When** the researcher requests data up to today in
   default mode, **Then** no row on or after the cutoff is returned, and the result states that
   it was truncated.
2. **Given** an explicit final-evaluation mode, **When** data is requested, **Then** holdout
   rows are returned and the access is recorded.
3. **Given** a transform fitted on a training window, **When** values in the test window are
   changed arbitrarily, **Then** the fitted transform parameters do not change.

---

### Edge Cases

- **Download errors**: the provider returns no data, a partial range or an error for a ticker.
  The request fails with a message naming the ticker and the date range. Previously cached data
  is never corrupted.
- **Today's bar**: today's bar is still forming, so it is incomplete and is excluded.
- **No volume (FX)**: FX pairs report zero or no volume. The volume feature is marked
  unavailable for those assets instead of being filled with zeros.
- **Futures rolls**: GC=F and CL=F are continuous front-month series, so contract rolls can
  produce jumps. The jump rules flag them. They are not silently deleted.
- **Negative oil price**: CL=F settled negative (2020-04-20), so the log of the price is
  undefined. The affected dates are reported, and log returns there are marked missing.
- **Start after end**: a start date after the end date, or a range that falls entirely inside
  the holdout in default mode, is rejected with a clear error.
- **Too few observations**: a range with fewer than the minimum number of observations needed
  for rolling features gives missing values for those features and a warning.
- **Last bar of a series**: spike-reversal needs the next bar, so the most recent bar can be
  flagged as a jump but is never corrected. If a later request extends the range, that bar may
  then be corrected. The quality report records this.
- **Ticker aliases**: the guideline also mentions `JPY=X`, `CAD=X` and `CHF=X`. These resolve to
  the canonical tickers. `CNY=X` is not in the default asset universe.

## Requirements *(mandatory)*

### Functional Requirements

**Asset universe & retrieval**

- **FR-001**: The system MUST support exactly the 10 guideline assets:
  - Crypto: BTC-USD
  - Commodities: GC=F, CL=F
  - FX: EURUSD=X, GBPUSD=X, USDJPY=X, USDCHF=X, AUDUSD=X, USDCAD=X, NZDUSD=X

  Each asset is defined in configuration with its asset class and trading calendar.
- **FR-002**: Users MUST be able to request daily data for any supported asset by start and end
  date. The end date is inclusive from the user's perspective.
- **FR-003**: The system MUST retrieve open, high, low, close, adjusted close and volume as
  reported by the provider, without price adjustment.
- **FR-004**: The system MUST reject unsupported tickers and invalid date ranges with a
  descriptive error.

**Caching**

- **FR-005**: The system MUST store raw downloaded data locally, under the project's raw-data
  area, before any cleaning. Repeat requests MUST be served from this store without contacting
  the provider.
- **FR-006**: When a request extends beyond the cached range, the system MUST fetch only the
  missing dates and merge them into the cache. Users MUST be able to force a full refresh. Bars
  for the current, incomplete day MUST NOT be cached.

**Cleaning**

- **FR-007**: Missing values in the target series MUST NOT be forward-filled. A missing close
  that would create an artificial zero return makes the row invalid. Invalid rows are dropped,
  and every dropped date is recorded in the quality report.
- **FR-008**: The system MUST detect anomalous jumps. A jump is a daily log return whose size
  exceeds a configurable multiple of a robust rolling dispersion measure, computed from past
  data only.
- **FR-009**: Detected jumps MUST be handled as follows.
  - **Spike-and-reversal (data error).** A detected jump counts as a data error only when both
    of the following hold:
    - The next day's log return is also flagged as a jump and has the opposite sign.
    - The price returns to within a configurable tolerance of the pre-jump level.

    The tolerance defaults to 1 robust dispersion unit. The erroneous close MUST be corrected
    by replacing it with the prior valid close, and the correction MUST be recorded.
  - **Real move.** Every other detected jump MUST be kept unchanged and flagged. This covers
    genuine crashes and rallies as well as futures roll gaps.
  - **No clipping.** Jumps MUST NOT be clipped or winsorized.
- **FR-009a**: Every clean series MUST keep the original provider close as a separate column
  (`close_raw`), alongside the corrected close.
  - Default behaviour: the corrected close, together with its correction flag, is the default
    input for modelling and backtesting.
  - Opting out: downstream features MUST be able to choose the raw close instead. That choice
    gives a strictly real-time-faithful series, because a spike correction depends on the next
    bar.
  - Log returns: log returns MUST be available for whichever close is selected.
- **FR-010**: The system MUST produce a per-request data-quality report with the following:
  - the actual date span
  - the row count
  - the dropped dates
  - the filled dates and the method used for each
  - the detected jumps and how each was handled
  - the unavailable features

**Returns**

- **FR-011**: The system MUST compute daily log returns as `r_t = ln(Close_t) − ln(Close_{t−1})`
  on the cleaned closing price. It MUST also make both targets ("price" and "log_return")
  available from the same table.

**Factor panel**

- **FR-012**: The system MUST be able to build a merged panel for a target asset. By default it
  includes these market factors:
  - US Dollar Index
  - VIX
  - S&P 500
  - ETH-USD

  It also includes these derived features:
  - the target's volume
  - the target's rolling volatility over configurable windows
  - the factors' log returns

  The factor list MUST be configurable, and new factors MUST be addable through configuration
  alone.
- **FR-013**: The panel MUST follow the target asset's own trading calendar. Factor values
  missing on target-calendar dates, such as weekends and holidays of traditional markets, MUST
  be forward-filled from the most recent prior observation. Each filled value MUST be flagged.
- **FR-014**: Forward-filling MUST be limited to a configurable maximum number of consecutive
  days (default 4, which covers a weekend plus an adjacent holiday). Longer gaps MUST stay
  missing and be reported.
- **FR-015**: Factor timing rule: a factor value attached to the target's row for date *t* MUST
  have been observable no later than the target's close on *t*.
  - **Default lag.** By default, every external market factor MUST be lagged by one bar on the
    target calendar. The value attached to row *t* is the factor's latest observation on or
    before *t−1*. The external factors are DXY, VIX, S&P 500, ETH-USD and any added through
    configuration.
  - **Lag configuration.** The lag MUST be configurable per factor and MUST NOT be less than 0.
  - **Default ordering.** The one-bar lag is applied before forward-filling.
  - **Target-derived features.** Features derived from the target itself (its volume and
    rolling volatility) are not lagged, because they are known at the target's close on *t*.
- **FR-016**: Rolling and derived features MUST be computed from data up to and including date
  *t* only. No centered or forward-looking windows are allowed.
- **FR-017**: Derived features MUST NOT be computed for assets that do not provide them (for
  example, volume for FX pairs). Such features MUST be marked unavailable, not filled with
  zeros.

**Leakage safety & holdout (Constitution Principle II)**

- **FR-018**: The system MUST read a fixed holdout cutoff date from configuration. In default
  (development) mode, no data on or after the cutoff may be returned for the target or for any
  factor.
  - The cutoff is **2026-06-01**. Changing it after development has started MUST be done
    through a recorded amendment, not a silent edit.
  - In dev mode, provider downloads MUST also stop before the cutoff. Holdout data is therefore
    never fetched or cached until final-evaluation mode is enabled.
- **FR-019**: Holdout data MUST be retrievable only through an explicit final-evaluation mode,
  and every such access MUST be recorded with a timestamp.
- **FR-019a**: The default access mode MUST come from configuration, with the default value
  `dev`. Interactive consumers such as the Streamlit UI MUST use this configured mode and MUST
  NOT override it.
  - **Dev mode.** If a requested end date falls inside the holdout, the result is truncated at
    the cutoff. The truncation MUST be visible to the caller (`truncated_by_holdout`), so the UI
    can explain it to the user.
  - **Final-evaluation mode.** Switching to final-evaluation mode is done only by editing the
    configuration switch. Every holdout access made in that mode is logged under FR-019.
- **FR-020**: Any fitted transform the data layer provides, such as scaling or normalization,
  MUST support being fitted on a training table and then applied to other tables. Its fitted
  state MUST depend only on the training table.

**Unified model interface (Constitution Principle III)**

- **FR-021**: The system MUST define one model contract with three parts:
  1. a training operation that accepts a training table;
  2. a forecasting operation that accepts a test table and returns a forecast table;
  3. a declared target type, either "price" or "log_return".
- **FR-022**: The forecast table MUST follow a standard schema:
  - It is indexed by the forecast dates of the test table.
  - It has a required predicted-value column.
  - It MAY include optional standard columns: predicted volatility, and lower and upper
    prediction-interval bounds.
  - Model-specific columns are not permitted.
- **FR-023**: The contract MUST specify the shape of the input tables (date index, target
  column, optional factor columns), so that any panel from FR-012 is a valid input.
- **FR-024**: The contract MUST define the forecast horizon as a parameter read from
  configuration. Forecasts MUST state which horizon they are for.
- **FR-025**: Calling the forecasting operation on an untrained model MUST produce a clear
  error.
- **FR-026**: A conformance check MUST be provided that any model can be run against to verify
  it follows FR-021 to FR-025.

**Configuration & reproducibility (Constitution Principle V)**

- **FR-027**: All of the following MUST come from configuration, not from fixed values in code:
  - the asset list
  - the factor list and factor tickers
  - the rolling windows
  - the jump threshold
  - the reversal tolerance
  - the factor lags
  - the forward-fill limit
  - the holdout cutoff
  - the horizon

### Key Entities

- **Asset**: a tradable instrument in the guideline universe. Its attributes are:
  - ticker and canonical name
  - asset class (crypto, commodity or FX)
  - trading calendar (7-day or weekday)
  - whether it has volume
  - aliases
- **Raw Price Record**: provider-reported daily bars for one ticker, stored as downloaded,
  together with the date range they cover and when they were retrieved.
- **Clean Series**: the cleaned daily table for one asset. It has the corrected close, the
  original provider close, the log return and per-row quality flags (jump, corrected).
- **Factor**: an external market series (DXY, VIX, S&P 500, ETH-USD) or a derived feature
  (volume, rolling volatility), with its source ticker, calendar and availability rule.
- **Feature Panel**: the target clean series joined with its factors on the target calendar,
  with flags marking filled values.
- **Data Quality Report**: a per-request record of span, row count, drops, fills, jumps and
  unavailable features.
- **Holdout Policy**: the fixed cutoff date, the access mode (development or final evaluation)
  and the access log.
- **Forecaster Contract**: the train/forecast operations, the target type and the horizon that
  every model follows.
- **Forecast Table**: the standard-schema output of any model.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For all 10 guideline assets, a researcher can get a clean price-and-return series
  for any valid date range in a single request, with no manual data fixing.
- **SC-002**: A repeated request for an already-cached asset and range completes in under
  1 second and makes zero calls to the data provider.
- **SC-003**: 100% of rows in a feature panel have every factor value either present, flagged as
  forward-filled, or flagged as unavailable. No value is ever silently missing.
- **SC-004**: In 100% of automated leakage checks:
  - no factor or derived feature on any row uses information dated after that row;
  - no default-mode request returns data on or after the holdout cutoff.
- **SC-005**: A trivial reference model following the unified contract passes the conformance
  check, and so does each of the four project models once built.
- **SC-006**: Every cleaning action (drop, fill, jump handling) can be traced from the quality
  report back to the specific date and rule that triggered it.

## Assumptions

- **Data source**: the guideline's data source (Yahoo Finance) is used. Its daily bars, time
  zones and occasional historical revisions are accepted as they are. Default factor tickers:
  - US Dollar Index: `DX-Y.NYB`
  - VIX: `^VIX`
  - S&P 500: `^GSPC`
  - ETH-USD: `ETH-USD`
- **Canonical FX tickers**: the guideline's first table gives the canonical FX tickers. The
  page-3 aliases map to them, and USD/CNY is excluded from the default universe.
- **Calendar**: "Calendar day" for BTC means the provider's UTC daily bar. FX and futures follow
  the provider's weekday bars.
- **Rolling volatility windows**: default 20 and 60 trading bars, and they can be changed in
  configuration.
- **Jump detection**: the default rule is |log return| above 8 times the *scaled* rolling median
  absolute deviation (MAD × 1.4826, a robust stand-in for the standard deviation) over the past
  60 bars. The reversal tolerance uses the same unit. Both can be changed in configuration.
- **Rate limits**: the provider's rate-limit and other errors are surfaced as
  `DataUnavailableError`. There is no automatic retry.
- **Holdout cutoff**: fixed at 2026-06-01, which is 6 months before development started on
  2026-12-01. It does not move with "today".
- **Out of scope**: intraday data, assets outside the guideline, the models themselves, the
  walk-forward splitter, strategies and the UI. Those are separate features. This feature
  provides only the shared contract they build on.
- **Network tests**: automated tests use local fixture data. Live provider access is exercised
  only by explicitly marked network tests.
