# Data Model: Data Layer & Unified Model Interface

All dates use a tz-naive `DatetimeIndex` named `date`, sorted ascending with no duplicates.

## Asset (`configs/assets.yaml → assets[]`)

| Field | Type | Rules |
|---|---|---|
| `ticker` | str | Unique. Canonical ticker as used by the data source. |
| `name` | str | Display name, e.g. "Bitcoin", "EUR/USD". |
| `asset_class` | enum `crypto \| commodity \| fx` | |
| `calendar` | enum `7d \| weekday` | BTC uses `7d`. All other assets use `weekday`. |
| `has_volume` | bool | `false` for the 7 FX pairs. |
| `aliases` | list[str] | Must resolve uniquely across all assets, e.g. `JPY=X`. |

Exactly 10 assets (FR-001). Unknown tickers or aliases raise `UnknownAssetError`.

## Factor (`configs/assets.yaml → factors[]`)

| Field | Type | Rules |
|---|---|---|
| `key` | str | Column prefix, e.g. `dxy`, `vix`, `spx`, `eth`. Unique. |
| `ticker` | str | Data-source ticker. |
| `transform` | enum `log_return \| level` | Computed on the factor's own calendar. |
| `lag` | int ≥ 0 | Default 1 (FR-015). |

Derived target features, configured in `data.yaml`:

- `log_volume`: computed only if `has_volume` is true. The value is log(1 + Volume). The raw
  `volume` column from the clean series is kept next to it.
- `vol_{w}`: rolling standard deviation of `log_return` over each `w` in `rolling_windows`
  (default `[20, 60]`). The window is trailing and includes *t*.

## Raw Price Record (`data/raw/{slug}.parquet` + `{slug}.meta.json`)

- **Columns**: `open, high, low, close, adj_close, volume` (float64). The values are the
  provider's, unadjusted.
- **Meta fields**:
  - `ticker`
  - `covered_start`, `covered_end`: the requested coverage, inclusive
  - `fetched_at` (ISO UTC)
  - `yfinance_version`
- **Invariants**:
  - No row is dated on or after the UTC date of `fetched_at`.
  - Writes are atomic.

## Clean Series (returned by `load_series`)

| Column | Type | Notes |
|---|---|---|
| `close` | float | The selected close: corrected (default) or raw, depending on `price_source`. Never forward-filled. |
| `close_raw` | float | The original provider close. It is always present (FR-009a). |
| `log_return` | float | `ln(close_t) − ln(close_{t−1})`, computed on the **selected** `close`. NaN on the first row and around `close ≤ 0`. |
| `volume` | float | Present only when `has_volume` is true. |
| `flag_jump` | bool | Detected jump that was kept unchanged. |
| `flag_corrected` | bool | A spike-reversal was detected on this row. With `price_source="corrected"`, the close was replaced by the prior close. With `"raw"`, the flag is informational only. |

The `price_source` argument takes `corrected` (default) or `raw`. `raw` gives a series that is
strictly faithful to real time, because a correction depends on the next bar. The panel columns
follow the same choice.

The quality report is attached as a `QualityReport` object, not stored as columns.

## Feature Panel (returned by `build_panel`)

The panel is the clean series, plus `vol_{w}` columns, plus these columns for each factor `k`:

| Column | Notes |
|---|---|
| `{k}` | Factor value after transform, lag and as-of join. |
| `{k}__filled` | True when the source observation is older than the reference date. |
| `{k}__unavailable` | True when the value is NaN because the gap exceeded `ffill_max_days` or the factor had not started yet. |

The index is the cleaned target dates (FR-013).

## Data Quality Report

| Field | Type |
|---|---|
| `ticker` | str |
| `requested_start`, `requested_end` | date |
| `actual_start`, `actual_end` | date |
| `n_rows` | int |
| `truncated_by_holdout` | bool |
| `dropped` | list[{date, reason}] |
| `corrected` | list[{date, original_close, new_close, rule}] |
| `jumps` | list[{date, log_return, threshold}] |
| `filled` | dict[factor_key → list[date]] |
| `unavailable` | dict[feature → list[{date, reason}] or "all"]. `download` → list[{start, end, reason}] for failed fetches |

SC-006 requires that every entry carries both the date and the rule that triggered it.

## Holdout Policy

| Field | Type | Rules |
|---|---|---|
| `cutoff` | date | Fixed in `data.yaml`. Rows with `date ≥ cutoff` are holdout rows. |
| `mode` | enum `dev \| final_eval` | Read **only** from `data.yaml → holdout.mode`. The default is `dev`. Callers, including the UI, cannot override it (FR-019a). |
| `access_log` | path | JSON-lines file. Each `final_eval` access appends `{ts, ticker, start, end}`. |

In `dev` mode, downloads are also clamped: `fetch_end(end) = min(end, cutoff − 1 day)`, and the
cache's `covered_end` stores the clamped date. Holdout bars are therefore never fetched.

In `dev` mode, a request that falls entirely within the holdout raises `HoldoutViolationError`.
A request that partially overlaps it is truncated, and the report shows
`truncated_by_holdout=True`, so the UI can explain the truncation.

## Forecaster Contract & Forecast Table

The forecaster is described by `BaseForecaster(target, horizon)`. Its state goes from
`unfitted` to `fitted` through `fit()`. Calling `predict()` while unfitted raises
`NotFittedError`.

| Forecast table element | Rules |
|---|---|
| index | Equals `test_df.index`. Each row is the forecast for that date. |
| `y_pred` | Required, float. Same units as the target column. |
| `sigma`, `lower`, `upper` | Optional, float. These are the only other columns allowed. |
| `attrs` | `{"model": str, "target": "price" or "log_return", "horizon": int}` |

Information-set rule: `y_pred[t]` may depend only on `train_df` plus the rows of `test_df`
dated at or before `t − horizon`, counted in rows on the target calendar.
