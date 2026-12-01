# Data Model: Streamlit Forecast UI

**Feature**: `006-streamlit-forecast-ui` | **Date**: 2026-12-01 | **Spec**: [spec.md](./spec.md)

All entities are in-memory Python objects (frozen dataclasses unless noted). Nothing in this
feature is persisted except the data layer's existing download cache in `data/raw/`.

## ModelSpec (`src/models/registry.py`)

One registry entry.

| Field | Type | Rule |
|-------|------|------|
| `key` | `str` | Unique; one of `garch`, `kalman`, `rnn`, `lstm`, `naive`. Equals the forecaster's `name`. |
| `label` | `str` | Display name: "GARCH(1,1)", "Kalman Filter", "RNN", "LSTM", "Naive (last value)". |
| `cls` | `type[BaseForecaster]` | Must subclass `BaseForecaster`. |
| `targets` | `tuple[str, ...]` | Subset of `("price", "log_return")`; all five support both. |
| `user_selectable` | `bool` | `False` only for `naive` (always added as the baseline, FR-011). |

`REGISTRY: dict[str, ModelSpec]` keeps insertion order (selector order). `build(key, target,
horizon, **overrides)` raises `KeyError` for an unknown key and `ValueError` for an unsupported
target.

## AppSettings (`src/app/settings.py`, from `configs/app.yaml`)

| Field | Type | Default | Rule |
|-------|------|---------|------|
| `default_asset` | `str` | `BTC-USD` | Must resolve in the asset universe. |
| `default_years` | `int` | `5` | ≥ 1; default start = default end − N years. |
| `allowed_horizons` | `tuple[int, ...]` | `(1, 5, 10)` | Non-empty, each ≥ 1; must contain `experiment.horizon`. |
| `default_scheme` | `str` | `walk_forward` | `walk_forward` or `quick_split`. |
| `quick_split.test_fraction` | `float` | `0.2` | `0 < x < 1`. |
| `quick_split.min_test_rows` | `int` | `30` | ≥ max(`allowed_horizons`). |
| `quick_split.min_train_rows` | `int` | `120` | ≥ 1; quick minimum = `min_train_rows + max purge + min_test_rows`. |
| `slow_models` | `tuple[str, ...]` | `(rnn, lstm)` | Registry keys that get the walk-forward duration warning (FR-015a). |

Default end date = holdout cutoff − 1 day in dev mode (else today). Unknown or missing keys raise
`ConfigError` naming `app.yaml` and the key.

## RunRequest (`src/app/service.py`)

The user's selections; hashable, used as the session result key (FR-014a).

| Field | Type | Rule |
|-------|------|------|
| `ticker` | `str` | Canonical ticker from `configs/assets.yaml` (aliases resolved). |
| `start` | `date` | `< end`; `< holdout.cutoff` in dev mode. |
| `end` | `date` | Inclusive. May be on/after the cutoff; the data layer clamps it. |
| `model` | `str` | Registry key with `user_selectable=True`. |
| `target` | `str` | `price` or `log_return`. |
| `horizon` | `int` | In `allowed_horizons`. |
| `scheme` | `str` | `walk_forward` or `quick_split`. |

## ValidationIssue

| Field | Type | Meaning |
|-------|------|---------|
| `field` | `str` | Input it belongs to: `dates`, `start`, `end`, `asset`, `model`, `target`, `horizon`, `scheme`. |
| `message` | `str` | Plain-language problem and fix, e.g. "Needs at least 425 trading days for walk-forward; this range has about 300." |

`validate_request(req) -> list[ValidationIssue]`; empty list = Run enabled (FR-008).

## UserFacingError (`src/app/errors.py`)

Exception raised by the service for any failure after validation (FR-023).

| Field | Type | Meaning |
|-------|------|---------|
| `step` | `str` | `input`, `data`, `fit`, `forecast` or `config`. |
| `message` | `str` | Plain-language summary naming the step (and model / fold where known). |
| `hint` | `str \| None` | Suggested fix, e.g. "choose a longer date range". |

## ScoredForecast

The out-of-sample part of a run.

| Field | Type | Meaning |
|-------|------|---------|
| `records` | `DataFrame` | Index `date`; columns `fold, y_true, y_pred, [sigma, lower, upper], baseline_pred, scored`. Rows are the selected model's test rows; `baseline_pred` is the naive forecast for the same date (FR-012a). |
| `metrics` | `DataFrame` | Rows `model`, `naive`; columns `rmse, mae, mape (price only), dir_acc, n_test, n_scored, rmse_ratio, mae_ratio`. |
| `plan` | `FoldPlan` | Shared fold plan (one fold for `quick_split`). |
| `description` | `RunDescription` | The selected model's run description from 002 (fold spec, seed, range) for the report. |

## ForwardForecast

The unscored forecast past the end (FR-013).

| Field | Type | Meaning |
|-------|------|---------|
| `origin_date` | `Timestamp` | Last date used (last loaded row). |
| `target_date` | `Timestamp` | `h` trading days after `origin_date` on the asset's calendar. |
| `y_pred` | `float` | Finite. |
| `sigma`, `lower`, `upper` | `float \| None` | Present when the model provides them. |
| `fit_start`, `fit_end` | `Timestamp` | Fit range (whole loaded range). |
| `calendar_note` | `str \| None` | Set for weekday calendars: "exchange holidays are not modelled". |

Invariant: `fit_end == origin_date < holdout.cutoff` in dev mode.

## RunReport

A plain dict built by `src/app/report.py` (FR-020, SC-005).

| Key | Source |
|-----|--------|
| `asset`, `asset_name`, `asset_class`, `calendar` | Request + asset config |
| `model`, `model_label`, `model_config` | Registry + `configs/models/<key>.yaml` resolved values |
| `target`, `horizon` | Request |
| `requested_start`, `requested_end` | Request |
| `actual_start`, `actual_end`, `n_rows`, `truncated_by_holdout` | `QualityReport` |
| `scheme` | `walk_forward` or `quick_split` |
| `fold_spec`, `n_folds`, `dropped_last` | `RunDescription` |
| `seed` | `experiment.yaml` |
| `evaluation_mode` | Always `development` |
| `price_source` | `corrected` |
| `forward` | `{fit_start, fit_end, origin_date, target_date, calendar_note}` |
| `code_version` | `git rev-parse --short HEAD`, or `"unknown"` |
| `generated_at` | ISO timestamp |

## RunResult

| Field | Type |
|-------|------|
| `request` | `RunRequest` |
| `scored` | `ScoredForecast` |
| `forward` | `ForwardForecast` |
| `report` | `RunReport` (dict) |
| `quality` | `QualityReport` (from the data layer) |
| `notes` | `tuple[str, ...]` — captured model warnings and calendar notes |

## FoldProgress (`src/validation/`)

Passed to the `on_fold` callback (research R5).

| Field | Type | Meaning |
|-------|------|---------|
| `label` | `str` | Model label being run (`garch`, …, `naive`). |
| `fold` | `int` | Fold number just finished. |
| `done` | `int` | Folds finished so far across the whole call. |
| `total` | `int` | Total folds across the whole call (`n_folds × n_models` in `compare_models`). |

## Page state (`st.session_state`, not a dataclass)

| Key | Meaning | Lifecycle |
|-----|---------|-----------|
| `results` | `dict[RunRequest, RunResult]` | Grows during the session; lost on restart. |
| `current` | `RunRequest \| None` | Request whose result is displayed. |
| `running` | `bool` | True between Run and completion; a Stop click during this time ends the run. |
| `last_error` | `UserFacingError \| None` | Shown above the last good result. |

State transitions: `idle → running` (Run, validation passed, request not cached) → `idle` with
new `current` (success) | `idle` with `last_error` (failure) | `idle` with "stopped" notice and the
old `current` (Stop). A cached request goes `idle → idle` with `current` updated and no refit.
