# Data Model: Walk-Forward Validation with Purge Gap

Every entity is a frozen dataclass in `src/validation/`, unless it is described as a
`pandas.DataFrame`. Row ranges are half-open position ranges `[start, stop)` into the input
frame, stored as Python `range` objects. Dates are `pandas.Timestamp` values taken from the
frame's index.

## ValidationCfg (`src/config.py`, from `configs/validation.yaml`)

| Field | Type | Rule |
|---|---|---|
| `scheme` | `"expanding" \| "rolling"` | required |
| `min_train_size` | int ≥ 1 | used by `expanding` |
| `train_window` | int ≥ 1 | used by `rolling` |
| `test_size` | int ≥ 1 | |
| `step` | int ≥ 1 or `None` | `None` → `test_size` |
| `purge_gap` | int ≥ 1 or `None` | `None` → the model's horizon (normally `experiment.horizon`) |
| `min_last_test_fraction` | float in (0, 1] | the last fold is kept if its test length ≥ `ceil(fraction · test_size)` |
| `max_folds` | int ≥ 1 | |
| `final_eval_log` | `Path` | relative to the project root, like `holdout.access_log` |

`Config` gains a `validation: ValidationCfg` field. A missing or invalid key raises
`ConfigError` naming `validation.yaml` and the key.

## FoldSpec

These are the resolved settings for one run: the config values merged with any per-call
overrides, with every `None` resolved.

| Field | Type | Rule |
|---|---|---|
| `scheme` | str | `expanding` or `rolling` |
| `train_size` | int ≥ 1 | the minimum training size (expanding) or the window (rolling) |
| `test_size` | int ≥ 1 | |
| `step` | int ≥ 1 | |
| `purge_gap` | int ≥ `horizon` | if smaller → `FoldConfigError` stating both values (FR-003) |
| `horizon` | int ≥ 1 | taken from the model template (`template.horizon`) |
| `min_last_test` | int ≥ 1 | `ceil(min_last_test_fraction · test_size)` |
| `max_folds` | int ≥ 1 | |

`FoldSpec.to_dict()` is used in the run description and in the final-evaluation log.

## Fold

| Field | Type | Notes |
|---|---|---|
| `number` | int | 0-based and in chronological order |
| `train` | `range` | `train.stop == purge.start` |
| `purge` | `range` | `len(purge) == purge_gap`; `purge.stop == test.start` |
| `test` | `range` | `len(test) ≤ test_size`; only the last fold may be shorter |
| `train_dates`, `purge_dates`, `test_dates` | `(Timestamp, Timestamp)` | first and last date of each part |

**Invariants** (FR-002, FR-005, SC-001): `train.stop − 1 < purge.start ≤ purge.stop − 1 <
test.start`. The three parts never overlap. `folds[k].test.start < folds[k+1].test.start`.
When `step == test_size`, test ranges are pairwise disjoint.

## FoldPlan

| Field | Type | Notes |
|---|---|---|
| `spec` | FoldSpec | |
| `folds` | `tuple[Fold, ...]` | at least 1 and at most `max_folds` |
| `n_rows` | int | length of the input frame |
| `dropped_last` | `range \| None` | the test range of a last fold dropped for being too short |

**Errors** (`FoldConfigError`, a subclass of `ValueError`):
- **Too short.** The frame cannot hold one complete fold. The message gives the rows needed
  (`train_size + purge_gap + min_last_test`) and the rows available.
- **Too many folds.** The plan would exceed `max_folds`. The message gives both numbers.
- **Unordered index.** The frame's index is not strictly increasing.

## OutOfSampleRecords (`WalkForwardResult.records`, a DataFrame)

The index is the test-row dates (`DatetimeIndex` named `date`). Each test date appears exactly
once in a walk-forward run when `step == test_size`.

| Column | Type | Notes |
|---|---|---|
| `fold` | int | |
| `y_true` | float | the actual target value: `close` or `log_return` |
| `y_pred` | float | never NaN (a NaN raises `WalkForwardError`) |
| `sigma`, `lower`, `upper` | float | present only when the model returned them |
| `scored` | bool | `False` when `y_true` is NaN; such rows are left out of every metric |

This is a superset of FR-009, which asks for one record per *scored* row:
`records[records.scored]` gives exactly the scored rows.

## FoldMetrics (`WalkForwardResult.fold_metrics`, a DataFrame indexed by `fold`)

| Column | Notes |
|---|---|
| `test_start`, `test_end` | dates |
| `n_test`, `n_scored`, `n_unscored` | counts |
| `rmse`, `mae` | |
| `mape` | in percent; price targets only, otherwise the column is absent |
| `dir_acc` | a fraction in [0, 1]; NaN (N/A) when no rows are usable |
| `n_dir_excluded` | rows with a missing value or a zero forecast or actual change |
| `n_mape_excluded` | price only: rows with `y_true ≤ 0` |

## RunDescription

These are the fields FR-016 requires.

| Field | Type |
|---|---|
| `asset` | str (the ticker) |
| `model` | str (the label) |
| `start`, `end` | dates: the first training date to the last scored date |
| `target` | `"price" \| "log_return"` |
| `horizon` | int |
| `fold_spec` | `dict` (`FoldSpec.to_dict()`) |
| `n_folds` | int |
| `seed` | int |
| `evaluation` | `"walk_forward" \| "final_holdout"` |
| `dropped_last` | `str \| None`: the date range of a short last test window that was dropped (spec Edge Cases); `None` when nothing was dropped |

`RunDescription.to_dict()` and `__str__` give a one-line summary for notebooks and the UI.

## WalkForwardResult

| Field | Type |
|---|---|
| `description` | RunDescription |
| `plan` | FoldPlan |
| `records` | DataFrame (see above) |
| `fold_metrics` | DataFrame (see above) |
| `aggregate` | `pd.Series`: pooled metrics over all scored rows plus the summed counts |
| `mean_of_folds` | `pd.Series`: the unweighted mean of the per-fold metrics (labelled `mean_of_folds`) |

A final evaluation returns the same type. Its `plan` holds one synthetic fold: train = the
development rows before the purge gap, purge = the last `g` development rows, and test = the
holdout rows. `description.evaluation` is `"final_holdout"`.

## ComparisonResult

| Field | Type | Notes |
|---|---|---|
| `table` | DataFrame indexed by `label` | pooled `rmse`, `mae`, (`mape`), `dir_acc`, counts, `rmse_ratio`, `mae_ratio`, plus `evaluation` |
| `results` | `dict[str, WalkForwardResult]` | one result per label, including `naive (baseline)` |
| `plan` | FoldPlan | shared by every run |
| `baseline_label` | str | `"naive (baseline)"` |

**Invariants** (SC-006):
- `len(table) == N + 1`.
- `table.loc[baseline_label, ["rmse_ratio", "mae_ratio"]] == 1.0`.
- Every result has identical `records[records.scored].index`.

## FinalEvaluationRecord (one JSON line in `validation.final_eval_log`)

| Field | Type | Rule |
|---|---|---|
| `ts` | str | UTC ISO-8601 timestamp of the run |
| `asset` | str | ticker; part of the duplicate key |
| `model` | str | model label; part of the duplicate key |
| `target` | `"price" \| "log_return"` | part of the duplicate key |
| `horizon` | int ≥ 1 | part of the duplicate key |
| `settings` | object | `start`, `end`, `cutoff`, `purge_gap`, `seed`, `hyperparams` |
| `metrics` | object | the aggregate metrics, including `n_scored` |

```json
{"ts": "2026-12-01T12:00:00+00:00", "asset": "BTC-USD", "model": "lstm", "target": "log_return",
 "horizon": 1, "settings": {"start": "2016-01-01", "end": "2026-11-30", "cutoff": "2026-06-01",
 "purge_gap": 1, "seed": 42, "hyperparams": {...}},
 "metrics": {"rmse": 0.031, "mae": 0.022, "dir_acc": 0.51, "n_scored": 183}}
```

The duplicate key is `(asset, model, target, horizon)`. A match issues `HoldoutReuseWarning`,
and the run still proceeds and is appended (FR-021).

## Errors and warnings (`src/validation/errors.py`)

| Name | Base | Raised when |
|---|---|---|
| `FoldConfigError` | `ValueError` | the purge gap is smaller than the horizon, the series is too short, there are too many folds, a setting is invalid, or the index is unordered |
| `WalkForwardError` | `RuntimeError` | `fit` or `predict` fails in a fold, there is a NaN forecast, or the holdout is empty (including `end < holdout.cutoff`) |
| `HoldoutModeError` | `HoldoutViolationError` (feature 001) | a final evaluation is requested in `dev` mode |
| `HoldoutReuseWarning` | `UserWarning` | a final-evaluation log entry already exists for the same key |

Mixed targets or horizons in `compare_models`, and passing a fitted template, raise a plain
`ValueError`.

## Lifecycle

```text
config + overrides ──► FoldSpec ──► FoldPlan(df) ──► per fold: deepcopy(template) → seed → fit(train)
                                                    → predict(purge+test) → drop purge rows → score
                                       └──────────► WalkForwardResult ──► (compare) ComparisonResult
final_eval mode ──► load data ──► one dev/holdout fold ──► WalkForwardResult(final_holdout) + log entry
```
