# Contract: Validation API (`src/validation/`)

This is the public surface the notebooks, the future backtester and the Streamlit UI depend on.
Everything is re-exported from `src/validation/__init__.py`. Entities are defined in
[data-model.md](../data-model.md).

```python
from src.validation import (
    FoldSpec, Fold, FoldPlan, make_fold_spec, make_folds,
    walk_forward, compare_models, final_evaluation, check_walk_forward_leakage,
    WalkForwardResult, ComparisonResult, RunDescription,
    rmse, mae, mape, directional_accuracy, compute_metrics,
    FoldConfigError, WalkForwardError, HoldoutModeError, HoldoutReuseWarning,
)
```

## Fold settings and generation (`folds.py`)

```python
FoldOverrides = TypedDict(..., total=False)  # scheme, train_size, test_size, step, purge_gap,
                                             # min_last_test_fraction, max_folds

def make_fold_spec(horizon: int, *, cfg: ValidationCfg | None = None, **overrides) -> FoldSpec:
    """Merge validation.yaml (loaded via load_config() when cfg is None) with overrides.
    train_size maps to min_train_size (expanding) or train_window (rolling).
    Raises FoldConfigError if purge_gap < horizon ("purge_gap=0 is smaller than horizon=1"),
    if a size is < 1, or if the fraction is outside (0, 1]. Unknown override keys raise TypeError."""

def make_folds(index: pd.DatetimeIndex, spec: FoldSpec) -> FoldPlan:
    """Pure position arithmetic (research R1). Raises FoldConfigError if the index is not strictly
    increasing, if it is too short for one fold ("needs 501 rows, got 400"), or if the plan
    would exceed spec.max_folds."""
```

## Walk-forward run (`runner.py`)

> **Amended by spec 006:** `walk_forward` and `compare_models` also accept a keyword-only
> `on_fold: OnFold | None = None` progress callback (`FoldProgress(label, fold, done, total)`), with
> identical results when it is `None`. See `specs/006-streamlit-forecast-ui/contracts/validation_progress.md`.

```python
def walk_forward(
    template: BaseForecaster,       # unfitted; deep-copied per fold (R3)
    df: pd.DataFrame,               # load_series()/build_panel() output; must hold template.target_column
    *,
    asset: str,                     # ticker, recorded in RunDescription
    label: str | None = None,       # defaults to template.name
    plan: FoldPlan | None = None,   # reuse a shared plan (compare_models); otherwise built from config
    **overrides,                    # FoldOverrides
) -> WalkForwardResult:
    """For each fold: set_seed(experiment.seed); m = deepcopy(template); m.fit(train rows);
    out = m.predict(purge rows + test rows); keep the test rows of out (FR-004, FR-007, FR-010).
    Raises ValueError if the template is fitted or the target column is missing.
    Raises WalkForwardError(model, fold, test dates, cause) if fit/predict fails or y_pred has NaN."""
```

Guarantees:
- The frame passed to `fit` contains only `df.iloc[fold.train]`.
- The frame passed to `predict` contains only `df.iloc[fold.purge.start:fold.test.stop]`.
- Both frames are copies.
- Rows after `fold.test.stop` are never passed to the model.

## Metrics (`metrics.py`)

```python
def rmse(y_true, y_pred) -> float
def mae(y_true, y_pred) -> float
def mape(y_true, y_pred) -> tuple[float, int]                      # (percent, n_excluded: y_true <= 0)
def directional_accuracy(y_true, y_pred, ref=None) -> tuple[float, int]
    # ref=None → log-return rule (sign of the values); ref given → price rule (changes vs ref).
    # Rows with a NaN value or a zero change on either side are excluded; NaN when none remain.
def compute_metrics(y_true, y_pred, *, target, ref=None) -> dict[str, float | int]
    # keys: n_scored, rmse, mae, [mape, n_mape_excluded], dir_acc, n_dir_excluded
```

All functions accept aligned 1-D array-likes and only score rows where `y_true` is not NaN.
They have no side effects. Hand-checked fixtures match to within 1e-9 (SC-005).

## Comparison (`compare.py`)

```python
def compare_models(
    models: Sequence[BaseForecaster] | Mapping[str, BaseForecaster],
    df: pd.DataFrame,
    *,
    asset: str,
    **overrides,
) -> ComparisonResult:
    """All templates must share one target and one horizon. Otherwise ValueError lists
    'label: target/horizon' for each model. Always adds NaiveForecaster(target, horizon) as
    'naive (baseline)'. One FoldPlan is shared by all models. rmse_ratio = rmse / rmse_baseline,
    and mae_ratio likewise."""
```

## Final holdout evaluation (`final_eval.py`)

```python
def final_evaluation(
    template: BaseForecaster,
    ticker: str,
    start: date | str,
    end: date | str,                 # must be on/after holdout.cutoff
    *,
    factors: list[str] | None = None,   # given → build_panel(...); otherwise load_series(...)
    price_source: PriceSource = "corrected",
    fetcher: Fetcher | None = None,
    purge_gap: int | None = None,       # the only fold setting that applies (FR-020)
) -> WalkForwardResult:               # description.evaluation == "final_holdout"
    """Raises HoldoutModeError before any load/fit unless holdout.mode == 'final_eval'.
    Raises WalkForwardError before any fit if no rows fall in [cutoff, end] (e.g. end < cutoff).
    Warns HoldoutReuseWarning if (asset, model, target, horizon) already appears in the run log.
    Always appends one FinalEvaluationRecord to validation.final_eval_log when it succeeds."""
```

## Leakage check (`leakage.py`)

```python
def check_walk_forward_leakage(
    template: BaseForecaster,
    df: pd.DataFrame,
    *,
    fold: int | None = None,                                  # default: middle fold that has later rows
    prepare: Callable[[pd.DataFrame], pd.DataFrame] | None = None,  # whole-series feature step; identity by default
    seed: int | None = None,                                  # default: experiment.seed
    **overrides,
) -> int:
    """Raise AssertionError naming the fold, the date and the old and new values if any forecast
    in folds 0..fold changes after every row after that fold's test window is perturbed
    (research R5, FR-018). Returns the fold number that was checked. A fold with no later rows
    raises ValueError."""
```

## Stability

- These names and signatures are the contract for features 007 (backtest engine) and 006
  (Streamlit UI), and for the model features 003–005, which run through `walk_forward`.
- Adding optional keyword arguments is non-breaking.
- Renaming a result column or field is breaking and requires updating this file.
