# Contract: Classification validation (`src/validation/classification.py`, `classification_metrics.py`)

Requirements: FR-011 to FR-014 and FR-021a. Design: research R5–R7.

## Public API

```python
def walk_forward_classifier(template: DirectionClassifier, df: pd.DataFrame, *, asset: str,
                            label: str | None = None, plan: FoldPlan | None = None,
                            on_fold: OnFold | None = None, **fold_overrides) -> ClassificationResult: ...

def final_classification(template: DirectionClassifier, ticker: str, start, end, *,
                         factors=None, price_source="corrected", fetcher=None,
                         purge_gap=None) -> ClassificationResult: ...        # in final_eval.py

def check_classifier_walk_forward_leakage(template, df, *, fold=None, seed=None,
                                          **fold_overrides) -> int: ...       # in leakage.py

def classification_metrics(y_true, y_class, proba, *, move=None) -> dict: ...
def confusion_matrix(y_true, y_class) -> np.ndarray: ...                      # 3×3, order (−1, 0, +1)
```

All of these are exported from `src.validation`.

## Behaviour

| Function | Guarantees |
|----------|------------|
| `walk_forward_classifier` | The same plan rules as `walk_forward`: the default plan comes from `make_fold_spec(template.horizon)`; a given plan must match `len(df)` and have a purge gap ≥ h; plan and overrides cannot both be passed. Each fold is seeded from `experiment.yaml`, uses a fresh deep copy of the template and is fitted on train rows only. Predictions for purge rows are discarded. Errors are `WalkForwardError` naming the label, fold and test dates. `on_fold` gets a `FoldProgress` after each fold. Test labels use `move = log(C_d / C_{d−h})` from the full frame (rows before *d* only) and the fold's fitted `band_`. The baselines follow research R5. The training class counts of each fold come from the fitted copy's `summary.class_counts_fit`, collected before the copy is discarded; the test counts come from `y_true` on scored rows (FR-012). The result is described in [data-model.md](../data-model.md#classificationresult-srcvalidationclassificationpy). |
| `final_classification` | Same gating as `final_evaluation`: it raises `HoldoutModeError` unless `holdout.mode: final_eval`, and checks this before loading anything. It fits once on development rows up to `cutoff − gap` and scores every holdout row. It appends to `final_eval_log` with `target: "direction"` and the aggregate metrics, and warns `HoldoutReuseWarning` when the same key was already logged. `evaluation = "final_holdout"`. |
| `classification_metrics` | Scores only rows where `y_true` is finite. Returns `n_scored`, `accuracy`, `bal_acc`, `macro_f1`, `log_loss` (probabilities clipped at 1e-15), `confusion`, `class_counts_true`, `class_counts_pred`, `per_class_f1` (NaN if undefined), and, when `move` is given, `dir_acc`, `n_dir_excluded` and `flat_share` (FR-021a: non-flat calls only, using the 002 `directional_accuracy`). With no scored rows, every value is NaN. |
| `check_classifier_walk_forward_leakage` | Runs walk-forward twice: once on `df`, and once with every row after fold `fold`'s test window perturbed. It asserts that the probabilities, classes, bands and both baselines of folds ≤ `fold` are unchanged (to within 1e-12) and returns the number of rows compared. |

## Report labels (FR-014)

`str(result.description)` gives the asset, model, `direction h=…`, the dates, the scheme and its
fold settings, the seed and the evaluation. The band is reported separately through
`result.band_k` and `result.bands`, and every report and export built from the result includes
both.

## Tests (`tests/validation/test_classification.py`, `test_classification_metrics.py`)

- Metrics against hand-worked 3×3 examples: balanced accuracy, macro-F1 with a missing class,
  log loss, the confusion order, and `dir_acc`/`flat_share` with flat calls and zero moves.
- The runner uses the same fold dates as `walk_forward` on the same plan; records are indexed by
  the test dates; the purge rows never appear.
- Test labels use each fold's own band. A test with a deliberately different σ in later folds
  shows that the bands differ per fold.
- The majority baseline uses only training labels (a perturbation test), and the persistence
  baseline is checked against a hand calculation.
- Leakage: `check_classifier_walk_forward_leakage` passes for h ∈ {1, 5, 10}, and a deliberately
  leaky stub classifier that peeks at future rows is caught.
- `final_classification`: refused in dev mode before any fetch (`FakeFetcher` records no call);
  logs in final_eval mode (using the temp config).
