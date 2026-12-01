# Contract: Fold progress callback (change to `src/validation/`, feature 002 code)

Backwards-compatible addition. Every existing call and test keeps working unchanged.

```python
@dataclass(frozen=True)
class FoldProgress:
    label: str      # model label being run
    fold: int       # fold number just finished
    done: int       # folds finished so far in this call
    total: int      # total folds in this call

OnFold = Callable[[FoldProgress], None]

def walk_forward(template, df, *, asset, label=None, plan=None,
                 on_fold: OnFold | None = None, **overrides) -> WalkForwardResult: ...
    # total = len(plan.folds); called once after each fold's records are built

def compare_models(models, df, *, asset, on_fold: OnFold | None = None,
                   **overrides) -> ComparisonResult: ...
    # total = len(plan.folds) * (len(models) + 1)   (selected models + naive baseline)
    # done counts across models in run order; baseline runs last
```

Rules:

- `on_fold=None` → identical results and identical call sequence to today (tested).
- The callback receives no data, only counters, so it cannot leak or alter results.
- An exception raised inside the callback propagates unchanged (this is how a UI interrupt
  ends a run between folds); no partial `WalkForwardResult` is returned.
- `FoldProgress` and `OnFold` are exported from `src.validation`.
