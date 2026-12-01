# Contract: `configs/validation.yaml`

This is a new, required file, loaded by `src/config.py: load_config()` into
`Config.validation` (a `ValidationCfg`). A missing file or key raises `ConfigError("validation.yaml:
<key>: <reason>")`, the same pattern as the feature-001 files.

```yaml
# Walk-forward validation settings (spec 002). Sizes are counted in rows of the asset's own calendar.
scheme: expanding            # expanding | rolling
min_train_size: 365          # expanding: rows in the first training window
train_window: 365            # rolling: fixed training-window length
test_size: 30                # rows per test window
step: null                   # rows between fold starts; null → test_size
purge_gap: null              # rows between train and test; null → model horizon. Must be >= horizon.
min_last_test_fraction: 0.5  # keep a short last test window if len >= ceil(fraction * test_size)
max_folds: 500               # reject plans with more folds (runaway refits)
final_eval_log: data/final_eval_runs.log   # JSON lines; gitignored via data/
```

## Validation rules

| Key | Rule |
|---|---|
| `scheme` | one of `expanding`, `rolling` |
| `min_train_size`, `train_window`, `test_size`, `max_folds` | integer ≥ 1 |
| `step`, `purge_gap` | `null` or integer ≥ 1 |
| `min_last_test_fraction` | number with 0 < x ≤ 1 |
| `final_eval_log` | non-empty path string; a relative path resolves against the project root |

The rule `purge_gap ≥ horizon` cannot be checked when the file is loaded, because the horizon
belongs to the model. `make_fold_spec` checks it instead and raises `FoldConfigError`.

## Test wiring

`tests/conftest.py: TmpConfig` already copies `configs/`. It must also point `final_eval_log`
at `tmp_path / "data" / "final_eval_runs.log"`, the same way it does for `holdout.access_log`,
and expose that path as a `final_eval_log` property.
