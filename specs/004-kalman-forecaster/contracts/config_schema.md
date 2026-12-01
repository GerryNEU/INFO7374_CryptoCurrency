# Contract: `configs/models/kalman.yaml`

This is a new, committed file, owned by this feature. It is read by `src/models/kalman.py`
(`load_kalman_config(config_dir=None)`), not by `src/config.py: load_config()`, so no shared file
changes. The directory is resolved with `src.config.resolve_config_dir()`, which means the
`config_dir` argument, then `INFO7374_CONFIG_DIR`, then `<root>/configs`.

```yaml
# Kalman filter forecaster (spec 004). The horizon comes from experiment.yaml.
state_model: local_level   # local_level | local_linear_trend
price_space: log           # log | level  (target "price" only; ignored for "log_return")
interval_level: 0.95       # prediction-interval coverage, 0 < x < 1
min_train_size: 30         # minimum non-missing training observations
maxiter: 200               # maximum optimiser iterations for maximum likelihood
```

## Validation rules

A missing file, a missing key or a bad value raises
`ConfigError("models/kalman.yaml: <key>: <reason>")`. The message lists the allowed values for
choice keys.

| Key | Rule |
|-----|------|
| `state_model` | one of `local_level`, `local_linear_trend` |
| `price_space` | one of `log`, `level` |
| `interval_level` | number with 0 < x < 1 |
| `min_train_size` | integer ≥ 1. At fit time it is also raised to at least `n_diffuse + 2`. |
| `maxiter` | integer ≥ 1 |

Unknown keys are rejected, so a typo cannot silently fall back to a default.

The same rules apply to keyword overrides passed to `KalmanForecaster(...)`, but those raise a
`ValueError` naming the keyword instead of a `ConfigError`.
