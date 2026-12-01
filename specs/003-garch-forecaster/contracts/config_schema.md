# Contract: `configs/models/garch.yaml`

This is a new file, owned by this feature. No shared config file is edited (CLAUDE.md "Parallel
work"). The file is read from `resolve_config_dir() / "models" / "garch.yaml"`, so tests pick up
the temporary copy made by `tests/conftest.py`.

```yaml
# GARCH(1,1) forecaster settings (spec 003).
init_variance: unconditional   # unconditional: σ_1² = ω/(1−α−β) (GARCH(1,1) long-run variance)
                               # guideline:     σ_1² = ω/(1−α)   (course guideline; ARCH(1) long-run variance)
dist: normal                   # normal | t   (t = standardized Student-t, ν > 2 estimated)
interval_level: 0.95           # central prediction-interval level, 0 < level < 1
min_train_obs: 250             # minimum non-missing training returns, else GarchFitError
scale: 100.0                   # returns are multiplied by this for estimation only; outputs stay raw
init_denominator_tol: 1.0e-6   # if (1−α−β) or (1−α) < tol, σ_1² falls back to the sample variance
min_return_std: 1.0e-10        # training returns with a std below this are rejected as constant
```

## Rules

- Every key is optional. A missing key takes the default shown above.
- A missing file raises `ConfigError("models/garch.yaml: file not found in <dir>")`. This matches
  how `src/config.py` treats its own files.
- An unknown key raises `ConfigError("models/garch.yaml: unknown key …")`.
- An invalid value raises `ConfigError`. The message names the file, the key and the allowed
  values or range.
- Constructor keyword arguments override the file, key by key, and are validated the same way.
