# Contract: `configs/app.yaml → backtest_ui` (new section)

```yaml
backtest_ui:                  # UI bounds for the editable trading-rule settings (spec 008 FR-020)
  max_cost_per_side: 0.01     # 1% per side; the lower bound is "strictly above 0" (FR-007)
  cost_step: 0.0005           # 0.05% widget step
  max_dead_band: 0.05         # 5% implied move
  dead_band_step: 0.0005
```

Validation in `load_app_settings()` raises `ConfigError("app.yaml: backtest_ui.<key>: …")` when:

- a key is missing or unknown;
- a value is not a positive number;
- a step is larger than its maximum;
- `backtest.yaml cost_per_side > max_cost_per_side` or `backtest.yaml dead_band > max_dead_band`
  (the configured default must be editable).

Defaults for the four knobs come from `configs/backtest.yaml` (007, unchanged). No other config
file changes.
