# Contract: `configs/backtest.yaml` (007)

```yaml
# Backtest settings (spec 007). Every number used by src/strategy comes from here.
cost_per_side: 0.001          # 0.1% of traded notional per side (constitution IV)
signal_mode: long_short       # long_short | long_only
dead_band: 0.0                # |implied log-return move| <= band -> flat
fill: close_next              # close_next | open_next  (open prices are not spike-corrected)
missing_forecast: flat        # flat | hold
risk_free_rate: 0.0           # annual; daily = rate / annualization factor
min_days: 60                  # fewer backtest days -> BacktestError
annualization:                # periods per year by assets.yaml calendar
  7d: 365
  weekday: 252
```

Validation (each failure is `ConfigError("backtest.yaml: <key>: <reason>")`):
- all keys required, unknown keys rejected;
- `cost_per_side`, `dead_band` floats `>= 0`; `risk_free_rate` float;
- `signal_mode`, `fill`, `missing_forecast` in their choice sets;
- `min_days` int `>= 2`;
- `annualization` mapping with int values `>= 1` and a key for every `calendar` present in
  `assets.yaml`.

`tests/conftest.py` already copies `configs/` to a temp dir, so the file is picked up by every test
automatically.
