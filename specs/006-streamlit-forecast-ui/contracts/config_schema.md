# Contract: Configuration changes

## New file `configs/app.yaml`

Read by `src/app/settings.py` only (no change to the loader in `src/config.py` beyond R13).

```yaml
# Streamlit forecast UI settings (spec 006). Model hyperparameters stay in configs/models/*.yaml.
default_asset: BTC-USD
default_years: 5              # default start = default end - N years
allowed_horizons: [1, 5, 10]  # must contain experiment.yaml horizon
default_scheme: walk_forward  # walk_forward | quick_split
quick_split:
  test_fraction: 0.2          # chronological tail used as the single test window
  min_test_rows: 30           # >= max(allowed_horizons)
  min_train_rows: 120
slow_models: [rnn, lstm]      # get the walk-forward duration warning
```

Validation: every key required; unknown keys rejected; types and ranges as in
[data-model.md](../data-model.md) AppSettings. Errors are `ConfigError("app.yaml: <key>: <reason>")`.

## `configs/assets.yaml` (R13)

Append:

```yaml
  - {ticker: CNY=X,    name: USD/CNY,           asset_class: fx,        calendar: weekday, has_volume: false, aliases: []}
```

and change the header comment to "Asset universe from the course guideline (exactly 11)".
`src/config.py`: `N_ASSETS = 11`. The 001 contract note "Exactly 10 assets" becomes 11.

## `requirements.txt`

Add `streamlit>=1.40` and `plotly>=5.20` (runtime dependencies of the UI).
