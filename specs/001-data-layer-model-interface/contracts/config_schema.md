# Contract: Configuration Files (`configs/`)

These files are loaded and validated by `src/config.py`. An invalid value raises `ConfigError`,
and the message names the file and the key.

```yaml
# configs/assets.yaml
assets:
  - {ticker: BTC-USD,  name: Bitcoin,      asset_class: crypto,    calendar: 7d,      has_volume: true,  aliases: []}
  - {ticker: GC=F,     name: Gold futures, asset_class: commodity, calendar: weekday, has_volume: true,  aliases: []}
  - {ticker: CL=F,     name: Crude oil futures, asset_class: commodity, calendar: weekday, has_volume: true, aliases: []}
  - {ticker: EURUSD=X, name: EUR/USD, asset_class: fx, calendar: weekday, has_volume: false, aliases: []}
  - {ticker: GBPUSD=X, name: GBP/USD, asset_class: fx, calendar: weekday, has_volume: false, aliases: []}
  - {ticker: USDJPY=X, name: USD/JPY, asset_class: fx, calendar: weekday, has_volume: false, aliases: [JPY=X]}
  - {ticker: USDCHF=X, name: USD/CHF, asset_class: fx, calendar: weekday, has_volume: false, aliases: [CHF=X]}
  - {ticker: AUDUSD=X, name: AUD/USD, asset_class: fx, calendar: weekday, has_volume: false, aliases: []}
  - {ticker: USDCAD=X, name: USD/CAD, asset_class: fx, calendar: weekday, has_volume: false, aliases: [CAD=X]}
  - {ticker: NZDUSD=X, name: NZD/USD, asset_class: fx, calendar: weekday, has_volume: false, aliases: []}
factors:
  - {key: dxy, ticker: DX-Y.NYB, transform: log_return, lag: 1}
  - {key: vix, ticker: ^VIX,     transform: level,      lag: 1}
  - {key: spx, ticker: ^GSPC,    transform: log_return, lag: 1}
  - {key: eth, ticker: ETH-USD,  transform: log_return, lag: 1}

# configs/data.yaml
cache_dir: data/raw
cleaning:
  jump_mad_window: 60
  jump_min_periods: 20
  jump_k: 8.0
  reversal_tol: 1.0
panel:
  ffill_max_days: 4
  rolling_windows: [20, 60]
holdout:
  cutoff: 2026-06-01      # fixed; change only via a recorded amendment (FR-018)
  mode: dev               # dev | final_eval; the only way to unlock the holdout (FR-019a)
  access_log: data/holdout_access.log

# configs/experiment.yaml
seed: 42
horizon: 1
```

## Validation rules

- **Assets.** A non-empty list (10 at first; USD/CNY `CNY=X` added by spec 006; ETH, SOL, BNB, XRP added for the crypto-team scope). Optional `in_scope: true|false` (default true); at least one asset must be in scope, and `list_assets()` returns only in-scope assets. Tickers, aliases and factor keys are unique.
- **Value ranges.**
  - `lag ≥ 0`
  - `horizon ≥ 1`
  - `jump_k > 0`
  - `ffill_max_days ≥ 0`
  - `rolling_windows` contains positive integers
- **Holdout cutoff.** `cutoff` is an ISO date. It is never derived from "today".
- **Holdout mode.** `holdout.mode` is either `dev` or `final_eval`, and any other value raises
  `ConfigError`.
