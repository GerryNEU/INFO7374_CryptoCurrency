# Quickstart: Backtest Engine (007)

Validation guide. API details: [contracts/backtest_api.md](./contracts/backtest_api.md); formulas:
[research.md](./research.md).

## Prerequisites

```bash
source .venv/bin/activate
pytest                      # whole fast offline suite stays green
```

## 1. Offline tests (SC-001 … SC-005, SC-007)

```bash
pytest tests/strategy -q
pytest tests/data/test_loader_series.py -q     # open_raw pass-through
```

Expected: all pass. The suite includes
- the hand-worked ledger (≥ 20 days; entry, exit, flip, hold, gap) for h = 1 and h = 5 under both
  fills, matching to 1e-12 (SC-001);
- the leakage test over h ∈ {1, 5, 10} × both fills (SC-002);
- zero-cost ⇒ net == gross, and net vs gross gap == compounded costs (SC-003);
- BTC-USD vs EURUSD=X annualization ratio 365/252, and a config edit changing it (SC-004);
- report-field completeness (SC-005) and a run per guideline asset on fixture data (SC-007).

## 2. End to end on real data (network)

```python
from src.data.loader import load_series
from src.models.registry import build
from src.validation import compare_models
from src.strategy import backtest_comparison, summary_json

df, _ = load_series("BTC-USD", "2021-01-01", "2026-01-01")
cmp = compare_models({"garch": build("garch", "log_return", 1),
                      "kalman": build("kalman", "log_return", 1)}, df, asset="BTC-USD")
bt = backtest_comparison(cmp, df)
print(bt.table[["total_return_net", "total_return_gross", "sharpe_net", "max_drawdown_net"]])
print(bt.results["garch"].description)
```

Expected:
- rows `garch`, `kalman`, the naive baseline and `buy_and_hold`, all with the same `n_days`;
- every `*_net` total return ≤ its `*_gross`;
- the description names BTC-USD, the dates, `expanding`, `walk_forward`, `close_next`, cost 0.001
  and annualization factor 365.

## 3. Timing (SC-006)

Time `backtest()` on five years of BTC forecasts (< 1 s) and `backtest_comparison` with five models
(< 5 s), excluding model fitting.

Measured 2026-12-01 (Apple Silicon laptop, 1,826 daily forecasts, synthetic 7-day prices):
single backtest 0.010 s (h = 1 and h = 10); five-model comparison 0.049 s.

## 4. Open-fill variant

Set `fill: open_next` in a copy of `configs/backtest.yaml` (or `settings.with_overrides(fill="open_next")`)
and rerun step 2: the description gains the "open prices are not spike-corrected" note.
