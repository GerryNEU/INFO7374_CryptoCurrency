# Quickstart: Validate the Data Layer & Model Interface

## Prerequisites

```bash
source .venv/bin/activate
pip install -r requirements.txt   # pandas, numpy, yfinance, pyarrow, pyyaml, pytest
```

## 1. Offline test suite (no network)

```bash
pytest                    # pyproject sets -m "not network" by default
pytest tests/data         # loader, cache, cleaning, panel, holdout, transforms
pytest tests/models       # forecaster contract + NaiveForecaster conformance
```

All tests must pass. These are the scenarios with dedicated tests:

| Scenario | Spec ref |
|---|---|
| Spike that reverses the next day is corrected; a large move that doesn't reverse is only flagged | FR-008/009, US1 #4 |
| No forward-fill of the target close; `close ≤ 0` gives NaN log returns | FR-007, Edge Cases |
| `close_raw` is always present; `price_source="raw"` gives uncorrected `close`/`log_return` | FR-009a |
| Second call is served from the cache with zero fetches; a wider range fetches only the missing tail | US2, SC-002 |
| BTC Sat/Sun/Mon rows carry Friday's lagged factors. Sun and Mon have `__filled`; Sat does not. A gap longer than 4 days is `__unavailable` | US3, FR-013–015 |
| In dev mode, no row is dated on or after the cutoff and `truncated_by_holdout` is set; a range entirely inside the holdout raises; `final_eval` (set only in config) writes to the access log | US5, FR-018/019/019a |
| Scaler parameters don't change when test data is perturbed | FR-020 |
| `check_conformance(NaiveForecaster(...))` passes, including the perturbation leakage test | US4, SC-005 |

## 2. Live smoke test (network)

```bash
pytest -m network tests/data/test_live_download.py
```

Expected result: each of the 10 assets loads for `2023-01-01..2023-12-31` with a non-empty frame,
and the files `data/raw/*.parquet` and `*.meta.json` exist afterwards.

## 3. Manual check

```python
from src.data.loader import load_series, build_panel
df, rep = load_series("BTC-USD", "2023-01-01", "2023-12-31")
print(rep.n_rows, rep.jumps[:3], rep.corrected)
panel, rep = build_panel("BTC-USD", "2023-01-01", "2023-12-31")
print(panel.loc["2023-03-04":"2023-03-06", ["spx", "spx__filled", "vix"]])  # Sat/Sun/Mon → Fri values
```

When you run the same commands a second time, they should return in under 1 second with no
download.
