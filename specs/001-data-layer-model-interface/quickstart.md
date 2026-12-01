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

## Implementation notes (T045, 2026-12-01)

The validation run gave these results:
- **Offline suite:** `pytest` passed 174 tests.
- **Live smoke test:** `pytest -m network` passed 11 tests. All 10 assets downloaded for 2023, and
  the live BTC panel was built.
- **Manual check (§3):**
  - The BTC 2023 load took about 0.5 s on first download and about 0.05 s once cached.
  - The Sat/Sun/Mon rows carry Friday's SPX and VIX values. The Sun and Mon rows are flagged
    `__filled`.
  - A dev-mode request up to 2026-11-30 stops at 2026-05-31 with `truncated_by_holdout=True`.

The implementation deviates from or refines the design documents in these ways:
- **`log_volume`.** The panel adds `log_volume = log1p(volume)` and keeps the raw `volume`
  column. data-model.md has been updated to match.
- **`QualityReport.unavailable` entries.** List entries are `{date, reason}` dicts. Column-wide
  gaps are recorded as `"all"`. Failed downloads are recorded under the `download` key as
  `{start, end, reason}`. If a fetch fails while cached data exists, the loader serves the cached
  data with a `UserWarning`. If no data exists at all, it raises `DataUnavailableError`.
  - **Factor reasons:** `factor_not_started`, `gap_exceeds_ffill_limit`, or
    `factor_download_failed`.
  - **Series reasons:** `missing_close`, which goes to `dropped`, and `log_return_undefined`.
- **Today's bar.** Downloads also stop at yesterday (UTC), so a repeat request that ends today
  makes no fetch at all.
- **Factor calendar.** `attach_factor(..., calendar=)` and `reference_dates()` step back on the
  target's own calendar (7-day or weekday) for the first `lag` rows.
- **`check_conformance` arguments.** It takes an optional `seed=`, which defaults to
  `ExperimentCfg.seed`. It also asserts that the model passed in is unfitted and that `train_df`
  ends before `test_df` starts.
- **Spike-reversal flags.** On a corrected spike, neither the spike bar nor the reversal bar is
  flagged `flag_jump`. Only kept jumps appear in `QualityReport.jumps`.
- **Jump frequency on real data.** With real 2023 BTC data, `jump_k = 8` × scaled MAD flags about
  3 genuine moves of 6–10% per year. These are flags only; no price is changed. Tune
  `cleaning.jump_k` if fewer flags are wanted.
