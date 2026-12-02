# Contract: Class signals in the backtest engine (`src/strategy/`)

Requirements: FR-015 to FR-018 and SC-004. Design: research R8.

## Public API (additions)

```python
# signals.py
def class_directions(proba: pd.DataFrame, settings: BacktestSettings) -> pd.Series: ...
#   index = target dates; values in {−1, 0, +1}

# engine.py
def run_class_backtest(proba: pd.DataFrame, prices: pd.DataFrame, *, asset: str, horizon: int,
                       settings: BacktestSettings | None = None,
                       meta: Mapping[str, Any] | None = None) -> BacktestResult: ...
def backtest(result: WalkForwardResult | ClassificationResult, prices, *, settings=None) -> BacktestResult
#   dispatches on the result type

# settings.py
BacktestSettings.min_confidence: float          # backtest.yaml, [0, 1), default 0.0
```

`proba` holds the columns `p_down`, `p_flat` and `p_up` and is indexed by target date. This is
`ClassificationResult.records[CLASS_COLUMNS]`.

## Behaviour

| Item | Rule |
|------|------|
| Class → direction | argmax (up → +1, down → −1, flat → 0); 0 when the top two probabilities differ by < 1e-12; 0 when `max p < min_confidence`; −1 → 0 in `long_only` mode. |
| Dead band | **Not applied** to class signals. `description.dead_band_used = False`, and `str(description)` shows `band=not used (class signal)`. |
| Timing, sleeves, fills, costs, undefined returns, buy-and-hold, missing forecasts, min_days | Identical to `run_backtest`: both build the direction array `s` and call the same internal `_run_directions`. |
| Description | `signal_source="class"`, `target="direction"`, `min_confidence` as used, and `band_k` taken from `meta["band_k"]` (`backtest()` fills it from `ClassificationResult.band_k`); `str()` shows `flat band k=<k>`. A forecaster backtest has `signal_source="forecast"`, `dead_band_used=True` and `band_k=None`, and its other values are unchanged. |
| Ledger | The 007 columns, with `forecast` = the class code and `implied_move` = NaN, plus `p_down`, `p_flat` and `p_up`. `ledger_csv` and `summary_json` include the new description fields. |
| Errors | Missing probability columns, probabilities outside [0, 1], or rows not summing to 1 within 1e-6 → `BacktestError`. Every other error is the same as in `run_backtest`. |

## Invariants (tests: `tests/strategy/test_signals.py`, `test_engine.py`, `test_leakage.py`, `test_compare.py`)

- **SC-004 equivalence.** For random probability frames, h ∈ {1, 5, 10} and both fills:
  `run_class_backtest(P)` equals `run_backtest(class_directions(P), target="log_return",
  dead_band=0)` on every shared ledger column and on the summary.
- **Dead band ignored.** For a class run, `dead_band` = 0.0 and `dead_band` = 0.04 give
  identical ledgers (User Story 2, scenario 4).
- **Confidence.** A row whose maximum probability is below `min_confidence` is flat; raising
  `min_confidence` never increases the number of non-zero directions.
- **Leakage (FR-017).** Perturbing prices after day *t* leaves the directions decided at ≤ *t*
  and the ledger rows ≤ *t* unchanged.
- **Mixed comparison.** `backtest_comparison` over a `ComparisonResult` that holds forecasters
  and a classifier gives one row each on the same span and with the same cost.
- **No regression.** Every existing 007 test passes without edits, apart from additive asserts
  on the new description fields.
