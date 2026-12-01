# Quickstart: validating feature 008

## Prerequisites

```bash
source .venv/bin/activate
uv pip install -r requirements.txt     # no new dependency
```

`configs/data.yaml` must have `holdout.mode: dev`.

## Automated checks (offline)

```bash
pytest tests/app/test_backtesting.py      # knobs, backtest_run, comparison, reuse, failure, leaderboard, exports, leakage
pytest tests/app/test_streamlit_app.py    # AppTest: tabs, settings panel, compare + stop
pytest tests/validation/test_compare.py   # comparison_table refactor keeps compare_models output
pytest                                    # full fast suite stays green
```

These scenarios must be covered (spec reference in brackets):

| Scenario | Expected |
|----------|----------|
| `backtest_run` on a finished Kalman run | Equals `run_backtest` on the same `y_pred`/prices. No `fit` is called. [FR-002, SC-003] |
| Net vs gross equity | `equity_net ≤ equity_gross` on every row, and the cost identity holds. [SC-002] |
| Quick split that is too short | `UserFacingError("backtest")` names min_days and the fix. [FR-008] |
| Cost 0 or below / above max | `validate_knobs` gives an issue on `cost_per_side`. [FR-007, FR-020] |
| Cost 0.1% → 0.5% | Gross is unchanged and net is lower. [US3-4] |
| Long only | `position ≥ 0` everywhere. [US3-1] |
| Comparison of GARCH + Kalman | Rows garch, kalman, naive, buy_and_hold. One period for all rows. [FR-011, FR-012, SC-005] |
| One model raises in `fit` | The others are present, and `failed` names it. [FR-018] |
| Naive raises / every model raises | `UserFacingError("fit")`, nothing returned. [FR-017] |
| `on_fold` raises `KeyboardInterrupt` | Propagates, and `comparisons` stays unchanged. [FR-017] |
| Matching stored run | That model isn't refit (fit counter), and its leaderboard row equals `backtest_run`. [FR-010a, FR-021] |
| Naive notes | The price target gives "never trades", and log return gives "momentum". [FR-012a] |
| Leakage | Perturbing prices after date D leaves ledger rows before D unchanged through `backtest_run`. [constitution II] |
| Holdout | With `final_eval`, `run_comparison` raises. Data never reach `holdout.cutoff`. [FR-023, SC-007] |

## Manual run

```bash
streamlit run src/app/streamlit_app.py
```

1. Choose BTC-USD, the last 5 years, Kalman Filter, Log return, h = 1, Walk-forward. Press **Run**.
2. Open **Backtest**. You should see three equity lines starting at 1, the net line on or below the
   gross line, a drawdown chart, an exposure chart, the gross/net table, and the settings line
   showing `annualization=365 (7d)`. Download the CSV and JSON.
3. In the sidebar, set the cost to 0.5%. Net figures fall and gross figures stay the same, with no
   progress bar (no refit). Set the cost to 0, which is rejected. Press Reset.
4. Switch the asset to EURUSD=X and run again. The settings line should show `252 (weekday)`.
5. Go back to BTC-USD. Open **Compare models**, keep all four models, and press **Compare models**.
   The fit estimate says Kalman is reused, and the RNN/LSTM warning appears. Press **Stop**
   mid-run: "Comparison stopped", with no leaderboard. Run it again until it finishes.
6. Check that the leaderboard has 6 rows (4 models, naive, buy-and-hold). The naive note says
   "momentum". Net is shown first. Switch to gross. Sort by max drawdown. Check the overlay chart,
   then download the CSV and JSON.
7. With the Price target, compare GARCH and Kalman. The naive row says "never trades" and its
   Sharpe is n/a.
