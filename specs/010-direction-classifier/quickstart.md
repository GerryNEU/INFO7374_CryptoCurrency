# Quickstart: Direction Classifier (010)

These steps check that the feature works end to end. The APIs are described in
[contracts/](./contracts/) and the entities in [data-model.md](./data-model.md).

## Prerequisites

```bash
source .venv/bin/activate
uv pip install -r requirements.txt     # no new dependency in this feature
```

`configs/data.yaml` must have `holdout.mode: dev`.

## 1. Offline test suite (the gate)

```bash
pytest                                    # fast offline suite; must stay green (005–008 tests unchanged)
pytest tests/models -k direction          # config, labels, band, class weights, conformance, determinism
pytest tests/validation -k classif        # metrics, walk-forward runner, baselines, leakage, final eval gating
pytest tests/strategy                     # class signals, SC-004 equivalence, dead band ignored, leakage
pytest tests/app                          # registry, request normalisation, report, leaderboard, AppTest pages
pytest -m slow -k direction               # SC-001: regime series beats majority by >= 10 pp; random walk within 5 pp
```

Expected results:
- Everything passes.
- The direction tests add at most about 30 s to the fast suite (SC-006). Check with
  `pytest --durations=15`.

## 2. Library walk-through (Python REPL)

```python
from src.data.loader import load_series
from src.models.direction import LSTMDirectionClassifier, check_classifier_conformance
from src.validation import walk_forward_classifier
from src.strategy import backtest

df, _ = load_series("BTC-USD", "2020-01-01", "2025-12-31")
clf = LSTMDirectionClassifier(horizon=5)
res = walk_forward_classifier(clf, df, asset="BTC-USD")
print(res.description, res.band_k, res.bands.describe())
print(res.aggregate[["accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share"]])
print(res.baselines[["bal_acc", "log_loss"]])
print(res.confusion)
bt = backtest(res, df)                       # dispatches to run_class_backtest
print(bt.description)                        # ... band=not used (class signal) min_conf=0 ...
print(bt.summary[["strategy_net", "strategy_gross", "buy_hold_net"]])
```

Expected results:
- Each row's probabilities sum to 1.
- The bands differ from fold to fold.
- The description shows `direction h=5`.
- The net results are below the gross results by the charged costs.

## 3. App (User Story 4)

```bash
streamlit run src/app/streamlit_app.py
```

1. Choose BTC-USD, 5 years, **LSTM direction classifier**, h = 5 and the walk-forward scheme,
   then press **Run**. The Forecast tab should show the classification table (model, majority
   and persistence baselines), the confusion matrix and the band, plus a note pointing to the
   Backtest tab. There should be no forecast chart.
2. Switch Target from Log return to Price and press **Run**. The stored result should be reused
   at once, with no progress bar (FR-019b).
3. Open the **Backtest** tab. The equity, drawdown and exposure charts should appear, and the
   settings line should read `band=not used (class signal)`.
4. In Backtest settings, set **Minimum confidence** to 0.6. Only the backtest should be
   recomputed, quickly and without a progress bar, and time in market should drop or stay the
   same. Then change **Dead band**: the classifier backtest should not change.
5. In the **Compare models** tab, add both classifiers to GARCH and Kalman and press
   **Compare**:
   - the classifier rows show "n/a" for RMSE, MAE and MAPE;
   - their directional accuracy and the "Flat calls" share are filled in;
   - every row shares the same backtest period and cost;
   - the CSV and JSON downloads include `bal_acc`, `log_loss` and `flat_share`.
6. Pick a forecaster again. The Forecast tab should look exactly as it does in 006/008.

## 4. Holdout gate

The holdout gate needs no manual step: `tests/validation/test_final_eval.py` checks that
`final_classification` refuses dev mode before any fetch and logs its run in final_eval mode.
The app keeps refusing to run when `holdout.mode` is not `dev`.

## Validation record (2026-12-01)

- Full gate `pytest -m "not network"`: 1405 passed, 1 xfailed (6 min, including the slow tests). The fast
  suite gives 1310 passed in 72 s, against 1108 in 64 s before this feature, so the direction tests add
  about 8 s (SC-006).
- §2 on cached BTC-USD 2020–2025, `lstm_dir`, h = 5 (61 folds, 196 s): the walk-through ran as written.
  Balanced accuracy was 0.339, against 0.333 for the majority baseline and 0.353 for persistence;
  `dir_acc` 0.472; flat calls 22.6%. The backtest is labelled `band=not used (class signal) min_conf=0
  flat band k=0.25`, with net total return −82% against buy-and-hold +197%. On real BTC the classifier
  shows no direction skill, as expected for daily data.
- Deviation: §3 (app) is covered by the AppTest page tests but was not clicked through by hand in this
  session.
- Deviation: the SC-001 regime simulator uses μ/σ = 1 and persistence 0.99 (research R10 note).
- Follow-up (`/speckit-analyze` I2, A1–A3): the spec's non-positive-price and tie wording, the T005 and T035
  wording are fixed, and `tests/validation/test_classification.py::test_non_positive_close_is_unscored_and_counted`
  covers the CL=F case.
