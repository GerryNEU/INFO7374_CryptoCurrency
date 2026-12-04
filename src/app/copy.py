"""Labels, notes and help texts shared by every front end (spec 013, contracts/views.md ``copy.py``).

Moved verbatim from ``src/app/streamlit_app.py`` so the Streamlit page and the HTTP API use the
same words. Plain data only: no Streamlit, no Plotly.
"""

from __future__ import annotations

TARGET_LABELS = {"log_return": "Log return", "price": "Price"}            # sidebar choices

SHOWN_TARGETS = {**TARGET_LABELS, "direction": "Direction"}               # headers (spec 010)

SCHEME_LABELS = {"walk_forward": "Walk-forward", "quick_split": "Quick (single split)"}

METRIC_LABELS = {"rmse": "RMSE", "mae": "MAE", "mape": "MAPE (%)", "dir_acc": "Directional accuracy",
                 "rmse_ratio": "RMSE / naive", "mae_ratio": "MAE / naive", "n_test": "Test rows"}

SIGNAL_LABELS = {"long_short": "Long / short", "long_only": "Long only"}

FILL_LABELS = {"close_next": "Next close", "open_next": "Next open"}

SUMMARY_COLUMNS = {"strategy_net": "Strategy net", "strategy_gross": "Strategy gross",
                   "buy_hold_net": "Buy-and-hold net", "buy_hold_gross": "Buy-and-hold gross"}

STALE = "Results are for the previous selections; press Run to update them."

MODEL_NOTES = {   # one line under the Model picker (readability for non-specialists)
    "garch": "Constant mean + GARCH(1,1) volatility. Its strength is the forecast interval, not the "
             "direction; on price it gives a drift line.",
    "kalman": "Local-level state-space model, variances fitted by maximum likelihood; uses filtered "
              "states only, so no look-ahead.",
    "rnn": "Recurrent network (2 layers, 16 units) on the last 20 log returns, early-stopped on the "
           "latest part of the training window.",
    "lstm": "LSTM (input, forget and output gates), same 20-return window and early stopping as the RNN.",
    "rnn_dir": "RNN with a softmax output: predicts down / flat / up instead of a number.",
    "lstm_dir": "LSTM with a softmax output: predicts down / flat / up instead of a number.",
}

HOW_TO_READ = {
    "forecast": [
        "**RMSE / MAE** are the average size of the forecast error on days the model never saw. The "
        "green or red figure compares it with the naive \"tomorrow = today\" forecast: below 0% means "
        "a smaller error than naive.",
        "**Directional accuracy** is the share of days on which the forecast got the sign of the move "
        "right; 50% is a coin flip.",
        "On **log returns** models beat naive mostly by forecasting values near zero; on **price** they "
        "match naive, because daily crypto prices are close to a random walk.",
    ],
    "backtest": [
        "The rule goes **long** when the forecast is up and **short** when it is down (flat in long-only "
        "mode), deciding today and trading at the next close.",
        "**Net** figures pay the transaction cost on every trade; **B&H** is buy-and-hold over the same "
        "days, the benchmark to beat.",
        "**Sharpe** is return per unit of risk (above 0 is better than cash); **max drawdown** is the "
        "worst fall from a peak.",
    ],
    "compare": [
        "Every model is refit on the **same folds** and traded with the **same rule and costs**, so "
        "the rows are directly comparable.",
        "The bars rank models by Sharpe; grey bars are the naive baseline and buy-and-hold. The best "
        "row of the table is highlighted.",
        "Each model keeps its colour in every chart; the dashed dark line is buy-and-hold.",
    ],
}

PCT_MEASURES = ("Total return", "Annual return", "Annual volatility", "Max drawdown", "Time in market",
                "Mean |exposure|", "Hit rate", "Total cost")

SIGNED_MEASURES = ("Total return", "Annual return", "Sharpe", "Calmar")

CLASS_SCORE_LABELS = {"accuracy": "Accuracy", "bal_acc": "Balanced accuracy", "macro_f1": "Macro-F1",
                      "log_loss": "Log loss", "dir_acc": "Directional accuracy (up/down calls)",
                      "flat_share": "Flat calls", "n_scored": "Scored days"}

CLASS_NAMES = {-1: "down", 0: "flat", 1: "up"}

COUNT_ROWS = ("Rebalance days", "Days")

LANDING_STEPS = [
    ("Choose a coin and a model", "Bitcoin (the focus asset), Ethereum, Solana, BNB or XRP; GARCH, "
     "Kalman filter, RNN, LSTM or a direction classifier; price or log-return target; horizon 1, 5 "
     "or 10 days."),
    ("Score it out of sample", "Purged walk-forward folds refit the model on past data only, and every "
     "error is compared with the naive \"tomorrow = today\" baseline."),
    ("Trade the forecasts", "The Backtest tab turns forecasts into next-day positions after costs; "
     "Compare models ranks every model against buy-and-hold on the same days."),
]
