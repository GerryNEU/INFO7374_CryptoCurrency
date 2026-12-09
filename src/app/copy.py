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
        "**Naive** means the last value: the last close on **price** (a random walk) and the last daily "
        "return on **log returns** (persistence). Persistence is a weak bar: forecasting a zero return "
        "already beats it, so on log returns compare with zero too (Findings).",
        "**Horizon h**: on price, the forecast is the close h days ahead; on log returns, it is the single "
        "day's return h days ahead, not the h-day cumulative return.",
        "The chart shows the last 3 months by default; the KPIs and the table cover the whole evaluation "
        "period.",
    ],
    "backtest": [
        "The rule goes **long** when the forecast is up and **short** when it is down (flat in long-only "
        "mode). It decides at today's close, fills at the next close and earns the return after that.",
        "**Net** figures pay the transaction cost on every trade; **B&H** is buy-and-hold over the same "
        "days, the benchmark to beat.",
        "**Sharpe** is return per unit of risk (above 0 is better than cash); **max drawdown** is the "
        "worst fall from a peak.",
        "**Profitable days** counts days with a position whose gross return was positive (not a per-trade "
        "win rate); **CAGR** is the compound annual growth rate; **cost drag** sums the daily cost returns.",
    ],
    "compare": [
        "Every model is refit on the **same folds** and traded with the **same rule and costs**, so "
        "the rows are directly comparable.",
        "The bars rank models by Sharpe; grey bars are the naive baseline and buy-and-hold. The best "
        "row of the table is highlighted.",
        "Each model keeps its colour in every chart; the dashed dark line is buy-and-hold.",
    ],
}

METRIC_HELP = {   # hover definitions behind the (?) next to every measure (KPI cards, table headers and rows)
    # forecast accuracy
    "RMSE": "Root mean squared error: the typical size of a forecast miss, with large misses weighted "
            "more. Same units as the target; lower is better.",
    "MAE": "Mean absolute error: the average size of a forecast miss. Same units as the target; lower is better.",
    "MAPE (%)": "Mean absolute percentage error: the average miss as a percentage of the actual value. "
                "Price target only; lower is better.",
    "Directional accuracy": "Share of days on which the forecast got the sign of the move (up or down) "
                            "right. 50% is a coin flip.",
    "RMSE / naive": "The model's RMSE divided by the naive baseline's on the same days. Below 1 means a "
                    "smaller error than naive.",
    "MAE / naive": "The model's MAE divided by the naive baseline's on the same days. Below 1 means a "
                   "smaller error than naive.",
    "Test rows": "Out-of-sample days scored for both the model and the naive baseline.",
    "Scored days": "Out-of-sample days on which the forecast was scored.",
    "Days": "Number of days in the evaluation or backtest window.",
    # trading performance
    "Total return": "Growth of the equity curve over the whole period, with daily returns compounded.",
    "Net total return": "Compounded return after transaction costs; B&H = buy-and-hold over the same days.",
    "Net return": "Compounded total return after transaction costs.",
    "Gross return": "Compounded total return before transaction costs.",
    "CAGR": "Compound annual growth rate: the constant yearly return that gives the same total return. "
            "Annualized with the asset's calendar (365 days for crypto).",
    "Annual volatility": "Standard deviation of daily returns × √(days per year). How much the strategy "
                         "swings; lower is calmer.",
    "Sharpe": "Mean daily return ÷ its standard deviation, annualized; risk-free rate 0. Return per unit "
              "of risk; higher is better, above 0 beats cash.",
    "Net Sharpe": "Sharpe ratio after transaction costs: mean daily net return ÷ its standard deviation, "
                  "annualized; risk-free rate 0.",
    "Gross Sharpe": "Sharpe ratio before transaction costs.",
    "Max drawdown": "Largest fall from a peak of the equity curve to a later trough. The worst loss an "
                    "investor would have sat through.",
    "Calmar": "CAGR ÷ max drawdown: yearly return per unit of worst loss. Higher is better.",
    "Turnover": "Sum of all daily position changes. Going from long to short counts 2; buy-and-hold counts "
                "2 (one entry, one exit). More turnover means more cost.",
    "Time in market": "Share of days with a non-zero position.",
    "Mean |exposure|": "Average absolute position size; 1 = fully invested long or short every day.",
    "Rebalance days": "Days on which the position changed, so a trade was made and paid for.",
    "Profitable days": "Share of days with a non-zero position whose gross return was positive. A daily "
                       "figure, not a per-trade win rate.",
    "Cost drag (sum)": "Sum of the daily cost returns (per-side cost × traded exposure). Not the same as the "
                       "gap between gross and net total return, which compounds.",
    "B&H net return": "Buy-and-hold's total return over the same days, after its entry and exit costs.",
    "B&H Sharpe": "Buy-and-hold's net Sharpe ratio over the same days: the passive benchmark to beat.",
    # classifiers
    "Accuracy": "Share of days on which the predicted class (down, flat or up) was right. Chance is about 33%.",
    "Balanced accuracy": "Average of the hit rates for down, flat and up, so a rare class counts as much "
                         "as a common one. Chance is about 33%.",
    "Macro-F1": "Average F1 score (balance of precision and recall) over the three classes; 1 is perfect.",
    "Log loss": "Average −log of the probability given to the class that happened. Lower is better; "
                "guessing 1/3 each scores 1.10.",
    "Flat calls": "Share of days on which the classifier predicted flat (no position).",
    "Directional accuracy (up/down calls)": "Share of up or down calls that got the sign of the move right; "
                                            "flat calls are left out.",
    # walk-forward vs holdout
    "RMSE walk-forward": "RMSE over the purged walk-forward folds on development data.",
    "RMSE holdout": "RMSE on the locked holdout, data the frozen models never saw.",
    "MAE walk-forward": "MAE over the purged walk-forward folds on development data.",
    "MAE holdout": "MAE on the locked holdout, data the frozen models never saw.",
    "Dir. acc. walk-forward": "Directional accuracy over the walk-forward folds on development data.",
    "Dir. acc. holdout": "Directional accuracy on the locked holdout.",
    # significance and calibration
    "Benchmark": "What the model is tested against: naive (repeat the last value) or zero (forecast no move, "
                 "the random walk).",
    "RMSE model": "The model's RMSE on the tested days.",
    "RMSE benchmark": "The benchmark's RMSE on the same days.",
    "DM statistic": "Diebold–Mariano statistic on the difference in squared errors. Negative means the model's "
                    "errors are smaller than the benchmark's.",
    "p-value": "Chance of a result at least this extreme if there were no real difference. Below 0.05 counts "
               "as significant.",
    "Significant (5%)": "Yes when the Diebold–Mariano p-value is below 0.05: the model is more accurate than "
                        "the benchmark, not just lucky.",
    "Nominal": "The coverage the prediction interval is built for (95%).",
    "Coverage": "Share of days on which the actual value fell inside the prediction interval. Should be "
                "close to the nominal level.",
    "Below": "Days on which the actual value fell below the interval's lower bound.",
    "Above": "Days on which the actual value fell above the interval's upper bound.",
    "Mean width": "Average width of the prediction interval (upper − lower), in the target's units.",
    "Kupiec LR": "Kupiec's likelihood-ratio statistic: how far the miss rate is from the nominal 5%. Above "
                 "3.84 rejects calibration at 5%.",
    "Coverage not rejected (5%)": "Yes when Kupiec's test does not reject the nominal coverage at 5%: the "
                                  "interval is calibrated.",
    # cost sensitivity
    "Sharpe, no cost": "Net Sharpe ratio if trading were free.",
    "Sharpe at 0.1%": "Net Sharpe ratio at the project's default cost of 0.1% per side.",
    "Beats B&H": "Yes when the strategy's net Sharpe is above buy-and-hold's at the default cost.",
    "Break-even cost": "Per-side cost at which the net Sharpe falls to zero. Empty when the strategy stays "
                       "profitable up to 1% or loses before any cost.",
}


def metric_help(label: str) -> str | None:
    """Hover definition for a measure label; leaderboard columns carry a " (net)" or " (gross)" suffix."""
    if label in METRIC_HELP:
        return METRIC_HELP[label]
    for suffix, note in ((" (net)", " (After costs.)"), (" (gross)", " (Before costs.)")):
        base = label[: -len(suffix)]
        if label.endswith(suffix) and base in METRIC_HELP:
            return METRIC_HELP[base] + note
    return None


PCT_MEASURES = ("Total return", "CAGR", "Annual volatility", "Max drawdown", "Time in market",
                "Mean |exposure|", "Profitable days", "Cost drag (sum)")

SIGNED_MEASURES = ("Total return", "CAGR", "Sharpe", "Calmar")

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
