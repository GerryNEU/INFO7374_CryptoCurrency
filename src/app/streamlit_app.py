"""Forecast explorer page (spec 006, 008 and 010, contracts/ui.md).

Run with ``streamlit run src/app/streamlit_app.py``. The page only draws widgets and results; all
logic is in ``src/app/service.py``, ``src/app/report.py`` and ``src/app/backtesting.py``.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:           # `streamlit run` puts only src/app on the path
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.app import backtesting as bt  # noqa: E402
from src.app import report, service  # noqa: E402
from src.app import theme as th  # noqa: E402
from src.app.errors import UserFacingError  # noqa: E402
from src.app.service import RunRequest, RunResult  # noqa: E402
from src.app.settings import SCHEMES, default_dates, load_app_settings  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.assets import list_assets  # noqa: E402
from src.models import registry  # noqa: E402
from src.strategy import BacktestResult, ledger_csv, load_backtest_settings, summary_json  # noqa: E402
from src.strategy.settings import FILLS, SIGNAL_MODES  # noqa: E402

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
TAB_LABELS = [":material/show_chart: Forecast", ":material/account_balance_wallet: Backtest",
              ":material/leaderboard: Compare models"]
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


def how_to_read(tab: str) -> None:
    with st.expander("How to read these results", icon=":material/help:"):
        for line in HOW_TO_READ[tab]:
            st.markdown(f"- {line}")


def value_formatter(target: str):
    """Forecast values: percentages for log returns, prices with two decimals."""
    return (lambda v: th.pct(v, 2, signed=True)) if target == "log_return" else th.fixed(2)


# ----------------------------------------------------------------------------- data (cached)

@st.cache_data(show_spinner="Loading data…")
def load_data(ticker: str, start: date, end: date):
    """Cached on top of the data layer's disk cache (constitution: st.cache_data)."""
    req = RunRequest(ticker=ticker, start=start, end=end, model="garch", target="price", horizon=1,
                     scheme="quick_split")
    return service.load_data(req, fetcher=service.get_fetcher())


# ----------------------------------------------------------------------------- rendering helpers

def show_error(err: UserFacingError) -> None:
    st.error(f"{err.step}: {err.message}")
    if err.hint:
        st.caption(err.hint)


def chart(fig: go.Figure, key: str) -> None:
    """Every chart uses the page's own Plotly template (theme=None keeps Streamlit's off)."""
    st.plotly_chart(fig, key=key, theme=None, config=th.PLOTLY_CONFIG)


def run_header(title: str, details: list[str]) -> None:
    """Result header (contracts/ui.md "header line"): a short title plus the run details as chips."""
    st.subheader(title)
    st.markdown(th.chips(details), unsafe_allow_html=True)


def asset_name(ticker: str) -> str:
    return {a.ticker: a.name for a in list_assets()}.get(ticker, ticker)


def scored_chart(result: RunResult) -> go.Figure:
    rec, target = result.scored.records, result.request.target
    fig = go.Figure()
    if {"lower", "upper"} <= set(rec.columns) and rec["upper"].notna().any():
        fig.add_trace(go.Scatter(x=rec.index, y=rec["upper"], line={"width": 0}, showlegend=False,
                                 hoverinfo="skip", name="upper"))
        fig.add_trace(go.Scatter(x=rec.index, y=rec["lower"], line={"width": 0}, fill="tonexty",
                                 fillcolor=th.ACCENT_FILL, name="Forecast interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["y_true"], name="Actual",
                             line={"color": th.INK, "width": 1.2}))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["y_pred"], name="Forecast",
                             line={"color": th.ACCENT, "width": 2}))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["baseline_pred"], name="Naive baseline",
                             line=th.series_line(th.NAIVE_KEY), visible="legendonly"))
    return th.style(fig, height=430, ytitle=TARGET_LABELS[target],
                    yformat=".1%" if target == "log_return" else ",.4~g",
                    hoverformat=".2%" if target == "log_return" else ",.2f")


def forward_chart(result: RunResult) -> go.Figure:
    tail, fw = result.scored.records["y_true"].tail(60), result.forward
    fig = go.Figure(go.Scatter(x=tail.index, y=tail, name="Actual (last 60 rows)",
                               line={"color": th.INK, "width": 1.5}))
    err = None
    if fw.lower is not None and fw.upper is not None:
        err = {"type": "data", "symmetric": False, "array": [fw.upper - fw.y_pred],
               "arrayminus": [fw.y_pred - fw.lower], "color": th.HIGHLIGHT, "thickness": 1.5, "width": 6}
    fig.add_trace(go.Scatter(x=[fw.target_date], y=[fw.y_pred], mode="markers", name="Forward forecast",
                             marker={"size": 11, "color": th.HIGHLIGHT, "line": {"color": th.SURFACE,
                                                                                  "width": 2}},
                             error_y=err))
    fig.add_vline(x=fw.origin_date, line={"color": th.AXIS, "dash": "dot", "width": 1})
    target = result.request.target
    return th.style(fig, height=280, yformat=".1%" if target == "log_return" else ",.4~g",
                    hoverformat=".2%" if target == "log_return" else ",.2f")


def metrics_table(result: RunResult) -> pd.DataFrame:
    m = result.scored.metrics.rename(index={"model": registry.get(result.request.model).label,
                                            "naive": "Naive (baseline)"})
    return m[[c for c in METRIC_LABELS if c in m.columns]].rename(columns=METRIC_LABELS)


def forecast_kpis(result: RunResult) -> None:
    m = result.scored.metrics
    model, naive = m.loc["model"], m.loc["naive"]
    c = st.columns(4)
    c[0].metric("RMSE", th.num(model.get("rmse")), th.ratio_delta(model.get("rmse_ratio"), against="naive"),
                delta_color="inverse", border=True,
                help="Root mean squared error on the out-of-sample test rows; lower is better.")
    c[1].metric("MAE", th.num(model.get("mae")), th.ratio_delta(model.get("mae_ratio"), against="naive"),
                delta_color="inverse", border=True, help="Mean absolute error; lower is better.")
    d_dir = th.pp_delta(model.get("dir_acc"), naive.get("dir_acc"), against="naive")
    c[2].metric("Directional accuracy", th.pct(model.get("dir_acc")), d_dir,
                delta_color=th.delta_color(d_dir), delta_arrow=th.delta_arrow(d_dir), border=True,
                help="Share of test rows where the forecast got the sign of the move right.")
    c[3].metric("Test rows", f"{int(model.get('n_test', 0)):,}", border=True,
                help="Out-of-sample rows scored for both the model and the naive baseline.")


def render_result(result: RunResult) -> None:
    req, q, fw = result.request, result.quality, result.forward
    label = registry.get(req.model).label
    run_header(f"{asset_name(req.ticker)} · {label} · {SHOWN_TARGETS[req.target]}",
               [req.ticker, f"h = {req.horizon}", SCHEME_LABELS[req.scheme],
                f"{q.actual_start} → {q.actual_end}", f"{q.n_rows:,} rows",
                f"{len(result.scored.plan.folds)} fold(s)"])
    if q.truncated_by_holdout:
        st.info(f"The requested end date {req.end} is on or after the holdout cutoff, so the data were "
                f"cut at {q.actual_end}, the last trading day before it. The final holdout stays locked "
                "in development mode.")
    forecast_kpis(result)
    how_to_read("forecast")
    chart(scored_chart(result), "scored_chart")
    st.markdown("**Error metrics** (same test rows for the model and the naive baseline)")
    sig = (lambda v: th.num(v, 4))
    st.dataframe(th.table(metrics_table(result), cols={
        "RMSE": sig, "MAE": sig, "MAPE (%)": th.fixed(2), "Directional accuracy": th.pct,
        "RMSE / naive": th.fixed(3), "MAE / naive": th.fixed(3), "Test rows": th.count},
        highlight=registry.get(req.model).label), key="metrics")

    with st.container(border=True, key="forward_box"):
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            st.markdown("**Forecast past the end date (unscored)**")
            fmt = value_formatter(req.target)
            interval = (f" · 95% interval {fmt(fw.lower)} to {fmt(fw.upper)}"
                        if fw.lower is not None and fw.upper is not None else "")
            st.markdown(f"{fw.target_date.date()} (h = {req.horizon} after {fw.origin_date.date()}): "
                        f"**{fmt(fw.y_pred)}**{interval}")
            st.caption(f"Model fit on {fw.fit_start.date()} to {fw.fit_end.date()}. No actual value "
                       "exists yet, so this forecast is not part of any metric.")
        with right:
            chart(forward_chart(result), "forward_chart")

    # -- report block and downloads (US2: FR-020, FR-021)
    with st.expander("Report", expanded=False):
        st.json(result.report, expanded=1)
    stem = f"{req.ticker}_{req.model}_{req.target}_h{req.horizon}_{req.scheme}".replace("=", "")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("Forecasts (CSV)", report.forecasts_csv(result), file_name=f"{stem}.csv",
                       mime="text/csv", key="dl_csv")
    c2.download_button("Report (JSON)", report.report_json(result), file_name=f"{stem}.json",
                       mime="application/json", key="dl_json")

    # -- data behind the forecast (US3: FR-022)
    dq = report.data_quality(q)
    with st.expander("Data quality"):
        st.markdown(f"Rows used: **{dq['n_rows']}** ({dq['actual_start']} to {dq['actual_end']}) · "
                    f"corrected spikes: **{len(dq['corrected'])}** · dropped rows: "
                    f"**{len(dq['dropped'])}** · flagged jumps: **{len(dq['jumps'])}**")
        if dq["corrected"]:
            st.markdown("Corrected one-day spikes")
            st.dataframe(pd.DataFrame(dq["corrected"]), key="dq_corrected")
        if dq["dropped"]:
            st.markdown("Dropped rows")
            st.dataframe(pd.DataFrame(dq["dropped"]), key="dq_dropped")
    if result.notes:
        st.markdown("**Notes**")
        for note in result.notes:
            st.markdown(f"- {note}")


# ----------------------------------------------------------------------------- classifier view (010)

CLASS_SCORE_LABELS = {"accuracy": "Accuracy", "bal_acc": "Balanced accuracy", "macro_f1": "Macro-F1",
                      "log_loss": "Log loss", "dir_acc": "Directional accuracy (up/down calls)",
                      "flat_share": "Flat calls", "n_scored": "Scored days"}
CLASS_NAMES = {-1: "down", 0: "flat", 1: "up"}


def render_classification(result: RunResult) -> None:
    """Forecast tab for a direction classifier: scores only, no forecast chart (spec 010 FR-019a)."""
    req, q, sc = result.request, result.quality, result.scored
    res = sc.result
    run_header(f"{asset_name(req.ticker)} · {registry.get(req.model).label} · {SHOWN_TARGETS[req.target]}",
               [req.ticker, f"h = {req.horizon}", SCHEME_LABELS[req.scheme],
                f"{q.actual_start} → {q.actual_end}", f"{q.n_rows:,} rows", f"{len(sc.plan.folds)} fold(s)"])
    st.caption(f"Flat band = k × σ(train) × √h with k = {res.band_k:g}; per-fold band "
               f"{res.bands.min():.4g} to {res.bands.max():.4g}.")
    if q.truncated_by_holdout:
        st.info(f"The requested end date {req.end} is on or after the holdout cutoff, so the data were "
                f"cut at {q.actual_end}, the last trading day before it. The final holdout stays locked "
                "in development mode.")
    st.info("This model predicts direction (down / flat / up), not a price or return. "
            "Trading results for this classifier are in the Backtest tab.")
    if bool(res.aggregate["collapsed"]):
        st.warning("The classifier predicted (almost) the same class on every test day (collapse); "
                   "its scores say little about direction.")
    m = sc.metrics
    model, majority = m.loc["model"], m.loc["majority"]
    c = st.columns(4)
    for col, (key, label) in zip(c[:3], [("accuracy", "Accuracy"), ("bal_acc", "Balanced accuracy"),
                                         ("macro_f1", "Macro-F1")]):
        d = th.pp_delta(model.get(key), majority.get(key), against="majority")
        col.metric(label, th.pct(model.get(key)), d, delta_color=th.delta_color(d), delta_arrow=th.delta_arrow(d), border=True)
    c[3].metric("Scored days", f"{int(model.get('n_scored', 0)):,}", border=True,
                help="Three classes: chance level is about 33% accuracy.")
    st.markdown("**Classification scores** (same test days for the model and both baselines; "
                "one-hot baselines have a very large log loss by design)")
    names = {"model": registry.get(req.model).label, "majority": "Majority class (baseline)",
             "persistence": "Same as last h bars (baseline)"}
    table = sc.metrics.rename(index=names)[list(CLASS_SCORE_LABELS)].rename(columns=CLASS_SCORE_LABELS)
    pcts = {c: th.pct for c in ("Accuracy", "Balanced accuracy", "Macro-F1",
                                 "Directional accuracy (up/down calls)", "Flat calls")}
    st.dataframe(th.table(table, cols={**pcts, "Log loss": th.fixed(3), "Scored days": th.count},
                          highlight=names["model"]), key="clf_metrics")
    st.markdown("**Confusion matrix** (rows: actual class, columns: predicted class; darker = more days)")
    cm = res.confusion.rename(index=CLASS_NAMES, columns=CLASS_NAMES)
    st.dataframe(th.sequential_cells(cm), key="clf_confusion")

    with st.expander("Report", expanded=False):
        st.json(result.report, expanded=1)
    stem = f"{req.ticker}_{req.model}_{req.target}_h{req.horizon}_{req.scheme}".replace("=", "")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("Predictions (CSV)", report.forecasts_csv(result), file_name=f"{stem}.csv",
                       mime="text/csv", key="dl_csv")
    c2.download_button("Report (JSON)", report.report_json(result), file_name=f"{stem}.json",
                       mime="application/json", key="dl_json")
    if result.notes:
        st.markdown("**Notes**")
        for note in result.notes:
            st.markdown(f"- {note}")


# ----------------------------------------------------------------------------- backtest helpers (008)

def anchored_equity(b: BacktestResult, prices: pd.DataFrame) -> pd.DataFrame:
    """Equity series with a 1.0 anchor on the price row before the first backtest day (FR-003)."""
    led = b.ledger
    pos = prices.index.get_loc(b.description.start)
    anchor = prices.index[pos - 1] if pos > 0 else led.index[0] - pd.Timedelta(days=1)
    cols = {"Strategy net": "equity_net", "Strategy gross": "equity_gross",
            "Buy-and-hold": "bh_equity_net"}
    body = pd.DataFrame({name: led[col] for name, col in cols.items()})
    head = pd.DataFrame({name: [1.0] for name in cols}, index=pd.DatetimeIndex([anchor]))
    return pd.concat([head, body])


EQUITY_LINES = {"Strategy net": {"color": th.ACCENT, "width": 2},
                "Strategy gross": {"color": th.ACCENT, "dash": "dot", "width": 1.5},
                "Buy-and-hold": th.series_line(th.BUY_HOLD_KEY)}


def equity_chart(b: BacktestResult, prices: pd.DataFrame) -> go.Figure:
    eq = anchored_equity(b, prices)
    fig = go.Figure([go.Scatter(x=eq.index, y=eq[c], name=c, line=EQUITY_LINES[c]) for c in eq.columns])
    fig.add_hline(y=1.0, line={"color": th.AXIS, "width": 1})
    return th.style(fig, height=390, ytitle="Equity (start = 1)", yformat=".2f")


def drawdown_chart(b: BacktestResult, prices: pd.DataFrame) -> go.Figure:
    eq = anchored_equity(b, prices)[["Strategy net", "Buy-and-hold"]]
    dd = eq / eq.cummax() - 1.0
    fig = go.Figure([
        go.Scatter(x=dd.index, y=dd["Strategy net"], name="Strategy net", fill="tozeroy",
                   fillcolor=th.ACCENT_FILL, line=EQUITY_LINES["Strategy net"]),
        go.Scatter(x=dd.index, y=dd["Buy-and-hold"], name="Buy-and-hold", line=EQUITY_LINES["Buy-and-hold"]),
    ])
    return th.style(fig, height=250, ytitle="Drawdown", yformat=".0%")


def position_chart(b: BacktestResult) -> go.Figure:
    pos = b.ledger["position"]
    fig = go.Figure(go.Scatter(x=pos.index, y=pos, name="Exposure", fill="tozeroy", fillcolor=th.ACCENT_FILL,
                               line={"shape": "hv", "color": th.ACCENT, "width": 1.5}))
    fig.update_yaxes(range=[-1.1, 1.1], tickvals=[-1, 0, 1], ticktext=["Short", "Flat", "Long"])
    return th.style(fig, height=210, ytitle="Exposure")


def backtest_kpis(b: BacktestResult) -> None:
    s = b.summary
    net, bh = s["strategy_net"], s["buy_hold_net"]
    d_ret = th.pp_delta(net["total_return"], bh["total_return"], against="B&H")
    d_sh = th.diff_delta(net["sharpe"], bh["sharpe"], against="B&H")
    d_dd = th.pp_delta(-net["max_drawdown"], -bh["max_drawdown"], against="B&H")
    c = st.columns(5)
    c[0].metric("Net total return", th.pct(net["total_return"], signed=True), d_ret,
                delta_color=th.delta_color(d_ret), delta_arrow=th.delta_arrow(d_ret), border=True,
                help="Compounded return after transaction costs; B&H = buy-and-hold over the same days.")
    c[1].metric("Net Sharpe", th.num(net["sharpe"], 3), d_sh, delta_color=th.delta_color(d_sh), delta_arrow=th.delta_arrow(d_sh), border=True,
                help="Annualized with the asset's own calendar (365 for crypto, 252 otherwise).")
    c[2].metric("Max drawdown", th.pct(-net["max_drawdown"]), d_dd, delta_color=th.delta_color(d_dd), delta_arrow=th.delta_arrow(d_dd),
                border=True, help="Largest peak-to-trough fall of the net equity curve.")
    c[3].metric("Hit rate", th.pct(net["hit_rate"]), border=True,
                help="Share of days in the market with a positive gross return.")
    c[4].metric("Costs paid", th.pct(net["total_cost"], 2), border=True,
                help="Sum of the daily transaction-cost returns (per-side cost × traded exposure).")


SUMMARY_ROWS = {**bt.MEASURE_LABELS, "n_rebalance_days": "Rebalance days",
                "mean_abs_exposure": "Mean |exposure|", "n_days": "Days"}
COUNT_ROWS = ("Rebalance days", "Days")


def summary_display(b: BacktestResult):
    table = b.summary[list(SUMMARY_COLUMNS)].rename(columns=SUMMARY_COLUMNS)
    table = table.rename(index=SUMMARY_ROWS)
    table.index.name = "Measure"
    rows = {**{m: th.pct for m in PCT_MEASURES}, "Sharpe": th.fixed(2), "Calmar": th.fixed(2),
            "Turnover": th.fixed(1), **{m: th.count for m in COUNT_ROWS}}
    return th.table(table, rows=rows, signed_rows=SIGNED_MEASURES)


def settings_line(b: BacktestResult) -> str:
    d = b.description
    return (f"{d} | risk-free {d.risk_free_rate:g} | missing-forecast days {d.n_missing_forecast_days}"
            f" · undefined-return days {d.n_undefined_return_days}"
            f" · open-fallback days {d.n_open_fallback_days}")


def render_backtest(result: RunResult, prices: pd.DataFrame, knobs: bt.BacktestKnobs, stale: bool) -> None:
    """Backtest tab (contracts/ui.md): engine on the run's own forecasts, no refit (FR-002)."""
    state, req = st.session_state, result.request
    key = (req, knobs)
    if key not in state.backtests:
        try:
            state.backtests[key] = bt.backtest_run(result, prices, knobs)
        except UserFacingError as err:
            state.backtests[key] = err
    b = state.backtests[key]
    if stale:
        st.caption(STALE)
    if isinstance(b, UserFacingError):
        show_error(b)
        return
    d = b.description
    run_header(f"Backtest · {asset_name(req.ticker)} · {registry.get(req.model).label}",
               [req.ticker, SHOWN_TARGETS[req.target], f"h = {req.horizon}", SCHEME_LABELS[req.scheme],
                f"{d.start.date()} → {d.end.date()}", f"{d.n_days} days",
                SIGNAL_LABELS.get(knobs.signal_mode, knobs.signal_mode),
                f"cost {knobs.cost_per_side * 100:g}% per side"])
    backtest_kpis(b)
    how_to_read("backtest")
    chart(equity_chart(b, prices), "bt_equity")
    left, right = st.columns(2)
    with left:
        chart(drawdown_chart(b, prices), "bt_drawdown")
    with right:
        chart(position_chart(b), "bt_position")
    st.markdown("**Performance** (before and after transaction costs)")
    st.dataframe(summary_display(b), key="bt_summary",
                 height=36 * (len(b.summary) + 1) + 4)   # every measure visible, no inner scroll
    st.caption(settings_line(b))
    for note in d.notes:
        st.caption(note)
    stem = f"{req.ticker}_{req.model}_{req.target}_h{req.horizon}_{req.scheme}_backtest".replace("=", "")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("Ledger (CSV)", ledger_csv(b), file_name=f"{stem}.csv", mime="text/csv",
                       key="dl_bt_csv")
    c2.download_button("Backtest summary (JSON)", summary_json(b), file_name=f"{stem}.json",
                       mime="application/json", key="dl_bt_json")


# ----------------------------------------------------------------------------- settings panel (008 US3)

_KNOB_KEYS = ("bt_signal_mode", "bt_dead_band", "bt_fill", "bt_cost", "bt_min_conf")


def _knob_widget_values(k: bt.BacktestKnobs) -> dict:
    return {"bt_signal_mode": k.signal_mode, "bt_dead_band": k.dead_band * 100, "bt_fill": k.fill,
            "bt_cost": k.cost_per_side * 100, "bt_min_conf": k.min_confidence}


def _reset_knobs() -> None:
    st.session_state.update(_knob_widget_values(bt.default_knobs()))


def render_backtest_settings(sb, settings) -> bt.BacktestKnobs:
    """Shared trading-rule settings; returns the last valid knobs (FR-020, FR-021)."""
    state, ui = st.session_state, settings.backtest_ui
    for key, value in _knob_widget_values(bt.default_knobs()).items():
        state.setdefault(key, value)
    with sb.expander("Backtest settings"):
        mode = st.segmented_control("Signal", list(SIGNAL_MODES), key="bt_signal_mode", required=True,
                                    format_func=SIGNAL_LABELS.get, width="stretch")
        band = st.number_input("Dead band (%)", min_value=0.0, max_value=ui.max_dead_band * 100,
                               step=ui.dead_band_step * 100, format="%.3f", key="bt_dead_band")
        fill = st.segmented_control("Fill", list(FILLS), key="bt_fill", required=True,
                                    format_func=FILL_LABELS.get, width="stretch")
        cost = st.number_input("Cost per side (%)", min_value=0.0, max_value=ui.max_cost_per_side * 100,
                               step=ui.cost_step * 100, format="%.3f", key="bt_cost")
        min_conf = st.number_input("Minimum confidence (classifiers)", min_value=0.0,
                                   max_value=ui.max_min_confidence, step=ui.min_confidence_step,
                                   format="%.2f", key="bt_min_conf",
                                   help="Direction classifiers only: stay flat when the most likely "
                                        "class has a lower probability. The dead band is not used "
                                        "for classifiers.")
        knobs = bt.BacktestKnobs(signal_mode=mode, dead_band=round(float(band) / 100, 12), fill=fill,
                                 cost_per_side=round(float(cost) / 100, 12),
                                 min_confidence=round(float(min_conf), 12))
        issues = bt.validate_knobs(knobs, settings=settings)
        for issue in issues:
            st.error(issue.message)
        if not issues:
            state.knobs = knobs
        st.button("Reset", key="bt_reset", on_click=_reset_knobs)
        fixed = load_backtest_settings()
        st.caption(f"Fixed in configs/backtest.yaml: missing forecast = {fixed.missing_forecast}, "
                   f"risk-free rate = {fixed.risk_free_rate:g}.")
    return state.knobs


# ----------------------------------------------------------------------------- compare tab (008 US2)

MAX_DIRECT_LABELS = 5        # more lines than this: legend and table only (labels would collide)


def overlay_chart(lb: bt.Leaderboard, prices: pd.DataFrame) -> go.Figure:
    fig, ends = go.Figure(), []
    for label, res in lb.backtests.results.items():
        eq = anchored_equity(res, prices)["Strategy net"]
        name = bt.display_label(label)
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=name, line=th.series_line(label)))
        ends.append((name, eq.index[-1], float(eq.iloc[-1])))
    first = next(iter(lb.backtests.results.values()))
    eq = anchored_equity(first, prices)["Buy-and-hold"]
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="Buy-and-hold", line=th.series_line(th.BUY_HOLD_KEY)))
    ends.append(("Buy-and-hold", eq.index[-1], float(eq.iloc[-1])))
    fig.add_hline(y=1.0, line={"color": th.AXIS, "width": 1})
    if len(ends) <= MAX_DIRECT_LABELS:
        th.end_labels(fig, ends)
    return th.style(fig, height=420, ytitle="Net equity (start = 1)", yformat=".2f")


def sharpe_chart(lb: bt.Leaderboard, basis: str) -> go.Figure:
    """Horizontal bars ranking every row by Sharpe (best on top), coloured by model."""
    s = lb.table[f"sharpe_{basis}"].dropna().sort_values()
    fig = go.Figure(go.Bar(
        x=s.to_numpy(), y=[bt.display_label(k) for k in s.index], orientation="h",
        marker={"color": [th.bar_color(k) for k in s.index], "cornerradius": 4},
        text=[f"{v:.2f}" for v in s], textposition="outside", textfont={"color": th.INK, "size": 12},
        cliponaxis=False, hovertemplate="%{y}: Sharpe %{x:.2f}<extra></extra>", showlegend=False))
    fig.add_vline(x=0, line={"color": th.AXIS, "width": 1})
    th.style(fig, height=70 + 38 * len(s))
    span = max(float(s.abs().max()), 0.1) if len(s) else 1.0
    fig.update_xaxes(title_text=f"Sharpe ratio ({basis})", showgrid=True, gridcolor=th.GRID,
                     range=[min(0.0, float(s.min())) - 0.25 * span, max(0.0, float(s.max())) + 0.25 * span])
    fig.update_yaxes(showgrid=False, ticks="")
    fig.update_layout(hovermode="closest", bargap=0.35, margin={"l": 8, "r": 8, "t": 10, "b": 8})
    return fig


def leaderboard_table(lb: bt.Leaderboard, basis: str):
    view = bt.measure_view(lb, basis)
    pcts = ("Total return", "Annual return", "Annual volatility", "Max drawdown", "Time in market",
            "Hit rate", "Total cost")
    cols = {**{f"{m} ({basis})": th.pct for m in pcts},
            **{f"{m} ({basis})": th.fixed(2) for m in ("Sharpe", "Calmar")},
            f"Turnover ({basis})": th.fixed(1), "RMSE": (lambda v: th.num(v, 4)), "MAE": (lambda v: th.num(v, 4)),
            "MAPE (%)": th.fixed(2), "Directional accuracy": th.pct, "RMSE / naive": th.fixed(3),
            "Balanced accuracy": th.pct, "Log loss": th.fixed(3), "Flat calls": th.pct}
    sharpe = view[f"Sharpe ({basis})"].drop(index=[bt.display_label(th.BUY_HOLD_KEY)], errors="ignore")
    best = sharpe.astype(float).idxmax() if sharpe.notna().any() else None
    return th.table(view, cols=cols, highlight=best,
                    signed_cols=[f"{m} ({basis})" for m in ("Total return", "Annual return", "Sharpe")],
                    muted=[bt.display_label(th.BUY_HOLD_KEY), bt.display_label(th.NAIVE_KEY)])


def compare_kpis(lb: bt.Leaderboard) -> None:
    t = lb.table
    models = t.drop(index=[k for k in (th.BUY_HOLD_KEY,) if k in t.index])
    sharpe = models["sharpe_net"].dropna()
    c = st.columns(3)
    if not sharpe.empty:
        best = sharpe.idxmax()
        c[0].metric(f"Best net Sharpe · {bt.display_label(best)}", th.num(sharpe[best], 3), border=True,
                    help="Highest Sharpe ratio after costs among the compared models and the naive "
                         "baseline.")
        d = th.pp_delta(models.loc[best, "total_return_net"],
                        t.loc[th.BUY_HOLD_KEY, "total_return_net"] if th.BUY_HOLD_KEY in t.index else None,
                        against="B&H")
        c[1].metric("Its net total return", th.pct(models.loc[best, "total_return_net"], signed=True), d,
                    delta_color=th.delta_color(d), delta_arrow=th.delta_arrow(d), border=True,
                    help="Net total return of the best-Sharpe model; B&H = buy-and-hold.")
    if th.BUY_HOLD_KEY in t.index:
        c[2].metric("Buy-and-hold net Sharpe", th.num(t.loc[th.BUY_HOLD_KEY, "sharpe_net"], 3), border=True,
                    help="The passive benchmark over the same days.")


def render_leaderboard(lb: bt.Leaderboard, run: bt.ComparisonRun, prices: pd.DataFrame) -> None:
    r, d = lb.request, lb.description
    start, end, n = lb.period
    st.subheader(f"Leaderboard · {r.ticker} · {SHOWN_TARGETS[r.target]} · h = {r.horizon} · "
                 f"{SCHEME_LABELS[r.scheme]}")
    st.markdown(th.chips([f"evaluation: {d['evaluation']}", "out of sample, never the holdout",
                          f"{start.date()} → {end.date()}", f"{n} days"]), unsafe_allow_html=True)
    compare_kpis(lb)
    how_to_read("compare")
    basis = st.segmented_control("Figures", ["net", "gross"], key="cmp_basis", default="net", required=True,
                                 format_func=lambda b: "Net of costs" if b == "net" else "Gross (before costs)")
    st.caption(f"Showing {'net' if basis == 'net' else 'gross'} figures · sorted by net Sharpe "
               "(click a column to sort) · cost "
               f"{d['cost_per_side'] * 100:g}% per side · {d['signal_mode']} · fill {d['fill']}")
    st.markdown(f"**Sharpe ranking** ({'net of costs' if basis == 'net' else 'before costs'})")
    chart(sharpe_chart(lb, basis), "cmp_sharpe")
    st.dataframe(leaderboard_table(lb, basis), key="cmp_table")
    st.markdown("**Net equity over the common period**")
    chart(overlay_chart(lb, prices), "cmp_equity")
    for model, message in lb.failed.items():
        st.warning(f"{registry.get(model).label} failed and is not in the leaderboard: {message}")
    if run.reused:
        st.caption("Reused from finished runs (not refit): "
                   + ", ".join(registry.get(m).label for m in run.reused))
    for note in run.notes:
        st.caption(note)
    stem = f"{r.ticker}_compare_{r.target}_h{r.horizon}_{r.scheme}".replace("=", "")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("Leaderboard (CSV)", bt.leaderboard_csv(lb), file_name=f"{stem}.csv",
                       mime="text/csv", key="dl_cmp_csv")
    c2.download_button("Comparison (JSON)", bt.comparison_json(lb), file_name=f"{stem}.json",
                       mime="application/json", key="dl_cmp_json")


def render_compare(req: RunRequest, target: str, settings, knobs: bt.BacktestKnobs, blocked: bool) -> None:
    """Compare models tab (contracts/ui.md): shared folds, partial failure, reuse, stop.

    ``target`` is the sidebar's forecaster target (a classifier ``req`` carries "direction").
    Classifiers are offered but not selected by default (spec 010).
    """
    state = st.session_state
    selectable = [s.key for s in registry.selectable()]
    state.setdefault("cmp_models", [s.key for s in registry.selectable(kind="forecaster")])
    models = st.multiselect("Models to compare", selectable, key="cmp_models",
                            format_func=lambda k: registry.get(k).label)
    creq = bt.ComparisonRequest(req.ticker, req.start, req.end, target, req.horizon, req.scheme,
                                tuple(models))
    issues = bt.validate_comparison(creq, settings=settings)
    for issue in issues:
        st.error(issue.message)
    if not issues:
        est = bt.estimate_comparison(creq, settings=settings, runs=state.results)
        if est.n_fits is not None:
            st.caption(f"About {est.n_fits} fits ({len(creq.models) - len(est.reused)} models × "
                       f"{est.n_folds} folds + naive); {len(est.reused)} reused from finished runs.")
        if est.slow and creq.scheme == "walk_forward":
            st.warning(", ".join(registry.get(m).label for m in est.slow) + " refit once per fold: "
                       "this comparison may take several minutes. You can stop it while it runs.")
    clicked = st.button("Compare models", key="cmp_run", type="primary",
                        disabled=bool(issues) or blocked or bool(state.running))

    if state.stopped == "compare":
        st.warning("Comparison stopped — no results were saved.")
        state.stopped = None
    if clicked:
        state.cmp_error = None
        if creq in state.comparisons:
            state.current_comparison = creq
        else:
            state.running = "compare"
            progress = st.progress(0.0, text="Loading data…")
            stop_slot = st.empty()                       # Stop is shown only while running
            stop_slot.button("Stop", key="cmp_stop")
            try:
                prices, _ = load_data(creq.ticker, creq.start, creq.end)

                def on_fold(p) -> None:
                    progress.progress(p.done / p.total, text=f"fold {p.done} / {p.total} ({p.label})")

                run = bt.run_comparison(creq, prices, on_fold=on_fold, settings=settings,
                                        model_overrides=service.MODEL_OVERRIDES, runs=state.results)
                state.comparisons[creq] = run            # stored only after the whole run (FR-017)
                state.current_comparison = creq
            except UserFacingError as err:
                state.cmp_error = err
            state.running = None
            progress.empty()
            stop_slot.empty()

    if state.cmp_error is not None:
        show_error(state.cmp_error)
    cur = state.current_comparison
    if cur is None:
        if state.cmp_error is None:
            st.info("Choose the models and press Compare models.")
        return
    if cur != creq:
        st.caption(STALE.replace("press Run", "press Compare models"))
    run = state.comparisons[cur]
    prices, _ = load_data(cur.ticker, cur.start, cur.end)
    key = (cur, knobs)
    if key not in state.leaderboards:
        try:
            state.leaderboards[key] = bt.leaderboard(run, prices, knobs)
        except UserFacingError as err:
            state.leaderboards[key] = err
    lb = state.leaderboards[key]
    if isinstance(lb, UserFacingError):
        show_error(lb)
    else:
        render_leaderboard(lb, run, prices)


# ----------------------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="Crypto Forecast Lab", page_icon="📈", layout="wide")
    st.markdown(th.CSS, unsafe_allow_html=True)
    state = st.session_state
    state.setdefault("results", {})
    state.setdefault("current", None)
    state.setdefault("running", False)
    state.setdefault("last_error", None)
    state.setdefault("stopped", None)            # None | "run" | "compare"
    state.setdefault("backtests", {})
    state.setdefault("comparisons", {})
    state.setdefault("leaderboards", {})
    state.setdefault("current_comparison", None)
    state.setdefault("cmp_error", None)

    st.markdown(th.hero("INFO7374 · Trading System Engineering · Cryptocurrency team", "Crypto Forecast Lab",
                        "Forecast daily Bitcoin and major-coin prices or log returns with GARCH, a Kalman "
                        "filter, an RNN and an LSTM, score them out of sample against a naive baseline, "
                        "and trade the forecasts after transaction costs."), unsafe_allow_html=True)
    try:
        settings = load_app_settings()
        cfg = load_config()
    except Exception as exc:  # noqa: BLE001
        show_error(UserFacingError("config", f"Configuration problem: {exc}"))
        return
    final_eval = cfg.data.holdout.mode != "dev"

    # An interrupted run (Stop or any widget change while running) leaves `running` set.
    if state.running:
        state.stopped = state.running
        state.running = None

    # -- inputs
    sb = st.sidebar
    sb.header("Inputs")
    sb.markdown(th.section_label("Coin"), unsafe_allow_html=True)
    assets = {a.ticker: a for a in list_assets()}
    tickers = list(assets)
    ticker = sb.selectbox("Asset", tickers, index=tickers.index(settings.default_asset), key="asset",
                          format_func=lambda t: f"{assets[t].name} ({t})")
    asset_msg = sb.empty()
    d_start, d_end = default_dates(settings)
    start = sb.date_input("Start date", value=d_start, min_value=date(1990, 1, 1),
                          max_value=date.today(), key="start")
    end = sb.date_input("End date (inclusive)", value=d_end, min_value=date(1990, 1, 1),
                        max_value=date.today(), key="end")
    date_msg = sb.empty()
    sb.markdown(th.section_label("Model"), unsafe_allow_html=True)
    models = [s.key for s in registry.selectable()]
    model = sb.selectbox("Model", models, key="model", format_func=lambda k: registry.get(k).label)
    if model in MODEL_NOTES:
        sb.caption(MODEL_NOTES[model])
    model_msg = sb.empty()
    target = sb.segmented_control("Target", list(TARGET_LABELS), key="target", default="log_return",
                                  required=True, format_func=TARGET_LABELS.get, width="stretch")
    if registry.is_classifier(model):
        sb.caption("Ignored for direction classifiers (target: direction).")
    horizons = list(settings.allowed_horizons)
    horizon = sb.segmented_control("Horizon (days ahead)", horizons, key="horizon",
                                   default=cfg.experiment.horizon, required=True, width="stretch",
                                   format_func=lambda h: f"{h} day{'s' if h > 1 else ''}")
    horizon_msg = sb.empty()
    sb.markdown(th.section_label("Evaluation"), unsafe_allow_html=True)
    scheme = sb.segmented_control("Evaluation scheme", list(SCHEMES), key="scheme",
                                  default=settings.default_scheme, required=True, width="stretch",
                                  format_func=SCHEME_LABELS.get)
    scheme_msg = sb.empty()

    req = RunRequest(ticker=ticker, start=start, end=end, model=model, target=target,
                     horizon=int(horizon), scheme=scheme)
    issues = service.validate_request(req, settings=settings)
    slots = {"asset": asset_msg, "dates": date_msg, "start": date_msg, "end": date_msg,
             "model": model_msg, "target": model_msg, "horizon": horizon_msg, "scheme": scheme_msg}
    by_slot: dict = {}
    for issue in issues:
        by_slot.setdefault(slots.get(issue.field, date_msg), []).append(issue.message)
    for slot, messages in by_slot.items():
        slot.error(" ".join(messages))

    if not issues and scheme == "walk_forward":
        n = service.estimate_folds(req, settings=settings)
        if n is not None:
            sb.caption(f"About {n} folds × 1 model (direction classifier)." if registry.is_classifier(model)
                       else f"About {n} folds × 2 models (selected model and naive baseline).")
            if model in settings.slow_models:
                sb.warning(f"{registry.get(model).label} refits once per fold: this run may take a "
                           "minute or more. You can stop it while it runs.")

    if final_eval:
        st.error("The final holdout is unlocked (holdout.mode: final_eval in configs/data.yaml). "
                 "The forecast UI only runs in development mode; run final evaluation outside the app.")
    run_clicked = sb.button("Run", key="run", type="primary", disabled=bool(issues) or final_eval,
                            icon=":material/play_arrow:", width="stretch")
    try:
        knobs = render_backtest_settings(sb, settings)
    except Exception as exc:  # noqa: BLE001
        show_error(UserFacingError("config", f"Configuration problem: {exc}"))
        return

    # -- run
    if state.stopped == "run":
        st.warning("Run stopped — no results were saved.")
        state.stopped = None
    if run_clicked:
        state.last_error = None
        if req in state.results:
            state.current = req                       # same selections: no refit (FR-014a)
        else:
            state.running = "run"
            progress = st.progress(0.0, text="Loading data…")
            stop_slot = st.empty()                       # Stop is shown only while running
            stop_slot.button("Stop", key="stop")
            try:
                data = load_data(req.ticker, req.start, req.end)

                def on_fold(p) -> None:
                    progress.progress(p.done / p.total, text=f"fold {p.done} / {p.total} ({p.label})")

                service.store_run(state.results, req, lambda: service.run(
                    req, data=data, on_fold=on_fold, settings=settings,
                    model_overrides=service.MODEL_OVERRIDES))
                state.current = req
            except UserFacingError as err:
                state.last_error = err
            state.running = None
            progress.empty()
            stop_slot.empty()

    # -- results
    tab_forecast, tab_backtest, tab_compare = st.tabs(
        TAB_LABELS, key="main_tabs")   # keeps the open tab across reruns
    with tab_forecast:
        if state.last_error is not None:
            show_error(state.last_error)
        if state.current is not None:
            if state.current != req:
                st.caption(STALE)
            shown = state.results[state.current]
            (render_classification if shown.kind == "classifier" else render_result)(shown)
        elif state.last_error is None:
            st.info("Choose the inputs in the sidebar and press Run.")
            render_landing()
    with tab_backtest:
        if state.current is None:
            st.info("Run a forecast first: the backtest trades the forecasts of the last run.")
        else:
            cur = state.current
            prices, _ = load_data(cur.ticker, cur.start, cur.end)
            render_backtest(state.results[cur], prices, knobs, stale=cur != req)
    with tab_compare:
        render_compare(req, target, settings, knobs, blocked=final_eval)

    holdout = cfg.data.holdout
    st.markdown(th.footer(
        f"Daily closes from Yahoo Finance · {len(assets)} "
        f"{'cryptocurrencies' if all(a.asset_class == 'crypto' for a in assets.values()) else 'assets'}"
        f" in scope · data from "
        f"{holdout.cutoff} on are the locked final holdout ({holdout.mode} mode) · every backtest pays "
        f"{load_backtest_settings().cost_per_side * 100:g}% per side · INFO7374 final project"),
        unsafe_allow_html=True)


LANDING_STEPS = [
    ("Choose a coin and a model", "Bitcoin (the focus asset), Ethereum, Solana, BNB or XRP; GARCH, "
     "Kalman filter, RNN, LSTM or a direction classifier; price or log-return target; horizon 1, 5 "
     "or 10 days."),
    ("Score it out of sample", "Purged walk-forward folds refit the model on past data only, and every "
     "error is compared with the naive \"tomorrow = today\" baseline."),
    ("Trade the forecasts", "The Backtest tab turns forecasts into next-day positions after costs; "
     "Compare models ranks every model against buy-and-hold on the same days."),
]


def render_landing() -> None:
    cols = st.columns(len(LANDING_STEPS))
    for i, (col, (title, body)) in enumerate(zip(cols, LANDING_STEPS), start=1):
        col.markdown(th.step_card(i, title, body), unsafe_allow_html=True)


main()
