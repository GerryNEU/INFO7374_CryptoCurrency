"""Forecast explorer page (spec 006, contracts/ui.md).

Run with ``streamlit run src/app/streamlit_app.py``. The page only draws widgets and results; all
logic is in ``src/app/service.py`` and ``src/app/report.py``.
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

from src.app import report, service  # noqa: E402
from src.app.errors import UserFacingError  # noqa: E402
from src.app.service import RunRequest, RunResult  # noqa: E402
from src.app.settings import SCHEMES, default_dates, load_app_settings  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.assets import list_assets  # noqa: E402
from src.models import registry  # noqa: E402

TARGET_LABELS = {"log_return": "Log return", "price": "Price"}
SCHEME_LABELS = {"walk_forward": "Walk-forward", "quick_split": "Quick (single split)"}
METRIC_LABELS = {"rmse": "RMSE", "mae": "MAE", "mape": "MAPE (%)", "dir_acc": "Directional accuracy",
                 "rmse_ratio": "RMSE / naive", "mae_ratio": "MAE / naive", "n_test": "Test rows"}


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


def scored_chart(result: RunResult) -> go.Figure:
    rec, target = result.scored.records, result.request.target
    fig = go.Figure()
    if {"lower", "upper"} <= set(rec.columns) and rec["upper"].notna().any():
        fig.add_trace(go.Scatter(x=rec.index, y=rec["upper"], line={"width": 0}, showlegend=False,
                                 hoverinfo="skip", name="upper"))
        fig.add_trace(go.Scatter(x=rec.index, y=rec["lower"], line={"width": 0}, fill="tonexty",
                                 fillcolor="rgba(99,110,250,0.18)", name="Forecast interval"))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["y_true"], name="Actual", line={"color": "#444"}))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["y_pred"], name="Forecast", line={"color": "#636efa"}))
    fig.add_trace(go.Scatter(x=rec.index, y=rec["baseline_pred"], name="Naive baseline",
                             line={"dash": "dash", "width": 1, "color": "#999"}, visible="legendonly"))
    fig.update_layout(height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      yaxis_title=TARGET_LABELS[target], legend={"orientation": "h", "y": 1.08})
    return fig


def forward_chart(result: RunResult) -> go.Figure:
    tail, fw = result.scored.records["y_true"].tail(60), result.forward
    fig = go.Figure(go.Scatter(x=tail.index, y=tail, name="Actual (last 60 rows)", line={"color": "#444"}))
    err = None
    if fw.lower is not None and fw.upper is not None:
        err = {"type": "data", "symmetric": False, "array": [fw.upper - fw.y_pred],
               "arrayminus": [fw.y_pred - fw.lower]}
    fig.add_trace(go.Scatter(x=[fw.target_date], y=[fw.y_pred], mode="markers", name="Forward forecast",
                             marker={"size": 10, "color": "#ef553b"}, error_y=err))
    fig.update_layout(height=260, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      legend={"orientation": "h", "y": 1.15})
    return fig


def metrics_table(result: RunResult) -> pd.DataFrame:
    m = result.scored.metrics.rename(index={"model": registry.get(result.request.model).label,
                                            "naive": "Naive (baseline)"})
    return m[[c for c in METRIC_LABELS if c in m.columns]].rename(columns=METRIC_LABELS)


def render_result(result: RunResult) -> None:
    req, q, fw = result.request, result.quality, result.forward
    label = registry.get(req.model).label
    st.subheader(f"{req.ticker} · {label} · {TARGET_LABELS[req.target]} · h = {req.horizon} · "
                 f"{SCHEME_LABELS[req.scheme]}")
    st.caption(f"Data used: {q.actual_start} to {q.actual_end} ({q.n_rows} rows). "
               f"Scored out of sample on {len(result.scored.plan.folds)} fold(s).")
    if q.truncated_by_holdout:
        st.info(f"The requested end date {req.end} is on or after the holdout cutoff, so the data were "
                f"cut at {q.actual_end}, the last trading day before it. The final holdout stays locked "
                "in development mode.")
    st.plotly_chart(scored_chart(result), key="scored_chart")
    st.markdown("**Error metrics** (same test rows for the model and the naive baseline)")
    st.dataframe(metrics_table(result), key="metrics")

    with st.container(border=True, key="forward_box"):
        st.markdown("**Forecast past the end date (unscored)**")
        interval = (f" · interval {fw.lower:,.6g} to {fw.upper:,.6g}"
                    if fw.lower is not None and fw.upper is not None else "")
        st.markdown(f"{fw.target_date.date()} (h = {req.horizon} after {fw.origin_date.date()}): "
                    f"**{fw.y_pred:,.6g}**{interval}")
        st.caption(f"Model fit on {fw.fit_start.date()} to {fw.fit_end.date()}. No actual value "
                   "exists yet, so this forecast is not part of any metric.")
        st.plotly_chart(forward_chart(result), key="forward_chart")

    # -- report block and downloads (US2: FR-020, FR-021)
    with st.expander("Report", expanded=True):
        st.json(result.report, expanded=1)
    stem = f"{req.ticker}_{req.model}_{req.target}_h{req.horizon}_{req.scheme}".replace("=", "")
    c1, c2 = st.columns(2)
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


# ----------------------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="Forecast explorer", layout="wide")
    state = st.session_state
    state.setdefault("results", {})
    state.setdefault("current", None)
    state.setdefault("running", False)
    state.setdefault("last_error", None)
    state.setdefault("stopped", False)

    st.title("Forecast explorer")
    try:
        settings = load_app_settings()
        cfg = load_config()
    except Exception as exc:  # noqa: BLE001
        show_error(UserFacingError("config", f"Configuration problem: {exc}"))
        return
    final_eval = cfg.data.holdout.mode != "dev"

    # An interrupted run (Stop or any widget change while running) leaves `running` set.
    if state.running:
        state.running = False
        state.stopped = True

    # -- inputs
    sb = st.sidebar
    sb.header("Inputs")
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
    models = [s.key for s in registry.selectable()]
    model = sb.selectbox("Model", models, key="model", format_func=lambda k: registry.get(k).label)
    model_msg = sb.empty()
    target = sb.radio("Target", list(TARGET_LABELS), key="target", format_func=TARGET_LABELS.get)
    horizons = list(settings.allowed_horizons)
    horizon = sb.selectbox("Horizon (trading days)", horizons, key="horizon",
                           index=horizons.index(cfg.experiment.horizon))
    horizon_msg = sb.empty()
    scheme = sb.radio("Evaluation scheme", list(SCHEMES), key="scheme",
                      index=list(SCHEMES).index(settings.default_scheme), format_func=SCHEME_LABELS.get)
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
            sb.caption(f"About {n} folds × 2 models (selected model and naive baseline).")
            if model in settings.slow_models:
                sb.warning(f"{registry.get(model).label} refits once per fold: this run may take a "
                           "minute or more. You can stop it while it runs.")

    if final_eval:
        st.error("The final holdout is unlocked (holdout.mode: final_eval in configs/data.yaml). "
                 "The forecast UI only runs in development mode; run final evaluation outside the app.")
    run_clicked = sb.button("Run", key="run", type="primary", disabled=bool(issues) or final_eval)

    # -- run
    if state.stopped:
        st.warning("Run stopped — no results were saved.")
        state.stopped = False
    if run_clicked:
        state.last_error = None
        if req in state.results:
            state.current = req                       # same selections: no refit (FR-014a)
        else:
            state.running = True
            progress = st.progress(0.0, text="Loading data…")
            st.button("Stop", key="stop")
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
            state.running = False
            progress.empty()

    # -- results
    if state.last_error is not None:
        show_error(state.last_error)
    if state.current is not None:
        if state.current != req:
            st.caption("Results are for the previous selections; press Run to update them.")
        render_result(state.results[state.current])
    elif state.last_error is None:
        st.info("Choose the inputs in the sidebar and press Run.")


main()
