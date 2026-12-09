"""View models shared by every front end (spec 013, contracts/views.md, data-model.md View models).

Turns service results into JSON-ready dicts: KPI cards, tables, chart series, header chips and
notices. Every displayed number carries its raw ``value`` and its display ``text`` (from
``src/app/formatting.py``), so the Streamlit page and the HTTP API show the same digits (FR-019,
FR-020). Framework-free: this module imports neither Streamlit nor Plotly.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any, Callable, Iterable, Literal, Mapping

import numpy as np
import pandas as pd

from src.app import formatting as fmt

Fmt = Callable[[Any], str]
Basis = Literal["net", "gross"]

_STYLER_DEFAULT_PRECISION = 4      # theme.table: df.style.format(precision=4, na_rep="n/a")
NA = "n/a"


# ----------------------------------------------------------------------------- primitives

def clean(value: Any) -> Any:
    """A JSON-safe scalar: NaN/inf → None, NumPy → Python, dates → ISO strings."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return None if pd.isna(value) else value.date().isoformat() if isinstance(value, pd.Timestamp) \
            else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    try:
        return None if pd.isna(value) else str(value)
    except (TypeError, ValueError):
        return str(value)


def deep_clean(obj: Any) -> Any:
    """``clean`` applied through dicts, lists and tuples (report blocks, notes)."""
    if isinstance(obj, Mapping):
        return {str(k): deep_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [deep_clean(v) for v in obj]
    return clean(obj)


def cell(value: Any, formatter: Fmt | None = None, *, signed: bool = False,
         tone: str | None = None) -> dict[str, Any]:
    """Cell: ``{value, text, tone}`` (data-model.md View models: Cell.value, Cell.text, Cell.tone)."""
    text = formatter(value) if formatter is not None else _default_text(value)
    return {"value": clean(value), "text": text, "tone": tone if tone is not None else
            (fmt.tone(value) if signed else None)}


def _default_text(value: Any) -> str:
    """What ``df.style.format(precision=4, na_rep="n/a")`` shows for a value without a formatter."""
    if value is None:
        return NA
    if isinstance(value, (float, np.floating)):
        return NA if not math.isfinite(value) and math.isnan(value) else f"{value:.{_STYLER_DEFAULT_PRECISION}f}"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        if pd.isna(value):
            return NA
    except (TypeError, ValueError):
        pass
    return str(value)


def table(df: pd.DataFrame, *, cols: Mapping[str, Fmt] | None = None, rows: Mapping[str, Fmt] | None = None,
          signed_cols: Iterable[str] = (), signed_rows: Iterable[str] = (), highlight: object | None = None,
          muted: Iterable[object] = ()) -> dict[str, Any]:
    """Table view with the same arguments and display text as ``theme.table`` (Table.columns, Table.rows).

    Row formatters win over column formatters, as in the Styler (they are applied last there).
    """
    cols, rows = dict(cols or {}), dict(rows or {})
    signed_cols, signed_rows = set(signed_cols), set(signed_rows)
    muted = set(muted)
    from src.app.copy import metric_help
    columns = [{"key": str(c), "label": str(c),
                "align": "right" if pd.api.types.is_numeric_dtype(df[c]) else "left",
                "help": metric_help(str(c))} for c in df.columns]
    out_rows = []
    for label, values in df.iterrows():
        is_muted = label in muted
        cells = {}
        for c in df.columns:
            v = values[c]
            f_ = rows.get(label) if label in rows else cols.get(c)
            signed = c in signed_cols or label in signed_rows
            cells[str(c)] = cell(v, f_, signed=signed, tone="muted" if is_muted else None)
        out_rows.append({"key": str(label), "label": str(label), "cells": cells,
                         "highlight": highlight is not None and label == highlight, "muted": is_muted,
                         "help": metric_help(str(label))})
    return {"index_label": str(df.index.name) if df.index.name is not None else None,
            "columns": columns, "rows": out_rows}


def series(key: str, label: str, values: pd.Series, *, kind: str = "line", color_key: str | None = None,
           hidden: bool = False) -> dict[str, Any]:
    """Series (data-model.md View models: Series.kind, Series.points, Series.color_key)."""
    pts = [[pd.Timestamp(i).date().isoformat(), clean(v)] for i, v in values.items()]
    return {"key": key, "label": label, "kind": kind, "points": pts, "color_key": color_key or key,
            "hidden": hidden}


def band(key: str, label: str, lower: pd.Series, upper: pd.Series, *, color_key: str) -> dict[str, Any]:
    pts = [[pd.Timestamp(i).date().isoformat(), clean(lo), clean(hi)]
           for i, lo, hi in zip(lower.index, lower.to_numpy(), upper.to_numpy())]
    return {"key": key, "label": label, "kind": "band", "band": pts, "color_key": color_key, "hidden": False}


def kpi(key: str, label: str, value: dict[str, Any], delta: str | None = None, *, inverse: bool = False,
        help: str | None = None) -> dict[str, Any]:
    """Kpi (data-model.md View models: Kpi.value, Kpi.delta) mirroring ``st.metric``.

    ``direction`` is the arrow (``same`` for "same as …"); ``good`` encodes ``delta_color``:
    an up delta is good unless ``inverse`` (RMSE, MAE); a "same as" delta is neither.
    """
    d = None
    if delta is not None:
        if delta.startswith("same as"):
            d = {"text": delta, "direction": "same", "good": None}
        else:
            up = not delta.lstrip().startswith("-")
            d = {"text": delta, "direction": "up" if up else "down", "good": up != inverse}
    if help is None:
        from src.app.copy import metric_help
        help = metric_help(label)
    return {"key": key, "label": label, "value": value, "delta": d, "help": help}


# ----------------------------------------------------------------------------- headers and notices

def asset_name(ticker: str) -> str:
    from src.data.assets import list_assets
    return {a.ticker: a.name for a in list_assets()}.get(ticker, ticker)


def model_label(key: str) -> str:
    from src.models import registry
    try:
        return registry.get(key).label
    except KeyError:
        return key


def holdout_notice(request, quality) -> str | None:
    """The truncation notice shown when the end date reached the holdout cutoff."""
    if not quality.truncated_by_holdout:
        return None
    return (f"The requested end date {request.end} is on or after the holdout cutoff, so the data were "
            f"cut at {quality.actual_end}, the last trading day before it. The final holdout stays locked "
            "in development mode.")


def header(result) -> dict[str, Any]:
    """Result header: title plus run-detail chips (Streamlit ``run_header``)."""
    from src.app.copy import SCHEME_LABELS, SHOWN_TARGETS
    req, q = result.request, result.quality
    return {"title": f"{asset_name(req.ticker)} · {model_label(req.model)} · {SHOWN_TARGETS[req.target]}",
            "chips": [req.ticker, f"h = {req.horizon}", SCHEME_LABELS[req.scheme],
                      f"{q.actual_start} → {q.actual_end}", f"{q.n_rows:,} rows",
                      f"{len(result.scored.plan.folds)} fold(s)"]}


# ----------------------------------------------------------------------------- inputs

def fold_estimate_text(model: str, n_folds: int | None) -> str | None:
    """Sidebar caption under the inputs (walk-forward only)."""
    from src.models import registry
    if n_folds is None:
        return None
    if registry.is_classifier(model):
        return f"About {n_folds} folds × 1 model (direction classifier)."
    return f"About {n_folds} folds × 2 models (selected model and naive baseline)."


def slow_model_warning(model: str, settings) -> str | None:
    if model not in settings.slow_models:
        return None
    return (f"{model_label(model)} refits once per fold: this run may take a "
            "minute or more. You can stop it while it runs.")


def validation_view(req, settings) -> dict[str, Any]:
    """Offline input checks for the run form (FR-002, FR-003); never downloads data."""
    from src.app import service
    issues = service.validate_request(req, settings=settings)
    folds = None
    if not issues and req.scheme == "walk_forward":
        folds = service.estimate_folds(req, settings=settings)
    return {"issues": [{"field": i.field, "message": i.message} for i in issues],
            "folds": folds,
            "folds_text": fold_estimate_text(req.model, folds),
            "slow_warning": slow_model_warning(req.model, settings) if folds is not None else None}


HOLDOUT_LOCKED = ("The final holdout is unlocked (holdout.mode: final_eval in configs/data.yaml). "
                  "The forecast UI only runs in development mode; run final evaluation outside the app.")


def fixed_backtest_caption() -> str:
    from src.strategy import load_backtest_settings
    fixed = load_backtest_settings()
    return (f"Fixed in configs/backtest.yaml: missing forecast = {fixed.missing_forecast}, "
            f"risk-free rate = {fixed.risk_free_rate:g}.")


# ----------------------------------------------------------------------------- forecast (US1)

FORECAST_KPI_HELP = {
    "rmse": "Root mean squared error on the out-of-sample test rows; lower is better.",
    "mae": "Mean absolute error; lower is better.",
    "dir_acc": "Share of test rows where the forecast got the sign of the move right.",
    "n_test": "Out-of-sample rows scored for both the model and the naive baseline.",
}
METRICS_CAPTION = "Error metrics (same test rows for the model and the naive baseline)"
# what "naive" forecasts on each target (Codex review C4: say the formula, not "tomorrow = today")
NAIVE_LABELS = {"price": "Naive: random walk (last close)", "log_return": "Naive: persistence (last return)"}
FORWARD_TAIL_ROWS = 60


def export_stem(req, suffix: str = "") -> str:
    return f"{req.ticker}_{req.model}_{req.target}_h{req.horizon}_{req.scheme}{suffix}".replace("=", "")


def value_formatter(target: str) -> Fmt:
    """Forecast values: percentages for log returns, prices with two decimals."""
    return (lambda v: fmt.pct(v, 2, signed=True)) if target == "log_return" else fmt.fixed(2)


def forecast_kpis(result) -> list[dict[str, Any]]:
    """RMSE, MAE, directional accuracy and test rows (Streamlit ``forecast_kpis``)."""
    m = result.scored.metrics
    model, naive = m.loc["model"], m.loc["naive"]
    n_test = model.get("n_test", 0)
    return [
        kpi("rmse", "RMSE", cell(model.get("rmse"), fmt.num),
            fmt.ratio_delta(model.get("rmse_ratio"), against="naive"), inverse=True, help=FORECAST_KPI_HELP["rmse"]),
        kpi("mae", "MAE", cell(model.get("mae"), fmt.num),
            fmt.ratio_delta(model.get("mae_ratio"), against="naive"), inverse=True, help=FORECAST_KPI_HELP["mae"]),
        kpi("dir_acc", "Directional accuracy", cell(model.get("dir_acc"), fmt.pct),
            fmt.pp_delta(model.get("dir_acc"), naive.get("dir_acc"), against="naive"),
            help=FORECAST_KPI_HELP["dir_acc"]),
        kpi("n_test", "Test rows", cell(n_test, lambda v: f"{int(v or 0):,}"), help=FORECAST_KPI_HELP["n_test"]),
    ]


def metrics_frame(result) -> pd.DataFrame:
    """The metrics table rows and columns (Streamlit ``metrics_table``)."""
    from src.app.copy import METRIC_LABELS
    m = result.scored.metrics.rename(index={"model": model_label(result.request.model), "naive": "Naive (baseline)"})
    return m[[c for c in METRIC_LABELS if c in m.columns]].rename(columns=METRIC_LABELS)


def metrics_formatters() -> dict[str, Fmt]:
    sig = (lambda v: fmt.num(v, 4))
    return {"RMSE": sig, "MAE": sig, "MAPE (%)": fmt.fixed(2), "Directional accuracy": fmt.pct,
            "RMSE / naive": fmt.fixed(3), "MAE / naive": fmt.fixed(3), "Test rows": fmt.count}


def forecast_chart(result) -> dict[str, Any]:
    from src.app.copy import TARGET_LABELS
    from src.validation.compare import BASELINE_LABEL
    rec, req = result.scored.records, result.request
    out = []
    if {"lower", "upper"} <= set(rec.columns) and rec["upper"].notna().any():
        out.append(band("interval", "Forecast interval", rec["lower"], rec["upper"], color_key=req.model))
    out.append(series("actual", "Actual", rec["y_true"], color_key="actual"))
    out.append(series("forecast", "Forecast", rec["y_pred"], color_key=req.model))
    out.append(series("naive", NAIVE_LABELS[req.target], rec["baseline_pred"], color_key=BASELINE_LABEL))
    return {"target": req.target, "y_format": "pct" if req.target == "log_return" else "price",
            "y_label": TARGET_LABELS[req.target], "series": out}


def forward_view(result) -> dict[str, Any] | None:
    fw, req = result.forward, result.request
    if fw is None:
        return None
    f_ = value_formatter(req.target)
    interval = (f" · 95% interval {f_(fw.lower)} to {f_(fw.upper)}"
                if fw.lower is not None and fw.upper is not None else "")
    tail = result.scored.records["y_true"].tail(FORWARD_TAIL_ROWS)
    marker = pd.Series([fw.y_pred], index=pd.DatetimeIndex([fw.target_date]))
    return {
        "target_date": clean(fw.target_date), "origin_date": clean(fw.origin_date),
        "y_pred": cell(fw.y_pred, f_), "lower": None if fw.lower is None else cell(fw.lower, f_),
        "upper": None if fw.upper is None else cell(fw.upper, f_),
        "text": f"{fw.target_date.date()} (h = {req.horizon} after {fw.origin_date.date()}): {f_(fw.y_pred)}{interval}",
        "fit_text": (f"Model fit on {fw.fit_start.date()} to {fw.fit_end.date()}. As-of forecast from the "
                     f"{fw.origin_date.date()} close: it lies past this run's end date, so it is not part of "
                     "these scores (the locked holdout's actual values are never read here)."),
        "tail": series("tail", f"Actual (last {FORWARD_TAIL_ROWS} rows)", tail, color_key="actual"),
        "marker": series("forward", "Forward forecast", marker, kind="marker", color_key=req.model),
    }


def data_quality_view(quality) -> dict[str, Any]:
    from src.app.report import data_quality
    dq = data_quality(quality)
    summary = (f"Rows used: {dq['n_rows']} ({dq['actual_start']} to {dq['actual_end']}) · "
               f"corrected spikes: {len(dq['corrected'])} · dropped rows: {len(dq['dropped'])} · "
               f"flagged jumps: {len(dq['jumps'])} · price source: corrected (a one-day spike is replaced "
               "only if the next close reverses it, so this check reads one day ahead)")
    as_table = (lambda rows: table(pd.DataFrame(rows)) if rows else None)
    return {"summary_text": summary, "corrected": as_table(dq["corrected"]), "dropped": as_table(dq["dropped"])}


def forecast_view(result) -> dict[str, Any]:
    """ForecastView (contracts/views.md): everything the Forecast page shows for a forecaster."""
    from src.app.copy import HOW_TO_READ
    req = result.request
    label = model_label(req.model)
    return {
        "kind": "forecaster",
        "header": header(result),
        "holdout_notice": holdout_notice(req, result.quality),
        "kpis": forecast_kpis(result),
        "how_to_read": list(HOW_TO_READ["forecast"]),
        "chart": forecast_chart(result),
        "metrics": table(metrics_frame(result), cols=metrics_formatters(), highlight=label),
        "metrics_caption": METRICS_CAPTION,
        "forward": forward_view(result),
        "report": deep_clean(result.report),
        "data_quality": data_quality_view(result.quality),
        "notes": list(result.notes),
        "exports": {"stem": export_stem(req)},
    }


# ----------------------------------------------------------------------------- classifier (US1, spec 010)

CLASSIFIER_INFO = ("This model predicts direction (down / flat / up), not a price or return. "
                   "Trading results for this classifier are in the Backtest tab.")
COLLAPSE_WARNING = ("The classifier predicted (almost) the same class on every test day (collapse); "
                    "its scores say little about direction.")
SCORES_CAPTION = ("Classification scores (same test days for the model and both baselines; "
                  "one-hot baselines have a very large log loss by design)")


def band_text(res) -> str:
    return (f"Flat band = k × σ(train) × √h with k = {res.band_k:g}; per-fold band "
            f"{res.bands.min():.4g} to {res.bands.max():.4g}.")


def classification_kpis(result) -> list[dict[str, Any]]:
    m = result.scored.metrics
    model, majority = m.loc["model"], m.loc["majority"]
    out = [kpi(key, label, cell(model.get(key), fmt.pct),
               fmt.pp_delta(model.get(key), majority.get(key), against="majority"))
           for key, label in [("accuracy", "Accuracy"), ("bal_acc", "Balanced accuracy"), ("macro_f1", "Macro-F1")]]
    out.append(kpi("n_scored", "Scored days", cell(model.get("n_scored", 0), lambda v: f"{int(v or 0):,}"),
                   help="Three classes: chance level is about 33% accuracy."))
    return out


def classification_names(result) -> dict[str, str]:
    return {"model": model_label(result.request.model), "majority": "Majority class (baseline)",
            "persistence": "Same as last h bars (baseline)"}


def classification_frame(result) -> pd.DataFrame:
    from src.app.copy import CLASS_SCORE_LABELS
    return (result.scored.metrics.rename(index=classification_names(result))[list(CLASS_SCORE_LABELS)]
            .rename(columns=CLASS_SCORE_LABELS))


def classification_formatters() -> dict[str, Fmt]:
    pcts = {c: fmt.pct for c in ("Accuracy", "Balanced accuracy", "Macro-F1",
                                 "Directional accuracy (up/down calls)", "Flat calls")}
    return {**pcts, "Log loss": fmt.fixed(3), "Scored days": fmt.count}


def confusion_view(res) -> dict[str, Any]:
    from src.app.copy import CLASS_NAMES
    cm = res.confusion
    counts = [[int(v) for v in row] for row in cm.to_numpy()]
    return {"labels": [CLASS_NAMES.get(int(c), str(c)) for c in cm.columns],
            "row_labels": [CLASS_NAMES.get(int(r), str(r)) for r in cm.index],
            "counts": counts, "max": max((max(r) for r in counts), default=0)}


def classification_view(result) -> dict[str, Any]:
    """ClassificationView (contracts/views.md): scores only, no chart (spec 010 FR-019a)."""
    req, sc = result.request, result.scored
    res = sc.result
    return {
        "kind": "classifier",
        "header": header(result),
        "band_text": band_text(res),
        "holdout_notice": holdout_notice(req, result.quality),
        "info_text": CLASSIFIER_INFO,
        "collapse_warning": COLLAPSE_WARNING if bool(res.aggregate["collapsed"]) else None,
        "kpis": classification_kpis(result),
        "scores": table(classification_frame(result), cols=classification_formatters(),
                        highlight=classification_names(result)["model"]),
        "scores_caption": SCORES_CAPTION,
        "confusion": confusion_view(res),
        "report": deep_clean(result.report),
        "notes": list(result.notes),
        "exports": {"stem": export_stem(req)},
    }


def run_view(result) -> dict[str, Any]:
    return classification_view(result) if result.kind == "classifier" else forecast_view(result)


# ----------------------------------------------------------------------------- backtest (US2, spec 008)

BACKTEST_KPI_HELP = {
    "net_total_return": "Compounded return after transaction costs; B&H = buy-and-hold over the same days.",
    "net_sharpe": ("Mean daily net return over its standard deviation, annualized with the asset's calendar "
                   "(365 days for crypto, 252 otherwise); risk-free rate 0."),
    "max_drawdown": "Largest peak-to-trough fall of the net equity curve.",
    "hit_rate": ("Share of days with a non-zero position whose gross return was positive. A daily figure, "
                 "not a per-trade win rate."),
    "costs": ("Sum of the daily cost returns (per-side cost × traded exposure, as a share of that day's "
              "equity). Not the same as the gap between gross and net total return, which compounds."),
}
PCT_SUMMARY_ROWS = ("Total return", "CAGR", "Annual volatility", "Max drawdown", "Time in market",
                    "Mean |exposure|", "Profitable days", "Cost drag (sum)")
SIGNED_SUMMARY_ROWS = ("Total return", "CAGR", "Sharpe", "Calmar")
COUNT_SUMMARY_ROWS = ("Rebalance days", "Days")
EQUITY_COLUMNS = {"Strategy net": "equity_net", "Strategy gross": "equity_gross", "Buy-and-hold": "bh_equity_net"}


def equity_series(b, prices: pd.DataFrame) -> pd.DataFrame:
    """Equity series with a 1.0 anchor on the price row before the first backtest day (spec 008 FR-003)."""
    led = b.ledger
    pos = prices.index.get_loc(b.description.start)
    anchor = prices.index[pos - 1] if pos > 0 else led.index[0] - pd.Timedelta(days=1)
    body = pd.DataFrame({name: led[col] for name, col in EQUITY_COLUMNS.items()})
    head = pd.DataFrame({name: [1.0] for name in EQUITY_COLUMNS}, index=pd.DatetimeIndex([anchor]))
    return pd.concat([head, body])


def drawdown_series(b, prices: pd.DataFrame) -> pd.DataFrame:
    """Drawdown of the net strategy and buy-and-hold: equity / running peak − 1."""
    eq = equity_series(b, prices)[["Strategy net", "Buy-and-hold"]]
    return eq / eq.cummax() - 1.0


def backtest_kpis(b) -> list[dict[str, Any]]:
    """Net total return, net Sharpe, max drawdown, hit rate and costs (Streamlit ``backtest_kpis``)."""
    s = b.summary
    net, bh = s["strategy_net"], s["buy_hold_net"]
    return [
        kpi("net_total_return", "Net total return", cell(net["total_return"], fmt.signed_pct),
            fmt.pp_delta(net["total_return"], bh["total_return"], against="B&H"), help=BACKTEST_KPI_HELP["net_total_return"]),
        kpi("net_sharpe", "Net Sharpe", cell(net["sharpe"], lambda v: fmt.num(v, 3)),
            fmt.diff_delta(net["sharpe"], bh["sharpe"], against="B&H"), help=BACKTEST_KPI_HELP["net_sharpe"]),
        kpi("max_drawdown", "Max drawdown", cell(-net["max_drawdown"], fmt.pct),
            fmt.pp_delta(-net["max_drawdown"], -bh["max_drawdown"], against="B&H"), help=BACKTEST_KPI_HELP["max_drawdown"]),
        kpi("hit_rate", "Profitable days (gross)", cell(net["hit_rate"], fmt.pct), help=BACKTEST_KPI_HELP["hit_rate"]),
        kpi("costs", "Cost drag (sum)", cell(net["total_cost"], lambda v: fmt.pct(v, 2)), help=BACKTEST_KPI_HELP["costs"]),
    ]


def backtest_verdict(b) -> str:
    """One sentence that leads the Backtest page: the result against buy-and-hold, risk and exposure."""
    s = b.summary
    net, bh = s["strategy_net"], s["buy_hold_net"]
    gap = net["total_return"] - bh["total_return"]
    side = "ahead of" if gap > 0 else "behind"
    return (f"Net of costs the strategy returned {fmt.signed_pct(net['total_return'])} against "
            f"{fmt.signed_pct(bh['total_return'])} for buy-and-hold over the same days, {abs(gap) * 100:.1f} pp "
            f"{side}; max drawdown {fmt.pct(net['max_drawdown'])} vs {fmt.pct(bh['max_drawdown'])}; "
            f"average |exposure| {fmt.pct(net['mean_abs_exposure'])}.")


def execution_text(b) -> str:
    """When the rule decides, fills and earns, and what the costs leave out (Codex review C3, C8)."""
    d = b.description
    fill = ("fills at the next close (t+1), so it first earns the return from t+1 to t+2"
            if d.fill == "close_next" else "fills at the next open (t+1), so it first earns the return from that open")
    sleeves = (f" With h = {d.horizon}, the position is {d.horizon} staggered sleeves of 1/{d.horizon} each."
               if d.horizon > 1 else "")
    return (f"Decides at the close of day t and {fill}.{sleeves} Hypothetical trades on daily Yahoo Finance "
            f"closes: {d.cost_per_side * 1e4:g} bps per side on traded exposure; funding, borrow and market impact "
            "are not modeled.")


def summary_rows() -> dict[str, str]:
    from src.app.backtesting import MEASURE_LABELS
    return {**MEASURE_LABELS, "n_rebalance_days": "Rebalance days", "mean_abs_exposure": "Mean |exposure|",
            "n_days": "Days"}


def summary_frame(b) -> pd.DataFrame:
    from src.app.copy import SUMMARY_COLUMNS
    table_ = b.summary[list(SUMMARY_COLUMNS)].rename(columns=SUMMARY_COLUMNS).rename(index=summary_rows())
    table_.index.name = "Measure"
    return table_


def summary_formatters() -> dict[str, Fmt]:
    return {**{m: fmt.pct for m in PCT_SUMMARY_ROWS}, "Sharpe": fmt.fixed(2), "Calmar": fmt.fixed(2),
            "Turnover": fmt.fixed(1), **{m: fmt.count for m in COUNT_SUMMARY_ROWS}}


def summary_table(b) -> dict[str, Any]:
    """The gross/net performance table (Streamlit ``summary_display``)."""
    return table(summary_frame(b), rows=summary_formatters(), signed_rows=SIGNED_SUMMARY_ROWS)


def settings_line(b) -> str:
    d = b.description
    return (f"{d} | risk-free {d.risk_free_rate:g} | missing-forecast days {d.n_missing_forecast_days}"
            f" · undefined-return days {d.n_undefined_return_days}"
            f" · open-fallback days {d.n_open_fallback_days}")


def backtest_header(result, b, knobs) -> dict[str, Any]:
    from src.app.copy import SCHEME_LABELS, SHOWN_TARGETS, SIGNAL_LABELS
    req, d = result.request, b.description
    return {"title": f"Backtest · {asset_name(req.ticker)} · {model_label(req.model)}",
            "chips": [req.ticker, SHOWN_TARGETS[req.target], f"h = {req.horizon}", SCHEME_LABELS[req.scheme],
                      f"{d.start.date()} → {d.end.date()}", f"{d.n_days} days",
                      SIGNAL_LABELS.get(knobs.signal_mode, knobs.signal_mode),
                      f"cost {knobs.cost_per_side * 100:g}% per side"]}


def backtest_view(result, b, prices: pd.DataFrame, knobs) -> dict[str, Any]:
    """BacktestView (contracts/views.md): the run's own forecasts traded, gross and net (spec 008)."""
    from src.app.copy import HOW_TO_READ, STALE
    from src.strategy.compare import BUY_AND_HOLD
    model = result.request.model
    eq = equity_series(b, prices)
    dd = drawdown_series(b, prices)
    return {
        "header": backtest_header(result, b, knobs),
        "kpis": backtest_kpis(b),
        "how_to_read": list(HOW_TO_READ["backtest"]),
        "equity": [series("net", "Strategy net", eq["Strategy net"], color_key=model),
                   {**series("gross", "Strategy gross", eq["Strategy gross"], color_key=model), "dashed": True},
                   series("buy_hold", "Buy-and-hold", eq["Buy-and-hold"], color_key=BUY_AND_HOLD)],
        "drawdown": [series("net", "Strategy net", dd["Strategy net"], kind="area", color_key=model),
                     series("buy_hold", "Buy-and-hold", dd["Buy-and-hold"], color_key=BUY_AND_HOLD)],
        "exposure": series("exposure", "Exposure", b.ledger["position"], kind="step", color_key=model),
        "summary": summary_table(b),
        "verdict": backtest_verdict(b),
        "execution": execution_text(b),
        "settings_line": settings_line(b),
        "notes": list(b.description.notes),
        "stale_text": STALE,
        "exports": {"stem": export_stem(result.request, "_backtest")},
    }


# ----------------------------------------------------------------------------- compare (US3, spec 008)

LEADERBOARD_PCT = ("Total return", "CAGR", "Annual volatility", "Max drawdown", "Time in market",
                   "Profitable days", "Cost drag (sum)")


def compare_kpis(lb) -> list[dict[str, Any]]:
    """Best net Sharpe, its net total return vs buy-and-hold, and buy-and-hold's Sharpe."""
    from src.app.backtesting import display_label
    from src.strategy.compare import BUY_AND_HOLD
    t = lb.table
    models = t.drop(index=[k for k in (BUY_AND_HOLD,) if k in t.index])
    sharpe = models["sharpe_net"].dropna()
    out: list[dict[str, Any]] = []
    if not sharpe.empty:
        best = sharpe.idxmax()
        bh_sharpe = t.loc[BUY_AND_HOLD, "sharpe_net"] if BUY_AND_HOLD in t.index else None
        out.append(kpi("best_sharpe", f"Best net Sharpe · {display_label(best)}",
                       cell(sharpe[best], lambda v: fmt.num(v, 3)), fmt.diff_delta(sharpe[best], bh_sharpe, against="B&H"),
                       help="Highest Sharpe ratio after costs among the compared models and the naive baseline, "
                            "and its gap to buy-and-hold over the same days."))
        bh_ret = t.loc[BUY_AND_HOLD, "total_return_net"] if BUY_AND_HOLD in t.index else None
        out.append(kpi("best_return", "Its net total return", cell(models.loc[best, "total_return_net"], fmt.signed_pct),
                       fmt.pp_delta(models.loc[best, "total_return_net"], bh_ret, against="B&H"),
                       help="Net total return of the best-Sharpe model; B&H = buy-and-hold."))
    if BUY_AND_HOLD in t.index:
        out.append(kpi("bh_sharpe", "Buy-and-hold net Sharpe", cell(t.loc[BUY_AND_HOLD, "sharpe_net"], lambda v: fmt.num(v, 3)),
                       help="The passive benchmark over the same days."))
    return out


def leaderboard_formatters(basis: str) -> tuple[dict[str, Fmt], list[str]]:
    cols = {**{f"{m} ({basis})": fmt.pct for m in LEADERBOARD_PCT},
            **{f"{m} ({basis})": fmt.fixed(2) for m in ("Sharpe", "Calmar")},
            f"Turnover ({basis})": fmt.fixed(1), "RMSE": (lambda v: fmt.num(v, 4)), "MAE": (lambda v: fmt.num(v, 4)),
            "MAPE (%)": fmt.fixed(2), "Directional accuracy": fmt.pct, "RMSE / naive": fmt.fixed(3),
            "Balanced accuracy": fmt.pct, "Log loss": fmt.fixed(3), "Flat calls": fmt.pct}
    signed = [f"{m} ({basis})" for m in ("Total return", "CAGR", "Sharpe")]
    return cols, signed


def leaderboard_best(lb, basis: str) -> str | None:
    """Display label of the highlighted row: best Sharpe on ``basis``, buy-and-hold excluded."""
    from src.app.backtesting import display_label, measure_view
    from src.strategy.compare import BUY_AND_HOLD
    view = measure_view(lb, basis)
    sharpe = view[f"Sharpe ({basis})"].drop(index=[display_label(BUY_AND_HOLD)], errors="ignore")
    return sharpe.astype(float).idxmax() if sharpe.notna().any() else None


def leaderboard_table(lb, basis: str) -> dict[str, Any]:
    from src.app.backtesting import display_label, measure_view
    from src.strategy.compare import BUY_AND_HOLD
    from src.validation.compare import BASELINE_LABEL
    cols, signed = leaderboard_formatters(basis)
    t = table(measure_view(lb, basis), cols=cols, highlight=leaderboard_best(lb, basis), signed_cols=signed,
              muted=[display_label(BUY_AND_HOLD), display_label(BASELINE_LABEL)])
    for row, key in zip(t["rows"], lb.table.index):         # keep the registry key for colour and notes
        row["entity"] = str(key)
    return t


def sharpe_ranking(lb, basis: str) -> list[dict[str, Any]]:
    """Every row ranked by Sharpe, best first (Streamlit ``sharpe_chart``)."""
    from src.app.backtesting import display_label
    from src.strategy.compare import BUY_AND_HOLD
    from src.validation.compare import BASELINE_LABEL
    s = lb.table[f"sharpe_{basis}"].dropna().sort_values(ascending=False, kind="stable")
    return [{"key": str(k), "label": display_label(k), "value": cell(v, lambda x: f"{float(x):.2f}", signed=True),
             "reference": k in (BUY_AND_HOLD, BASELINE_LABEL)} for k, v in s.items()]


def overlay_series(lb, prices: pd.DataFrame) -> list[dict[str, Any]]:
    """Net equity per row plus buy-and-hold over the common period (Streamlit ``overlay_chart``)."""
    from src.app.backtesting import display_label
    from src.strategy.compare import BUY_AND_HOLD
    out = []
    for label, res in lb.backtests.results.items():
        out.append(series(str(label), display_label(label), equity_series(res, prices)["Strategy net"], color_key=str(label)))
    first = next(iter(lb.backtests.results.values()))
    out.append(series(BUY_AND_HOLD, "Buy-and-hold", equity_series(first, prices)["Buy-and-hold"], color_key=BUY_AND_HOLD))
    return out


def leaderboard_caption(lb, basis: str) -> str:
    d = lb.description
    return (f"Showing {'net' if basis == 'net' else 'gross'} figures · sorted by net Sharpe "
            "(click a column to sort) · cost "
            f"{d['cost_per_side'] * 100:g}% per side · {d['signal_mode']} · fill {d['fill']}")


def leaderboard_header(lb) -> dict[str, Any]:
    from src.app.copy import SCHEME_LABELS, SHOWN_TARGETS
    r, d = lb.request, lb.description
    start, end, n = lb.period
    return {"title": f"Leaderboard · {r.ticker} · {SHOWN_TARGETS[r.target]} · h = {r.horizon} · {SCHEME_LABELS[r.scheme]}",
            "chips": [f"evaluation: {d['evaluation']}", "out of sample, never the holdout",
                      f"{start.date()} → {end.date()}", f"{n} days"]}


def leaderboard_view(run, lb, prices: pd.DataFrame, basis: str) -> dict[str, Any]:
    """LeaderboardView (contracts/views.md): one shared plan, same rule and costs for every row."""
    from src.app.copy import HOW_TO_READ
    if basis not in ("net", "gross"):
        raise ValueError(f"basis must be 'net' or 'gross', got {basis!r}")
    return {
        "header": leaderboard_header(lb),
        "kpis": compare_kpis(lb),
        "how_to_read": list(HOW_TO_READ["compare"]),
        "basis": basis,
        "caption": leaderboard_caption(lb, basis),
        "sharpe": sharpe_ranking(lb, basis),
        "table": leaderboard_table(lb, basis),
        "overlay": overlay_series(lb, prices),
        "failed": [{"key": m, "label": model_label(m), "message": msg} for m, msg in lb.failed.items()],
        "reused": [model_label(m) for m in run.reused],
        "notes": list(run.notes),
        "exports": {"stem": f"{lb.request.ticker}_compare_{lb.request.target}_h{lb.request.horizon}_{lb.request.scheme}".replace("=", "")},
    }


def compare_estimate_view(creq, settings, runs) -> dict[str, Any]:
    """Fits, reused runs and the slow-model warning before a comparison runs (spec 008 FR-016)."""
    from src.app import backtesting as bt
    issues = bt.validate_comparison(creq, settings=settings)
    est = bt.estimate_comparison(creq, settings=settings, runs=runs)
    text = None
    if not issues and est.n_fits is not None:
        text = (f"About {est.n_fits} fits ({len(creq.models) - len(est.reused)} models × "
                f"{est.n_folds} folds + naive); {len(est.reused)} reused from finished runs.")
    slow = None
    if not issues and est.slow and creq.scheme == "walk_forward":
        slow = (", ".join(model_label(m) for m in est.slow) + " refit once per fold: "
                "this comparison may take several minutes. You can stop it while it runs.")
    return {"issues": [{"field": i.field, "message": i.message} for i in issues], "n_fits": est.n_fits,
            "reused": list(est.reused), "slow": list(est.slow), "text": text, "slow_warning": slow}


# ----------------------------------------------------------------------------- models (spec 014)

def models_view() -> list[dict[str, Any]]:
    """Selectable models with their note and the settings they run with (``configs/models/*.yaml``)."""
    from src.app.copy import MODEL_NOTES
    from src.models import registry
    out = []
    for spec in registry.selectable():
        config = registry.model_config(spec.key)
        out.append({"key": spec.key, "label": spec.label, "kind": spec.kind, "note": MODEL_NOTES.get(spec.key),
                    "settings": [{"key": str(k), "value": clean(v) if not isinstance(v, (list, tuple, dict)) else deep_clean(v)}
                                 for k, v in config.items()],
                    "config_file": f"configs/models/{spec.key}.yaml"})
    return out
