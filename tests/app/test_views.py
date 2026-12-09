"""View layer (spec 013, contracts/views.md): framework-free, JSON-safe, same text as the Streamlit page."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.app import formatting as f
from src.app import theme as th
from src.app import views

ROOT = Path(__file__).resolve().parents[2]


def styler_text(sty, df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Display text of every cell of a pandas Styler (what st.dataframe shows)."""
    sty._compute()
    out = {}
    for i, row in enumerate(df.index):
        for j, col in enumerate(df.columns):
            out[(str(row), str(col))] = sty._display_funcs[(i, j)](df.iat[i, j])
    return out


def view_text(table: dict) -> dict[tuple[str, str], str]:
    return {(r["key"], c): cell["text"] for r in table["rows"] for c, cell in r["cells"].items()}


def assert_json_safe(obj) -> None:
    json.dumps(obj, allow_nan=False)


# ----------------------------------------------------------------------------- core

def test_views_import_no_ui_framework():
    code = ("import sys, src.app.views; bad = [m for m in ('streamlit', 'plotly') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("value,expected", [
    (np.float64(0.25), 0.25), (np.int64(3), 3), (float("nan"), None), (np.inf, None), (None, None),
    (pd.Timestamp("2026-01-02"), "2026-01-02"), ("text", "text"),
])
def test_cell_cleans_values(value, expected):
    c = views.cell(value, f.num)
    assert c["value"] == expected
    assert c["text"] == f.num(value) if not isinstance(value, (str, pd.Timestamp)) else True
    assert_json_safe(c)


def test_cell_tone():
    assert views.cell(0.1, f.pct, signed=True)["tone"] == "pos"
    assert views.cell(-0.1, f.pct, signed=True)["tone"] == "neg"
    assert views.cell(0.1, f.pct)["tone"] is None


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"Total return": [0.1234, -0.05, np.nan], "Sharpe": [1.234, -0.2, 0.5], "Days": [100, 200, 300],
         "Note": ["a", "", "c"]},
        index=pd.Index(["GARCH", "Kalman", "Buy-and-hold"], name="Model"))


def test_table_matches_theme_table(frame):
    kw = dict(cols={"Total return": th.pct, "Sharpe": th.fixed(2), "Days": th.count},
              signed_cols=["Total return", "Sharpe"], highlight="GARCH", muted=["Buy-and-hold"])
    t = views.table(frame, **kw)
    assert view_text(t) == styler_text(th.table(frame, **kw), frame)
    assert [c["key"] for c in t["columns"]] == list(frame.columns)
    assert t["index_label"] == "Model"
    rows = {r["key"]: r for r in t["rows"]}
    assert rows["GARCH"]["highlight"] and not rows["Kalman"]["highlight"]
    assert rows["Buy-and-hold"]["muted"]
    assert rows["GARCH"]["cells"]["Total return"]["tone"] == "pos"
    assert rows["Kalman"]["cells"]["Sharpe"]["tone"] == "neg"
    assert rows["Buy-and-hold"]["cells"]["Sharpe"]["tone"] == "muted"
    assert rows["Buy-and-hold"]["cells"]["Total return"]["value"] is None
    assert_json_safe(t)


def test_table_row_formatters(frame):
    t_frame = frame[["Total return", "Sharpe"]].T
    kw = dict(rows={"Total return": th.pct, "Sharpe": th.fixed(2)}, signed_rows=["Total return"])
    t = views.table(t_frame, **kw)
    assert view_text(t) == styler_text(th.table(t_frame, **kw), t_frame)
    assert t["rows"][0]["cells"]["Kalman"]["tone"] == "neg"


def test_table_default_format_matches_styler(frame):
    assert view_text(views.table(frame)) == styler_text(th.table(frame), frame)


def test_table_numeric_columns_align_right(frame):
    align = {c["key"]: c["align"] for c in views.table(frame)["columns"]}
    assert align == {"Total return": "right", "Sharpe": "right", "Days": "right", "Note": "left"}


# ----------------------------------------------------------------------------- forecast parity (US1)

from datetime import date  # noqa: E402

from src.app import service  # noqa: E402
from src.app.copy import CLASS_NAMES  # noqa: E402
from tests.app.conftest import TINY, make_request  # noqa: E402

SCENARIOS = {
    "forecaster_walk_forward": dict(model="garch", scheme="walk_forward", start=date(2023, 6, 1)),
    "forecaster_quick_split": dict(model="kalman", target="price", scheme="quick_split"),
    "classifier": dict(model="rnn_dir", scheme="quick_split"),
}


@pytest.fixture(scope="module")
def runs():
    from tests.conftest import FakeFetcher
    f = FakeFetcher(use_fixtures=False)
    return {name: service.run(make_request(**kw), fetcher=f, model_overrides=TINY) for name, kw in SCENARIOS.items()}


def test_forecast_view_metrics_match_streamlit_formatting(runs):
    for name in ("forecaster_walk_forward", "forecaster_quick_split"):
        r = runs[name]
        v = views.forecast_view(r)
        frame = views.metrics_frame(r)
        sty = th.table(frame, cols=views.metrics_formatters(), highlight=views.model_label(r.request.model))
        assert view_text(v["metrics"]) == styler_text(sty, frame)
        assert [row["highlight"] for row in v["metrics"]["rows"]] == [True, False]
        assert_json_safe(v)


def test_forecast_kpis_match_the_old_st_metric_arguments(runs):
    r = runs["forecaster_walk_forward"]
    m = r.scored.metrics
    model, naive = m.loc["model"], m.loc["naive"]
    k = {x["key"]: x for x in views.forecast_kpis(r)}
    assert k["rmse"]["value"]["text"] == th.num(model["rmse"])
    assert k["rmse"]["delta"]["text"] == th.ratio_delta(model["rmse_ratio"], against="naive")
    assert k["rmse"]["delta"]["good"] == (model["rmse_ratio"] < 1)          # inverse metric
    assert k["mae"]["delta"]["text"] == th.ratio_delta(model["mae_ratio"], against="naive")
    assert k["dir_acc"]["value"]["text"] == th.pct(model["dir_acc"])
    assert k["dir_acc"]["delta"]["text"] == th.pp_delta(model["dir_acc"], naive["dir_acc"], against="naive")
    assert k["n_test"]["value"]["text"] == f"{int(model['n_test']):,}"


def test_forecast_chart_and_forward(runs):
    r = runs["forecaster_walk_forward"]
    v = views.forecast_view(r)
    keys = [s["key"] for s in v["chart"]["series"]]
    assert keys[-3:] == ["actual", "forecast", "naive"]
    assert "interval" in keys                                    # GARCH has sigma and intervals
    forecast = next(s for s in v["chart"]["series"] if s["key"] == "forecast")
    assert forecast["color_key"] == "garch" and len(forecast["points"]) == len(r.scored.records)
    naive = next(s for s in v["chart"]["series"] if s["key"] == "naive")
    assert naive["hidden"] is False and naive["label"] == "Naive: persistence (last return)"
    assert v["chart"]["y_format"] == "pct"
    fw = v["forward"]
    assert fw["y_pred"]["text"] == th.pct(r.forward.y_pred, 2, signed=True)
    assert fw["text"].startswith(f"{r.forward.target_date.date()} (h = 1 after {r.forward.origin_date.date()})")
    assert len(fw["tail"]["points"]) == 60 and fw["marker"]["points"][0][1] == pytest.approx(r.forward.y_pred)
    price = views.forecast_view(runs["forecaster_quick_split"])
    assert price["chart"]["y_format"] == "price"
    assert price["chart"]["series"][-1]["label"] == "Naive: random walk (last close)"
    assert price["forward"]["y_pred"]["text"] == th.fixed(2)(runs["forecaster_quick_split"].forward.y_pred)


def test_forecast_view_header_quality_and_exports(runs):
    r = runs["forecaster_quick_split"]
    v = views.forecast_view(r)
    assert v["header"]["title"] == "Bitcoin · Kalman Filter · Price"
    assert v["header"]["chips"][:3] == ["BTC-USD", "h = 1", "Quick (single split)"]
    assert v["data_quality"]["summary_text"].startswith(f"Rows used: {r.quality.n_rows} (")
    assert v["exports"]["stem"] == "BTC-USD_kalman_price_h1_quick_split"
    assert v["holdout_notice"] is None


def test_classification_view(runs):
    r = runs["classifier"]
    v = views.classification_view(r)
    assert v["kind"] == "classifier" and "chart" not in v and "forward" not in v
    res = r.scored.result
    assert v["confusion"]["counts"] == res.confusion.to_numpy().astype(int).tolist()
    assert v["confusion"]["labels"] == [CLASS_NAMES[int(c)] for c in res.confusion.columns]
    assert v["band_text"].startswith(f"Flat band = k × σ(train) × √h with k = {res.band_k:g}")
    frame = views.classification_frame(r)
    sty = th.table(frame, cols=views.classification_formatters(), highlight=views.model_label("rnn_dir"))
    assert view_text(v["scores"]) == styler_text(sty, frame)
    m = r.scored.metrics
    acc = next(k for k in v["kpis"] if k["key"] == "accuracy")
    assert acc["value"]["text"] == th.pct(m.loc["model", "accuracy"])
    assert acc["delta"] is None or acc["delta"]["text"] == th.pp_delta(
        m.loc["model", "accuracy"], m.loc["majority", "accuracy"], against="majority")
    assert (v["collapse_warning"] is not None) == bool(res.aggregate["collapsed"])
    assert_json_safe(v)
    assert views.run_view(r)["kind"] == "classifier"


# ----------------------------------------------------------------------------- backtest parity (US2)

from src.app import backtesting as bt_app  # noqa: E402


@pytest.fixture(scope="module")
def backtests(runs):
    from tests.conftest import FakeFetcher
    out = {}
    for name in ("forecaster_walk_forward", "classifier"):
        r = runs[name]
        prices, _ = service.load_data(r.request, fetcher=FakeFetcher(use_fixtures=False))
        out[name] = (r, bt_app.backtest_run(r, prices, bt_app.default_knobs()), prices)
    return out


def test_equity_and_drawdown_series(backtests):
    r, b, prices = backtests["forecaster_walk_forward"]
    eq = views.equity_series(b, prices)
    assert eq.iloc[0].tolist() == [1.0, 1.0, 1.0]                       # anchored at 1 (spec 008 FR-003)
    assert eq.index[0] < b.ledger.index[0]
    assert (eq["Strategy net"].iloc[1:].to_numpy() == b.ledger["equity_net"].to_numpy()).all()
    dd = views.drawdown_series(b, prices)
    ref = eq[["Strategy net", "Buy-and-hold"]]
    assert dd.equals(ref / ref.cummax() - 1.0) and (dd <= 0).all().all()


def test_backtest_kpis_match_the_old_st_metric_arguments(backtests):
    _, b, _ = backtests["forecaster_walk_forward"]
    s = b.summary
    net, bh = s["strategy_net"], s["buy_hold_net"]
    k = {x["key"]: x for x in views.backtest_kpis(b)}
    assert k["net_total_return"]["value"]["text"] == th.pct(net["total_return"], signed=True)
    assert k["net_total_return"]["delta"]["text"] == th.pp_delta(net["total_return"], bh["total_return"], against="B&H")
    assert k["net_sharpe"]["value"]["text"] == th.num(net["sharpe"], 3)
    assert k["net_sharpe"]["delta"]["text"] == th.diff_delta(net["sharpe"], bh["sharpe"], against="B&H")
    assert k["max_drawdown"]["value"]["text"] == th.pct(-net["max_drawdown"])
    assert k["hit_rate"]["value"]["text"] == th.pct(net["hit_rate"])
    assert k["costs"]["value"]["text"] == th.pct(net["total_cost"], 2)


def test_summary_table_matches_streamlit(backtests):
    _, b, _ = backtests["forecaster_walk_forward"]
    frame = views.summary_frame(b)
    sty = th.table(frame, rows=views.summary_formatters(), signed_rows=views.SIGNED_SUMMARY_ROWS)
    t = views.summary_table(b)
    assert view_text(t) == styler_text(sty, frame)
    assert [c["label"] for c in t["columns"]] == ["Strategy net", "Strategy gross", "Buy-and-hold net", "Buy-and-hold gross"]


def test_backtest_view(backtests):
    for r, b, prices in backtests.values():
        knobs = bt_app.default_knobs()
        v = views.backtest_view(r, b, prices, knobs)
        assert [s["key"] for s in v["equity"]] == ["net", "gross", "buy_hold"]
        assert v["equity"][1]["dashed"] is True
        assert v["drawdown"][0]["kind"] == "area" and v["exposure"]["kind"] == "step"
        assert len(v["exposure"]["points"]) == len(b.ledger)
        assert v["settings_line"] == views.settings_line(b) and v["settings_line"].startswith(str(b.description))
        assert v["header"]["chips"][-1] == f"cost {knobs.cost_per_side * 100:g}% per side"
        net, bh = b.summary["strategy_net"], b.summary["buy_hold_net"]
        side = "ahead of" if net["total_return"] > bh["total_return"] else "behind"
        assert v["verdict"].startswith(f"Net of costs the strategy returned {th.signed_pct(net['total_return'])}")
        assert f" pp {side};" in v["verdict"]
        assert v["execution"].startswith("Decides at the close of day t and fills at the next")
        assert_json_safe(v)


# ----------------------------------------------------------------------------- leaderboard parity (US3)

from src.app.backtesting import ComparisonRequest, display_label, leaderboard, measure_view, run_comparison  # noqa: E402


@pytest.fixture(scope="module")
def comparison():
    from tests.conftest import FakeFetcher
    creq = ComparisonRequest("BTC-USD", date(2024, 6, 1), date(2026, 5, 31), "log_return", 1, "quick_split",
                             ("garch", "kalman"))
    prices, _ = service.load_data(make_request(), fetcher=FakeFetcher(use_fixtures=False))
    run = run_comparison(creq, prices, model_overrides=TINY)
    return run, leaderboard(run, prices, bt_app.default_knobs()), prices


@pytest.mark.parametrize("basis", ["net", "gross"])
def test_leaderboard_table_matches_streamlit(comparison, basis):
    _, lb, _ = comparison
    view = measure_view(lb, basis)
    cols, signed = views.leaderboard_formatters(basis)
    best = views.leaderboard_best(lb, basis)
    sty = th.table(view, cols=cols, highlight=best, signed_cols=signed,
                   muted=[display_label(th.BUY_HOLD_KEY), display_label(th.NAIVE_KEY)])
    t = views.leaderboard_table(lb, basis)
    assert view_text(t) == styler_text(sty, view)
    assert [r["label"] for r in t["rows"] if r["highlight"]] == [best]
    assert [r["entity"] for r in t["rows"]] == [str(k) for k in lb.table.index]
    sharpe = view[f"Sharpe ({basis})"].drop(index=[display_label(th.BUY_HOLD_KEY)], errors="ignore")
    assert best == sharpe.astype(float).idxmax()


def test_sharpe_ranking_and_overlay(comparison):
    run, lb, prices = comparison
    ranking = views.sharpe_ranking(lb, "net")
    values = [r["value"]["value"] for r in ranking]
    assert values == sorted(values, reverse=True)
    assert all(r["value"]["text"] == f"{r['value']['value']:.2f}" for r in ranking)
    assert {r["key"] for r in ranking if r["reference"]} <= {th.BUY_HOLD_KEY, th.NAIVE_KEY}
    overlay = views.overlay_series(lb, prices)
    assert [s["key"] for s in overlay][-1] == th.BUY_HOLD_KEY
    assert {s["key"] for s in overlay[:-1]} == {str(k) for k in lb.backtests.results}
    assert all(s["points"][0][1] == 1.0 for s in overlay)


def test_compare_kpis_and_view(comparison):
    run, lb, prices = comparison
    t = lb.table
    models = t.drop(index=[th.BUY_HOLD_KEY])
    best = models["sharpe_net"].dropna().idxmax()
    k = views.compare_kpis(lb)
    assert k[0]["label"] == f"Best net Sharpe · {display_label(best)}"
    assert k[0]["value"]["text"] == th.num(models.loc[best, "sharpe_net"], 3)
    assert k[0]["delta"]["text"] == th.diff_delta(models.loc[best, "sharpe_net"], t.loc[th.BUY_HOLD_KEY, "sharpe_net"],
                                                   against="B&H")
    assert k[1]["delta"]["text"] == th.pp_delta(models.loc[best, "total_return_net"],
                                                 t.loc[th.BUY_HOLD_KEY, "total_return_net"], against="B&H")
    v = views.leaderboard_view(run, lb, prices, "gross")
    assert v["basis"] == "gross" and v["caption"].startswith("Showing gross figures")
    assert_json_safe(v)
    with pytest.raises(ValueError):
        views.leaderboard_view(run, lb, prices, "both")


def test_table_and_kpi_carry_measure_definitions():
    import pandas as pd
    from src.app import copy, views
    t = views.table(pd.DataFrame({"Sharpe": [1.0]}, index=pd.Index(["Max drawdown"], name="Measure")))
    assert t["columns"][0]["help"] == copy.METRIC_HELP["Sharpe"]
    assert t["rows"][0]["help"] == copy.METRIC_HELP["Max drawdown"]
    assert views.kpi("calmar", "Calmar", views.cell(1.0))["help"] == copy.METRIC_HELP["Calmar"]
    assert views.kpi("x", "Calmar", views.cell(1.0), help="own")["help"] == "own"
