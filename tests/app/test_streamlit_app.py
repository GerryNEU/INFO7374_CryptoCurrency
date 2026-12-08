"""Page smoke tests with Streamlit's headless AppTest (spec 006, contracts/ui.md)."""

from __future__ import annotations

from datetime import date

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.app import service
from src.app.settings import default_dates, load_app_settings
from src.models.kalman import KalmanForecaster
from tests.app.conftest import TINY
from tests.conftest import ROOT, FakeFetcher

PAGE = str(ROOT / "src" / "app" / "streamlit_app.py")


@pytest.fixture
def fetcher(monkeypatch) -> FakeFetcher:
    f = FakeFetcher(use_fixtures=False)
    monkeypatch.setattr(service, "get_fetcher", lambda: f)
    monkeypatch.setattr(service, "MODEL_OVERRIDES", TINY)
    st.cache_data.clear()
    yield f
    st.cache_data.clear()


def _page(**inputs) -> AppTest:
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    for key, value in inputs.items():
        widget = at.sidebar.date_input(key=key) if key in ("start", "end") else None
        if widget is None:
            for kind in ("selectbox", "radio", "segmented_control"):
                try:
                    widget = getattr(at.sidebar, kind)(key=key)
                    break
                except KeyError:
                    continue
        widget.set_value(value)
    at.run()
    return at


def _forecast(at: AppTest):
    """The Forecast tab (008 moved the 006 view into the first tab)."""
    return at.tabs[0]


def _run(at: AppTest) -> AppTest:
    at.sidebar.button(key="run").click().run()
    assert not at.exception, at.exception
    return at


SHORT = {"start": date(2024, 6, 1), "model": "kalman", "scheme": "quick_split"}


def test_page_offers_the_crypto_assets_only(fetcher):
    at = _page()
    asset = at.sidebar.selectbox(key="asset")
    assert len(asset.options) == 5
    assert "Ethereum (ETH-USD)" in asset.options
    assert not any("=X" in o or "=F" in o for o in asset.options)   # FX / futures are out of scope
    assert asset.value == "BTC-USD"
    d_start, d_end = default_dates(load_app_settings())
    assert at.sidebar.date_input(key="start").value == d_start
    assert at.sidebar.date_input(key="end").value == d_end
    assert not at.sidebar.button(key="run").disabled
    assert fetcher.calls == []                       # nothing downloaded before Run (FR-008/FR-009)


def test_invalid_dates_disable_run(fetcher):
    at = _page(start=date(2026, 5, 1), end=date(2026, 4, 1))
    assert at.sidebar.button(key="run").disabled
    assert any("start date must be before the end date" in e.value for e in at.sidebar.error)
    assert fetcher.calls == []


def test_run_shows_chart_metrics_and_forward_box(fetcher):
    at = _run(_page(**SHORT))
    charts = _forecast(at).get("plotly_chart")
    assert len(charts) == 2                          # scored chart + forward chart
    assert len(at.dataframe) >= 1
    assert any("Forecast past the end date (unscored)" in m.value for m in at.markdown)
    assert not at.error
    # contracts/ui.md: Stop is shown only while running; KPI cards sit above the chart
    assert "stop" not in [b.key for b in at.button]
    assert [m.label for m in _forecast(at).metric] == ["RMSE", "MAE", "Directional accuracy", "Test rows"]


def test_backtest_and_compare_tabs_show_kpis_and_no_leftover_stop(fetcher):
    at = _run(_page(**SHORT))
    labels = [m.label for m in at.tabs[1].metric]
    assert labels == ["Net total return", "Net Sharpe", "Max drawdown", "Profitable days (gross)", "Cost drag (sum)"]
    at.tabs[2].multiselect(key="cmp_models").set_value(["garch", "kalman"]).run()
    at.tabs[2].button(key="cmp_run").click().run()
    assert not at.exception, at.exception
    assert "cmp_stop" not in [b.key for b in at.button]
    assert any(m.label.startswith("Best net Sharpe") for m in at.tabs[2].metric)


def test_identical_run_reuses_result_and_target_change_does_not_download(fetcher, monkeypatch):
    calls = []
    original = service.run_scored

    def spy(*a, **k):
        calls.append(1)
        return original(*a, **k)
    monkeypatch.setattr(service, "run_scored", spy)

    at = _run(_page(**SHORT))
    n_fetch = len(fetcher.calls)
    assert len(calls) == 1 and n_fetch >= 1
    _run(at)                                         # identical: served from session (FR-014a)
    assert len(calls) == 1
    at.sidebar.segmented_control(key="target").set_value("price").run()
    _run(at)                                         # new target: refit, no new download (SC-003)
    assert len(calls) == 2 and len(fetcher.calls) == n_fetch
    at.sidebar.selectbox(key="model").set_value("garch").run()
    _run(at)                                         # new model: refit, no new download
    assert len(calls) == 3 and len(fetcher.calls) == n_fetch


def test_changing_inputs_does_not_fit_and_keeps_result(fetcher, monkeypatch):
    at = _run(_page(**SHORT))
    calls = []
    monkeypatch.setattr(service, "run_scored", lambda *a, **k: calls.append(1))
    at.sidebar.selectbox(key="model").set_value("garch").run()
    assert calls == []                               # nothing fitted until Run (FR-009)
    assert len(_forecast(at).get("plotly_chart")) == 2   # previous result still shown
    assert any("previous selections" in c.value for c in at.caption)


def test_fit_failure_shows_plain_error_and_keeps_previous_result(fetcher, monkeypatch):
    at = _run(_page(**SHORT))

    def boom(self, train_df):
        raise RuntimeError("optimizer exploded")
    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    at.sidebar.segmented_control(key="target").set_value("price").run()
    _run(at)
    assert at.error and at.error[0].value.startswith("fit:")
    assert "Traceback" not in at.error[0].value
    assert not at.exception
    assert len(_forecast(at).get("plotly_chart")) == 2   # previous good result stays visible


def test_walk_forward_slow_model_warning(fetcher):
    at = _page(model="lstm", scheme="walk_forward")
    assert any("folds" in c.value for c in at.sidebar.caption)
    assert any("minute or more" in w.value for w in at.sidebar.warning)


def test_final_eval_mode_blocks_run(fetcher, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    at = _page()
    assert at.sidebar.button(key="run").disabled
    assert any("final holdout is unlocked" in e.value for e in at.error)
    assert fetcher.calls == []


# ----------------------------------------------------------------------------- US2 report + downloads

def test_report_expander_downloads_and_ratio_columns(fetcher):
    at = _run(_page(**SHORT))
    labels = [e.label for e in at.expander]
    assert "Report" in labels
    buttons = _forecast(at).get("download_button")
    assert len(buttons) == 2
    cols = at.dataframe[0].value.columns
    assert "RMSE / naive" in cols and "MAE / naive" in cols
    assert list(at.dataframe[0].value.index) == ["Kalman Filter", "Naive (baseline)"]


# ----------------------------------------------------------------------------- US3 data quality

def test_truncation_notice_quality_panel_and_notes(monkeypatch):
    import warnings

    import pandas as pd

    from src.models.kalman import KalmanConvergenceWarning

    base = FakeFetcher(use_fixtures=False)._frame("BTC-USD").copy()
    c = base.columns.get_loc("close")
    i = base.index.get_loc(pd.Timestamp("2025-03-10"))
    base.iloc[i, c] *= 3.0
    base.iloc[i + 1, c] = base.iloc[i - 1, c]
    f = FakeFetcher(frames={"BTC-USD": base}, use_fixtures=False)
    monkeypatch.setattr(service, "get_fetcher", lambda: f)
    monkeypatch.setattr(service, "MODEL_OVERRIDES", TINY)
    original = KalmanForecaster.fit

    def warn_then_fit(self, train_df):
        warnings.warn("Kalman MLE did not converge (test)", KalmanConvergenceWarning)
        return original(self, train_df)
    monkeypatch.setattr(KalmanForecaster, "fit", warn_then_fit)
    st.cache_data.clear()
    try:
        at = _run(_page(**SHORT, end=date(2026, 8, 31)))
    finally:
        st.cache_data.clear()
    assert any("cut at 2026-05-31" in i.value for i in at.info)
    assert "Data quality" in [e.label for e in at.expander]
    corrected = [d.value for d in at.dataframe if "rule" in d.value.columns]
    assert corrected and "spike_reversal" in set(corrected[0]["rule"])
    assert any("did not converge" in m.value for m in at.markdown)
    # SC-006: data stop before the cutoff; only the unscored forward target date may lie after it
    assert any("to 2026-05-31" in c.value for c in at.caption)
    assert any(m.value.startswith("2026-06-01 (h = 1 after 2026-05-31)") for m in at.markdown)


# ----------------------------------------------------------------------------- 008 helpers

def _keys(block, kind: str) -> list[str]:
    return [e.key for e in block.get(kind)]


def _backtest(at: AppTest):
    return at.tabs[1]


def _compare(at: AppTest):
    return at.tabs[2]


def _summary(at: AppTest):
    return _backtest(at).dataframe[0].value                  # bt_summary, the tab's only table


def _values(v):
    """Plotly sends numeric arrays as base64 typed buffers."""
    import base64

    import numpy as np
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"])
    return v


# ----------------------------------------------------------------------------- 008 US1 backtest tab

def test_backtest_tab_before_and_after_run(fetcher):
    at = _page(**SHORT)
    # labels carry a Material icon prefix (":material/show_chart: Forecast")
    assert [t.label.split(": ", 1)[-1] for t in at.tabs] == ["Forecast", "Backtest", "Compare models"]
    assert any("Run a forecast first" in i.value for i in _backtest(at).info)
    _run(at)
    tab = _backtest(at)
    assert _keys(tab, "plotly_chart") == ["bt_equity", "bt_drawdown", "bt_position"]
    assert _keys(tab, "download_button") == ["dl_bt_csv", "dl_bt_json"]
    assert list(_summary(at).columns) == ["Strategy net", "Strategy gross", "Buy-and-hold net",
                                          "Buy-and-hold gross"]
    assert any("cost=0.001/side" in c.value and "annualization=365 (7d)" in c.value for c in tab.caption)
    assert _keys(_forecast(at), "plotly_chart") == ["scored_chart", "forward_chart"]
    assert not tab.error


def test_equity_curves_start_at_one_on_the_same_date(fetcher):
    import json as _json
    at = _run(_page(**SHORT))
    fig = _json.loads(_backtest(at).get("plotly_chart")[0].proto.spec)
    traces = fig["data"]
    assert len(traces) == 3
    assert len({t["x"][0] for t in traces}) == 1
    assert all(_values(t["y"])[0] == 1.0 for t in traces)


def test_backtest_too_short_keeps_forecast(fetcher, tmp_config_dir):
    tmp_config_dir.set("backtest.yaml", "min_days", 10_000)
    at = _run(_page(**SHORT))
    assert _backtest(at).error and _backtest(at).error[0].value.startswith("backtest:")
    assert len(_forecast(at).dataframe) >= 1                 # metrics still shown


def test_backtest_tab_marks_stale_results(fetcher):
    at = _run(_page(**SHORT))
    at.sidebar.selectbox(key="asset").set_value("ETH-USD").run()
    assert any("previous selections" in c.value for c in _backtest(at).caption)


# ----------------------------------------------------------------------------- 008 US2 compare tab

def test_compare_tab_defaults_and_validation(fetcher):
    at = _page(**SHORT)
    tab = _compare(at)
    ms = tab.multiselect(key="cmp_models")
    assert ms.value == ["garch", "kalman", "rnn", "lstm"]
    assert any("fits" in c.value for c in tab.caption)
    ms.set_value([]).run()
    assert _compare(at).button(key="cmp_run").disabled
    assert _compare(at).error
    assert fetcher.calls == []


def test_compare_runs_and_shows_leaderboard(fetcher):
    at = _page(**SHORT)
    _compare(at).multiselect(key="cmp_models").set_value(["garch", "kalman"]).run()
    _compare(at).button(key="cmp_run").click().run()
    assert not at.exception, at.exception
    tab = _compare(at)
    table = tab.dataframe[0].value
    from src.models import registry
    assert set(table.index) == {registry.get("garch").label, registry.get("kalman").label,
                                "Naive (baseline)", "Buy-and-hold"}
    assert "Sharpe (net)" in table.columns
    assert tab.segmented_control(key="cmp_basis").value == "net"
    assert _keys(tab, "plotly_chart") == ["cmp_sharpe", "cmp_equity"]
    assert _keys(tab, "download_button") == ["dl_cmp_csv", "dl_cmp_json"]
    # header line = the subheader plus its chip row (ui-polish moved the details into chips)
    header = " ".join([h.value for h in tab.subheader] + [m.value for m in tab.markdown
                                                          if 'class="chips"' in m.value])
    for word in ("BTC-USD", "Log return", "h = 1", "Quick (single split)", "walk_forward", "days"):
        assert word in header, word
    tab.segmented_control(key="cmp_basis").set_value("gross").run()
    assert "Sharpe (gross)" in _compare(at).dataframe[0].value.columns
    at.sidebar.selectbox(key="asset").set_value("ETH-USD").run()
    assert any("previous selections" in c.value for c in _compare(at).caption)


def test_compare_blocked_in_final_eval(fetcher, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    at = _page()
    assert _compare(at).button(key="cmp_run").disabled


# ----------------------------------------------------------------------------- 008 US3 settings panel

def test_settings_panel_defaults_cost_change_and_reset(fetcher, monkeypatch):
    at = _run(_page(**SHORT))
    sb = at.sidebar
    assert sb.segmented_control(key="bt_signal_mode").value == "long_short"
    assert sb.segmented_control(key="bt_fill").value == "close_next"
    assert sb.number_input(key="bt_cost").value == pytest.approx(0.1)
    assert sb.number_input(key="bt_dead_band").value == pytest.approx(0.0)
    before = _summary(at)

    calls = []
    monkeypatch.setattr(service, "run_scored", lambda *a, **k: calls.append(1))
    sb.number_input(key="bt_cost").set_value(0.5).run()
    after = _summary(at)
    assert calls == []                                       # no refit (FR-021)
    assert after.loc["Total return", "Strategy net"] < before.loc["Total return", "Strategy net"]
    assert after.loc["Total return", "Strategy gross"] == before.loc["Total return", "Strategy gross"]
    assert any("cost=0.005/side" in c.value for c in _backtest(at).caption)

    at.sidebar.number_input(key="bt_cost").set_value(0.0).run()
    assert any("above 0%" in e.value for e in at.sidebar.error)
    kept = _summary(at)                                      # last valid result stays
    assert kept.loc["Total return", "Strategy net"] == after.loc["Total return", "Strategy net"]

    at.sidebar.button(key="bt_reset").click().run()
    assert at.sidebar.number_input(key="bt_cost").value == pytest.approx(0.1)
    assert not at.sidebar.error


def test_long_only_setting_applies_to_both_tabs(fetcher):
    at = _page(**SHORT)
    _run(at)
    _compare(at).multiselect(key="cmp_models").set_value(["kalman"]).run()
    _compare(at).button(key="cmp_run").click().run()
    at.sidebar.segmented_control(key="bt_signal_mode").set_value("long_only").run()
    assert not at.exception, at.exception
    assert any("long_only" in c.value for c in _backtest(at).caption)
    assert any("long_only" in c.value for c in _compare(at).caption)


# ----------------------------------------------------------------------------- spec 010 direction classifiers

CLF = {"start": date(2024, 6, 1), "model": "lstm_dir", "scheme": "quick_split"}


def test_classifier_forecast_tab_shows_scores_only(fetcher):
    at = _page(**CLF)
    assert any("Ignored for direction classifiers" in c.value for c in at.sidebar.caption)
    at = _run(at)
    tab = _forecast(at)
    assert tab.get("plotly_chart") == [] or len(tab.get("plotly_chart")) == 0
    frames = tab.dataframe
    assert len(frames) == 2                           # classification scores + confusion matrix
    scores = frames[0].value
    assert "Balanced accuracy" in scores.columns and "Log loss" in scores.columns
    assert list(scores.index) == ["LSTM direction classifier", "Majority class (baseline)",
                                  "Same as last h bars (baseline)"]
    assert list(frames[1].value.columns) == ["down", "flat", "up"]
    assert any("Backtest tab" in i.value for i in tab.info)
    assert not any("Forecast past the end date" in m.value for m in tab.markdown)
    assert "Direction" in " ".join(h.value for h in tab.subheader)
    assert _keys(tab, "download_button") == ["dl_csv", "dl_json"]


def test_classifier_backtest_tab_and_confidence_knob(fetcher, monkeypatch):
    at = _run(_page(**CLF))
    bt_tab = _backtest(at)
    assert any("band=not used (class signal)" in c.value and "flat band k=" in c.value for c in bt_tab.caption)
    assert at.sidebar.number_input(key="bt_min_conf").value == pytest.approx(0.0)
    from src.models.direction import LSTMDirectionClassifier
    calls = []
    monkeypatch.setattr(LSTMDirectionClassifier, "fit", lambda *a, **k: calls.append(1))
    at.sidebar.number_input(key="bt_min_conf").set_value(0.6).run()
    assert not at.exception, at.exception
    assert calls == []
    assert any("min_conf=0.6" in c.value for c in _backtest(at).caption)


def test_compare_default_excludes_classifiers(fetcher):
    at = _page()
    tab = _compare(at)
    ms = tab.multiselect(key="cmp_models")
    assert ms.value == ["garch", "kalman", "rnn", "lstm"]
    assert "lstm_dir" in ms.options or "LSTM direction classifier" in ms.options
