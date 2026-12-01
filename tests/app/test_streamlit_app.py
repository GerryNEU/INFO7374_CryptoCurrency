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
            for kind in ("selectbox", "radio"):
                try:
                    widget = getattr(at.sidebar, kind)(key=key)
                    break
                except KeyError:
                    continue
        widget.set_value(value)
    at.run()
    return at


def _run(at: AppTest) -> AppTest:
    at.sidebar.button(key="run").click().run()
    assert not at.exception, at.exception
    return at


SHORT = {"start": date(2024, 6, 1), "model": "kalman", "scheme": "quick_split"}


def test_page_loads_with_eleven_assets(fetcher):
    at = _page()
    asset = at.sidebar.selectbox(key="asset")
    assert len(asset.options) == 11
    assert "USD/CNY (CNY=X)" in asset.options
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
    charts = at.get("plotly_chart")
    assert len(charts) == 2                          # scored chart + forward chart
    assert len(at.dataframe) >= 1
    assert any("Forecast past the end date (unscored)" in m.value for m in at.markdown)
    assert not at.error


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
    at.sidebar.radio(key="target").set_value("price").run()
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
    assert len(at.get("plotly_chart")) == 2          # previous result still shown
    assert any("previous selections" in c.value for c in at.caption)


def test_fit_failure_shows_plain_error_and_keeps_previous_result(fetcher, monkeypatch):
    at = _run(_page(**SHORT))

    def boom(self, train_df):
        raise RuntimeError("optimizer exploded")
    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    at.sidebar.radio(key="target").set_value("price").run()
    _run(at)
    assert at.error and at.error[0].value.startswith("fit:")
    assert "Traceback" not in at.error[0].value
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2          # previous good result stays visible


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
    buttons = at.get("download_button")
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
