"""SC-002: the Streamlit page and the API views show the same text for the same run (spec 013)."""

from __future__ import annotations

from datetime import date

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.app import service, views
from tests.app.conftest import TINY, make_request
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


@pytest.mark.parametrize("inputs", [
    dict(model="kalman", scheme="quick_split", target="log_return"),
    dict(model="garch", scheme="walk_forward", target="price", start=date(2023, 6, 1)),
    dict(model="rnn_dir", scheme="quick_split", target="log_return"),
])
def test_streamlit_metrics_equal_view_kpis(fetcher, inputs):
    start = inputs.get("start", date(2024, 6, 1))
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.run()
    at.sidebar.date_input(key="start").set_value(start)
    at.sidebar.selectbox(key="model").set_value(inputs["model"])
    at.sidebar.segmented_control(key="scheme").set_value(inputs["scheme"])
    if inputs["model"] != "rnn_dir":
        at.sidebar.segmented_control(key="target").set_value(inputs["target"])
    at.run()
    at.sidebar.button(key="run").click().run()
    assert not at.exception, at.exception

    req = make_request(model=inputs["model"], scheme=inputs["scheme"], target=inputs["target"], start=start)
    result = service.run(req, fetcher=FakeFetcher(use_fixtures=False), model_overrides=TINY)
    kpis = views.forecast_kpis(result) if result.kind == "forecaster" else views.classification_kpis(result)
    shown = [(m.label, m.value, m.delta or None) for m in at.tabs[0].metric][:len(kpis)]
    expected = [(k["label"], k["value"]["text"], k["delta"]["text"] if k["delta"] else None) for k in kpis]
    assert shown == expected
