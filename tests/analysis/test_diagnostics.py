"""In-sample GARCH / Kalman diagnostics (spec 009 T024; FR-004; research R2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.diagnostics import (diagnostics_table, fit_for_diagnostics, garch_diagnostics,
                                      garch_params_table)
from src.analysis.errors import AnalysisModeError
from src.analysis.settings import load_analysis_settings
from src.models.garch import GarchForecaster
from tests.analysis._helpers import set_mode, write_analysis
from tests.models.garch_sim import returns_frame, simulate_garch


def test_std_resid_from_fitted_state():
    settings = load_analysis_settings()
    df = returns_frame(simulate_garch(2500, seed=3))
    model = GarchForecaster("log_return", 1).fit(df)
    d = garch_diagnostics(model, df, settings)
    st = model.fitted_
    expected = (df["log_return"].reindex(st.conditional_volatility.index) - st.mu) / st.conditional_volatility
    pd.testing.assert_series_equal(d.std_resid, expected.rename("garch_std_resid"))
    sq = [t for t in d.tests if t.test == "ljung_box_sq"]
    assert sq and not any(t.reject for t in sq)      # GARCH absorbed the clustering
    assert d.in_sample is True


def test_fit_for_diagnostics(tiny, fetcher):
    garch, kalman = fit_for_diagnostics(load_analysis_settings(), fetcher=fetcher)
    assert [g.init_variance_mode for g in garch] == ["unconditional", "guideline"]
    assert garch[0].params["init_variance"] != garch[1].params["init_variance"]
    assert all(g.in_sample for g in garch) and kalman.in_sample
    assert kalman.state_model == "local_level"
    assert np.isfinite(kalman.innovations.dropna()).all()
    params = garch_params_table(garch)
    assert list(params.columns) == ["unconditional", "guideline"]
    assert "persistence" in params.index
    assert "init_variance" in diagnostics_table(garch[0]).columns


def test_innovations_match_model_method(tiny, fetcher, monkeypatch):
    from src.analysis import diagnostics
    from src.models.kalman import KalmanForecaster

    seen = {}
    real = KalmanForecaster.standardized_innovations

    def spy(self, df=None):
        out = real(self, df)
        seen["z"] = out
        return out

    monkeypatch.setattr(KalmanForecaster, "standardized_innovations", spy)
    _, kalman = diagnostics.fit_for_diagnostics(load_analysis_settings(), fetcher=fetcher)
    pd.testing.assert_series_equal(kalman.innovations, seen["z"].rename("kalman_innovation"))


def test_target_and_horizon_come_from_settings(tiny, fetcher, monkeypatch):
    write_analysis(tiny, diagnostics={"target": "log_return", "horizon": 5})
    import src.models.registry as registry

    built = []
    real = registry.build

    def spy(key, target, horizon, **kw):
        built.append((key, target, horizon))
        return real(key, target, horizon, **kw)

    monkeypatch.setattr(registry, "build", spy)
    fit_for_diagnostics(load_analysis_settings(), fetcher=fetcher)
    assert built and all(h == 5 and t == "log_return" for _, t, h in built)


def test_refuses_in_final_eval(tiny, fetcher):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        fit_for_diagnostics(load_analysis_settings(), fetcher=fetcher)
    assert fetcher.calls == []
