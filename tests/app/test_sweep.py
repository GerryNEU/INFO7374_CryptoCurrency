"""SC-001: every asset x model x target completes or fails with a UserFacingError (spec 006)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.app import service
from src.app.errors import UserFacingError
from src.data.assets import list_assets
from src.models import registry
from tests.app.conftest import END, TINY, make_request

TICKERS = [a.ticker for a in list_assets()]
MODELS = [s.key for s in registry.selectable(kind="forecaster")]
CLASSIFIERS = [s.key for s in registry.selectable(kind="classifier")]   # spec 010
START = date(2021, 6, 1)   # five years ending the day before the cutoff


def test_universe_size():
    assert TICKERS == ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]   # crypto scope
    assert len(MODELS) == 4 and len(CLASSIFIERS) == 2


def _check(res) -> None:
    assert np.isfinite(res.scored.records["y_pred"]).all()
    assert np.isfinite(res.forward.y_pred)
    assert set(res.scored.metrics.index) == {"model", "naive"}


@pytest.mark.parametrize("target", ["price", "log_return"])
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ticker", TICKERS)
def test_sweep_quick(fetcher, ticker, model, target):
    # Stricter than SC-001 ("completes or shows a specific error"): on clean synthetic data every
    # combination must actually produce a forecast.
    req = make_request(ticker=ticker, model=model, target=target, start=START, end=END)
    _check(service.run(req, fetcher=fetcher, model_overrides=TINY))


@pytest.mark.slow
@pytest.mark.parametrize("target", ["price", "log_return"])
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ticker", TICKERS)
def test_sweep_quick_production_config(fetcher, ticker, model, target):
    req = make_request(ticker=ticker, model=model, target=target, start=START, end=END)
    try:
        res = service.run(req, fetcher=fetcher)
    except UserFacingError:
        return
    _check(res)


@pytest.mark.parametrize("model", CLASSIFIERS)
@pytest.mark.parametrize("ticker", TICKERS)
def test_sweep_classifiers(fetcher, ticker, model):
    """Spec 010: every asset works with both direction classifiers (the target is ignored)."""
    req = make_request(ticker=ticker, model=model, target="price", start=START, end=END)
    res = service.run(req, fetcher=fetcher, model_overrides=TINY)
    assert res.kind == "classifier" and res.forward is None
    p = res.scored.result.records[["p_down", "p_flat", "p_up"]].to_numpy()
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)
    assert list(res.scored.metrics.index) == ["model", "majority", "persistence"]
