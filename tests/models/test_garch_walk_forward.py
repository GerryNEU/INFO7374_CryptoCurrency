"""US5: GARCH runs unchanged through feature 002's walk-forward runner and comparison."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.loader import load_series
from src.models.garch import GarchForecaster
from src.validation import check_walk_forward_leakage, compare_models, walk_forward
from tests.conftest import FakeFetcher

# Long synthetic histories from the FakeFetcher (the CSV fixtures are shorter than min_train_obs).
RANGE = ("2019-01-01", "2021-12-31")


@pytest.fixture(scope="module")
def fetcher() -> FakeFetcher:
    return FakeFetcher(use_fixtures=False)


def _series(ticker: str, fetcher: FakeFetcher):
    df, _ = load_series(ticker, *RANGE, fetcher=fetcher)
    return df


@pytest.mark.parametrize("ticker", ["BTC-USD", "EURUSD=X"])
@pytest.mark.parametrize("target", ["log_return", "price"])
def test_walk_forward_completes_for_crypto_and_fx(fetcher, ticker, target):
    """SC-005, US5-1, US5-2: a fresh fit per fold, metrics for every fold, no missing forecasts."""
    df = _series(ticker, fetcher)
    res = walk_forward(GarchForecaster.from_config(target), df, asset=ticker)
    assert res.description.model == "garch"
    assert res.plan.folds and len(res.fold_metrics) == len(res.plan.folds)
    assert res.records["y_pred"].notna().all()
    assert np.isfinite(res.records[["y_pred", "sigma", "lower", "upper"]].to_numpy()).all()
    assert np.isfinite(res.aggregate["rmse"])


def test_compare_models_includes_naive_baseline(fetcher):
    df = _series("EURUSD=X", fetcher)
    cmp = compare_models([GarchForecaster.from_config("price")], df, asset="EURUSD=X")
    assert set(cmp.table.index) == {"garch", cmp.baseline_label}


@pytest.mark.parametrize("target", ["log_return", "price"])
def test_walk_forward_leakage_check_passes(fetcher, target):
    df = _series("BTC-USD", fetcher)
    check_walk_forward_leakage(GarchForecaster.from_config(target), df)


@pytest.mark.network
def test_live_btc_smoke():
    from src.data.fetch import YFinanceFetcher

    df, _ = load_series("BTC-USD", "2021-01-01", "2025-12-31", fetcher=YFinanceFetcher())
    res = walk_forward(GarchForecaster.from_config("log_return"), df, asset="BTC-USD")
    assert res.records["y_pred"].notna().all()
    assert GarchForecaster("log_return", 1).fit(df).fitted_.persistence < 1
