"""Volatility-forecast scoring on shared walk-forward folds (spec 011, issue #17)."""

import numpy as np
import pytest

from src.models.garch import GarchForecaster
from src.models.naive import NaiveForecaster
from src.validation.metrics import qlike, variance_mae
from src.validation.volatility import VOLATILITY_COLUMNS, compare_volatility, volatility_table
from tests.models.garch_sim import returns_frame, simulate_garch

FOLDS = {"train_size": 300, "test_size": 60}


@pytest.fixture(scope="module")
def frame():
    return returns_frame(simulate_garch(900, mu=0.0, omega=2e-5, alpha=0.10, beta=0.85, seed=3))


@pytest.fixture(scope="module")
def comp(frame):
    return compare_volatility({"garch": GarchForecaster("log_return", 1)}, frame, asset="SIM", **FOLDS)


def test_table_shape_and_reference(comp):
    t = comp.table
    assert list(t.index) == ["garch", "rolling_var", "ewma"]
    assert list(t.columns) == list(VOLATILITY_COLUMNS)
    assert comp.reference == "ewma" and comp.horizon == 1
    assert t.loc["ewma", "qlike_diff"] == 0 and t.loc["ewma", "variance_mae_ratio"] == pytest.approx(1)
    assert t["n_scored"].nunique() == 1                          # same rows for every model
    assert len(comp.fold_table) == 3 * len(comp.plan.folds)


def test_scores_match_direct_computation(comp):
    rec = {k: r.records for k, r in comp.results.items()}
    y = rec["ewma"]["y_true"].to_numpy() ** 2
    for label, r in rec.items():
        v = r["sigma"].to_numpy() ** 2 + r["y_pred"].to_numpy() ** 2      # second moment
        assert comp.table.loc[label, "qlike"] == pytest.approx(qlike(y, v))
        assert comp.table.loc[label, "variance_mae"] == pytest.approx(variance_mae(y, v))


def test_garch_mean_enters_the_second_moment(frame):
    """With a large mean, GARCH's forecast of r^2 must include mu^2 (E[r^2] = sigma^2 + mu^2)."""
    shifted = frame.assign(log_return=frame["log_return"] + 0.02)
    c = compare_volatility({"garch": GarchForecaster("log_return", 1)}, shifted, asset="SIM", **FOLDS)
    r = c.results["garch"].records
    y = r["y_true"].to_numpy() ** 2
    with_mean = qlike(y, r["sigma"].to_numpy() ** 2 + r["y_pred"].to_numpy() ** 2)
    assert c.table.loc["garch", "qlike"] == pytest.approx(with_mean)
    assert with_mean < qlike(y, r["sigma"].to_numpy() ** 2)          # dropping mu^2 would be worse


def test_every_fold_has_a_winner(comp):
    n_folds = len(comp.plan.folds)
    assert (comp.table["fold_win_share"] * n_folds).sum() >= n_folds
    assert comp.table["fold_win_share"].between(0, 1).all()


def test_all_models_share_the_plan(comp):
    plans = {id(r.plan) for r in comp.results.values()}
    assert len(plans) == 1


def test_garch_beats_rolling_on_a_garch_process(comp):
    """On data simulated from GARCH(1,1), the fitted GARCH should have the lowest QLIKE."""
    assert comp.table.loc["garch", "qlike"] < comp.table.loc["rolling_var", "qlike"]
    assert comp.table.loc["garch", "qlike"] < comp.table.loc["ewma", "qlike"]


@pytest.mark.parametrize("h", [5])
def test_multi_step_horizon(frame, h):
    c = compare_volatility({"garch": GarchForecaster("log_return", h)}, frame, asset="SIM", **FOLDS)
    assert c.horizon == h and c.plan.spec.purge_gap >= h


def test_baselines_alone(frame):
    c = compare_volatility({}, frame, asset="SIM", horizon=1, **FOLDS)
    assert list(c.table.index) == ["rolling_var", "ewma"]


def test_price_target_rejected(frame):
    with pytest.raises(ValueError, match="log_return target"):
        compare_volatility({"garch": GarchForecaster("price", 1)}, frame, asset="SIM", **FOLDS)


def test_reserved_label(frame):
    with pytest.raises(ValueError, match="reserved"):
        compare_volatility({"ewma": GarchForecaster("log_return", 1)}, frame, asset="SIM", **FOLDS)


def test_model_without_sigma_rejected(frame):
    with pytest.raises(ValueError, match="no 'sigma' column"):
        compare_volatility({"naive": NaiveForecaster("log_return", 1)}, frame, asset="SIM", **FOLDS)


def test_unknown_reference(comp):
    with pytest.raises(ValueError, match="reference 'garch2'"):
        volatility_table(comp.results, reference="garch2")


def test_results_on_different_folds_rejected(comp, frame):
    other = compare_volatility({}, frame, asset="SIM", horizon=1, train_size=400, test_size=60)
    with pytest.raises(ValueError, match="same folds"):
        volatility_table({"garch": comp.results["garch"], "ewma": other.results["ewma"]}, reference="ewma")


def test_rows_missing_a_forecast_are_dropped_for_everyone(comp):
    import dataclasses
    res = comp.results["rolling_var"]
    records = res.records.copy()
    records.iloc[0, records.columns.get_loc("sigma")] = np.nan
    broken = dataclasses.replace(res, records=records)
    t = volatility_table({**comp.results, "rolling_var": broken}, reference="ewma").table
    assert (t["n_scored"] == comp.table["n_scored"] - 1).all()
