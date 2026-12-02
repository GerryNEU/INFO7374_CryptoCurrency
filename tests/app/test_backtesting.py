"""Backtest tab and leaderboard service (spec 008, contracts/app_backtesting.md, quickstart.md)."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.app import backtesting as bt
from src.app import service
from src.app.errors import UserFacingError
from src.app.settings import load_app_settings
from src.models.garch import GarchForecaster
from src.models.kalman import KalmanForecaster
from src.models.naive import NaiveForecaster
from src.strategy import backtest_comparison, load_backtest_settings, run_backtest
from src.validation.compare import BASELINE_LABEL, comparison_table
from tests.app.conftest import TINY, make_request

CUTOFF = date(2026, 6, 1)


@pytest.fixture
def prices(fetcher):
    df, _ = service.load_data(make_request(), fetcher=fetcher)
    return df


@pytest.fixture
def kalman_run(fetcher):
    return service.run(make_request(), fetcher=fetcher, model_overrides=TINY)


def _creq(models=("garch", "kalman"), **kw) -> bt.ComparisonRequest:
    req = make_request(**kw)
    return bt.ComparisonRequest(req.ticker, req.start, req.end, req.target, req.horizon, req.scheme,
                                models)


def _count_fits(monkeypatch, cls) -> list[int]:
    calls: list[int] = []
    original = cls.fit

    def spy(self, train_df):
        calls.append(1)
        return original(self, train_df)
    monkeypatch.setattr(cls, "fit", spy)
    return calls


# ----------------------------------------------------------------------------- T007 knobs

def test_default_knobs_come_from_backtest_yaml():
    k, s = bt.default_knobs(), load_backtest_settings()
    assert (k.signal_mode, k.dead_band, k.fill, k.cost_per_side) == (
        s.signal_mode, s.dead_band, s.fill, s.cost_per_side)
    assert hash(k) == hash(bt.default_knobs())
    with pytest.raises(FrozenInstanceError):
        k.cost_per_side = 0.0  # type: ignore[misc]


@pytest.mark.parametrize("change,field", [
    ({"cost_per_side": 0.0}, "cost_per_side"),
    ({"cost_per_side": -0.001}, "cost_per_side"),
    ({"cost_per_side": 0.0105}, "cost_per_side"),       # above max_cost_per_side (1%)
    ({"cost_per_side": float("nan")}, "cost_per_side"),
    ({"dead_band": -0.01}, "dead_band"),
    ({"dead_band": 0.06}, "dead_band"),                 # above max_dead_band (5%)
    ({"signal_mode": "short_only"}, "signal_mode"),
    ({"fill": "vwap"}, "fill"),
])
def test_validate_knobs_rejects(change, field):
    issues = bt.validate_knobs(replace(bt.default_knobs(), **change))
    assert [i.field for i in issues] == [field]


def test_valid_knobs_and_to_settings():
    assert bt.validate_knobs(bt.default_knobs()) == []
    k = bt.BacktestKnobs("long_only", 0.002, "open_next", 0.005)
    s, base = bt.to_settings(k), load_backtest_settings()
    assert (s.signal_mode, s.dead_band, s.fill, s.cost_per_side) == ("long_only", 0.002, "open_next", 0.005)
    assert (s.missing_forecast, s.risk_free_rate, s.min_days) == (
        base.missing_forecast, base.risk_free_rate, base.min_days)
    with pytest.raises(UserFacingError) as err:
        bt.to_settings(replace(k, cost_per_side=0.0))
    assert err.value.step == "input"


# ----------------------------------------------------------------------------- T010 backtest_run

def test_backtest_run_equals_engine(kalman_run, prices):
    k = bt.default_knobs()
    got = bt.backtest_run(kalman_run, prices, k)
    want = run_backtest(kalman_run.scored.records["y_pred"], prices, asset="BTC-USD",
                        target="log_return", horizon=1, settings=bt.to_settings(k))
    pd.testing.assert_frame_equal(got.ledger, want.ledger)
    pd.testing.assert_frame_equal(got.summary, want.summary)


@pytest.mark.parametrize("scheme", ["quick_split", "walk_forward"])
def test_backtest_run_names_the_app_scheme(fetcher, prices, scheme):
    res = service.run(make_request(scheme=scheme), fetcher=fetcher, model_overrides=TINY)
    b = bt.backtest_run(res, prices, bt.default_knobs())
    assert b.description.validation_scheme == scheme
    assert b.description.model == "kalman"


def test_net_below_gross_and_daily_cost_identity(kalman_run, prices):
    led = bt.backtest_run(kalman_run, prices, bt.default_knobs()).ledger
    assert (led["equity_net"] <= led["equity_gross"] + 1e-12).all()
    np.testing.assert_allclose(led["net_return"], led["gross_return"] - led["cost"], atol=1e-15)
    assert led["cost"].sum() > 0


@pytest.mark.parametrize("ticker,factor,calendar", [("BTC-USD", 365, "7d"), ("EURUSD=X", 252, "weekday")])
def test_annualization_from_calendar(fetcher, ticker, factor, calendar):
    req = make_request(ticker=ticker)
    res = service.run(req, fetcher=fetcher, model_overrides=TINY)
    px, _ = service.load_data(req, fetcher=fetcher)
    d = bt.backtest_run(res, px, bt.default_knobs()).description
    assert (d.annualization_factor, d.calendar) == (factor, calendar)


def test_backtest_run_never_fits(kalman_run, prices, monkeypatch):
    def boom(self, train_df):
        raise AssertionError("backtest_run must not fit a model")
    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    monkeypatch.setattr(NaiveForecaster, "fit", boom)
    bt.backtest_run(kalman_run, prices, bt.default_knobs())


def test_too_short_backtest_is_a_user_error(kalman_run, prices, tmp_config_dir):
    tmp_config_dir.set("backtest.yaml", "min_days", 10_000)
    with pytest.raises(UserFacingError) as err:
        bt.backtest_run(kalman_run, prices, bt.default_knobs())
    assert err.value.step == "backtest"
    assert "min_days" in err.value.message
    assert "longer date range or the walk-forward scheme" in err.value.hint


# ----------------------------------------------------------------------------- T011 leakage + holdout

def test_future_prices_do_not_change_past_ledger_rows(kalman_run, prices):
    k = bt.default_knobs()
    base = bt.backtest_run(kalman_run, prices, k).ledger
    cut = base.index[len(base) // 2]
    bumped = prices.copy()
    rng = np.random.default_rng(0)
    after = bumped.index > cut
    factor = rng.uniform(0.5, 1.5, after.sum())
    for col in ("close", "open_raw"):
        bumped.loc[after, col] = bumped.loc[after, col] * factor
    moved = bt.backtest_run(kalman_run, bumped, k).ledger
    cols = ["position", "gross_return", "net_return"]
    pd.testing.assert_frame_equal(base.loc[base.index <= cut, cols], moved.loc[moved.index <= cut, cols])
    assert not base.loc[base.index > cut, "gross_return"].equals(moved.loc[moved.index > cut, "gross_return"])


def test_app_prices_never_reach_the_holdout(fetcher):
    req = make_request(end=date(2026, 9, 30))
    px, _ = service.load_data(req, fetcher=fetcher)
    assert px.index.max() < pd.Timestamp(CUTOFF)
    res = service.run(req, fetcher=fetcher, model_overrides=TINY)
    led = bt.backtest_run(res, px, bt.default_knobs()).ledger
    assert led.index.max() < pd.Timestamp(CUTOFF)


# ----------------------------------------------------------------------------- T016 request + estimate

def test_comparison_request_normalises():
    c = bt.ComparisonRequest("JPY=X", "2024-06-01", "2026-05-31", "price", 1, "quick_split",
                             ("lstm", "garch", "garch", "kalman"))
    assert c.ticker == "USDJPY=X" and c.start == date(2024, 6, 1)
    assert c.models == ("garch", "kalman", "lstm")
    assert hash(c) == hash(replace(c))


@pytest.mark.parametrize("models", [(), ("naive",), ("prophet",)])
def test_validate_comparison_models(models):
    assert "models" in [i.field for i in bt.validate_comparison(_creq(models))]


def test_validate_comparison_passes_run_checks_through():
    assert bt.validate_comparison(_creq()) == []
    bad = replace(_creq(), start=date(2026, 5, 31), end=date(2026, 1, 1))
    assert "dates" in [i.field for i in bt.validate_comparison(bad)]


def test_estimate_without_and_with_reuse(kalman_run):
    c = _creq(("garch", "kalman", "lstm"))
    e = bt.estimate_comparison(c)
    assert e.n_folds == 1 and e.n_fits == 1 * (3 + 1) and e.reused == () and e.slow == ("lstm",)
    e2 = bt.estimate_comparison(c, runs={kalman_run.request: kalman_run})
    assert e2.reused == ("kalman",) and e2.n_fits == 1 * (2 + 0)
    assert bt.estimate_comparison(_creq(())).n_fits is None


# ----------------------------------------------------------------------------- T017 run_comparison

def test_comparison_shares_one_plan(prices):
    run = bt.run_comparison(_creq(), prices, model_overrides=TINY)
    res = run.result
    assert set(res.results) == {"garch", "kalman", BASELINE_LABEL}
    assert all(r.plan == res.plan for r in res.results.values())
    assert run.failed == {} and run.reused == ()
    pd.testing.assert_frame_equal(res.table, comparison_table(res.results))
    assert res.plan == service.plan_summary(make_request(), prices)


def test_one_failing_model_does_not_stop_the_others(prices, monkeypatch):
    def boom(self, train_df):
        raise RuntimeError("optimizer exploded")
    monkeypatch.setattr(GarchForecaster, "fit", boom)
    run = bt.run_comparison(_creq(), prices, model_overrides=TINY)
    assert set(run.result.results) == {"kalman", BASELINE_LABEL}
    assert list(run.failed) == ["garch"] and run.failed["garch"]


@pytest.mark.parametrize("broken", ["naive", "every"])
def test_whole_failure_raises(prices, monkeypatch, broken):
    def boom(self, train_df):
        raise RuntimeError("broken")
    classes = [NaiveForecaster] if broken == "naive" else [GarchForecaster, KalmanForecaster]
    for cls in classes:
        monkeypatch.setattr(cls, "fit", boom)
    with pytest.raises(UserFacingError) as err:
        bt.run_comparison(_creq(), prices, model_overrides=TINY)
    assert err.value.step == "fit"


def test_stop_propagates(prices):
    seen = []

    def stop(p):
        seen.append(p)
        if len(seen) == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        bt.run_comparison(_creq(), prices, on_fold=stop, model_overrides=TINY)


def test_progress_totals_match_estimate(prices, kalman_run):
    for runs in ({}, {kalman_run.request: kalman_run}):
        seen = []
        c = _creq()
        bt.run_comparison(c, prices, on_fold=seen.append, model_overrides=TINY, runs=runs)
        n = bt.estimate_comparison(c, runs=runs).n_fits
        assert seen[-1].done == seen[-1].total == n


def test_matching_run_is_reused_not_refit(prices, kalman_run, monkeypatch):
    fits = _count_fits(monkeypatch, KalmanForecaster)
    run = bt.run_comparison(_creq(), prices, model_overrides=TINY, runs={kalman_run.request: kalman_run})
    assert fits == [] and run.reused == ("kalman",)
    pd.testing.assert_frame_equal(run.result.results["kalman"].records,
                                  kalman_run.scored.comparison.results["kalman"].records)
    other = bt.run_comparison(_creq(scheme="walk_forward"), prices, model_overrides=TINY,
                              runs={kalman_run.request: kalman_run})
    assert other.reused == () and fits


def test_final_eval_blocks_comparison(prices, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    with pytest.raises(UserFacingError) as err:
        bt.run_comparison(_creq(), prices, model_overrides=TINY)
    assert err.value.step == "config"


# ----------------------------------------------------------------------------- T018 leaderboard + exports

@pytest.fixture
def board(prices, kalman_run):
    run = bt.run_comparison(_creq(), prices, model_overrides=TINY, runs={kalman_run.request: kalman_run})
    return run, bt.leaderboard(run, prices, bt.default_knobs())


def test_leaderboard_rows_and_values(board, prices):
    run, lb = board
    t = lb.table
    assert set(t.index) == {"garch", "kalman", BASELINE_LABEL, "buy_and_hold"}
    ref = backtest_comparison(run.result, prices, settings=bt.to_settings(bt.default_knobs())).table
    for col in ref.columns:
        pd.testing.assert_series_equal(t[col], ref.loc[t.index, col], check_names=False)
    for col in bt.FORECAST_COLUMNS:
        want = run.result.table.loc["kalman", col] if col in run.result.table.columns else np.nan
        assert t.loc["kalman", col] == pytest.approx(want, nan_ok=True)   # mape: price target only
        assert np.isnan(t.loc["buy_and_hold", col])
    sharpe = t["sharpe_net"].to_numpy()
    finite = sharpe[~np.isnan(sharpe)]
    assert (np.diff(finite) <= 0).all()
    assert np.isnan(sharpe[len(finite):]).all()


def test_leaderboard_shares_one_period(board):
    _, lb = board
    assert set(lb.table["n_days"].astype(int)) == {lb.period[2]}
    for r in lb.backtests.results.values():
        assert (r.description.start, r.description.end) == lb.period[:2]


@pytest.mark.parametrize("target,word", [("price", "never trades"), ("log_return", "momentum")])
def test_naive_note_per_target(prices, target, word):
    run = bt.run_comparison(_creq(("kalman",), target=target), prices, model_overrides=TINY)
    lb = bt.leaderboard(run, prices, bt.default_knobs())
    assert word in lb.table.loc[BASELINE_LABEL, "note"]
    assert lb.table.loc["buy_and_hold", "note"] == bt.BUY_HOLD_NOTE
    assert lb.table.loc["kalman", "note"] == ""


def test_measure_view_labels_and_basis(board):
    _, lb = board
    net, gross = bt.measure_view(lb, "net"), bt.measure_view(lb, "gross")
    assert "Sharpe (net)" in net.columns and not any("(gross)" in c for c in net.columns)
    assert "Sharpe (gross)" in gross.columns and not any("(net)" in c for c in gross.columns)
    from src.models import registry
    assert set(net.index) == {registry.get("garch").label, registry.get("kalman").label,
                              "Naive (baseline)", "Buy-and-hold"}
    with pytest.raises(ValueError):
        bt.measure_view(lb, "both")  # type: ignore[arg-type]


def test_leaderboard_row_equals_single_backtest(board, kalman_run, prices):
    _, lb = board
    single = bt.backtest_run(kalman_run, prices, bt.default_knobs()).summary
    assert lb.table.loc["kalman", "sharpe_net"] == single.loc["sharpe", "strategy_net"]
    assert lb.table.loc["kalman", "total_return_gross"] == single.loc["total_return", "strategy_gross"]


def test_exports(board):
    _, lb = board
    csv = pd.read_csv(pd.io.common.StringIO(bt.leaderboard_csv(lb)))
    assert len(csv) == 4 and {"label", "display", "period_start", "period_end"} <= set(csv.columns)
    assert set(csv["period_start"]) == {lb.period[0].date().isoformat()}
    data = json.loads(bt.comparison_json(lb))
    assert set(data) == {"request", "settings", "period", "rows", "failed"}
    assert data["settings"]["cost_per_side"] == lb.knobs.cost_per_side
    assert data["settings"]["validation_scheme"] == "quick_split"
    assert set(data["rows"]) == set(lb.table.index)


# ----------------------------------------------------------------------------- T024 knob effects (US3)

def test_long_only_never_short(kalman_run, prices):
    k = replace(bt.default_knobs(), signal_mode="long_only")
    assert (bt.backtest_run(kalman_run, prices, k).ledger["position"] >= 0).all()


def test_open_fill_is_recorded(kalman_run, prices):
    base = bt.backtest_run(kalman_run, prices, bt.default_knobs())
    opened = bt.backtest_run(kalman_run, prices, replace(bt.default_knobs(), fill="open_next"))
    assert opened.description.fill == "open_next"
    assert not opened.ledger["gross_return"].equals(base.ledger["gross_return"])


def test_higher_cost_lowers_net_only(kalman_run, prices):
    lo = bt.backtest_run(kalman_run, prices, replace(bt.default_knobs(), cost_per_side=0.001)).summary
    hi = bt.backtest_run(kalman_run, prices, replace(bt.default_knobs(), cost_per_side=0.005)).summary
    keep = lo.index != "total_cost"                 # the gross column still reports the cost paid
    pd.testing.assert_series_equal(lo.loc[keep, "strategy_gross"], hi.loc[keep, "strategy_gross"])
    assert hi.loc["total_cost", "strategy_net"] > lo.loc["total_cost", "strategy_net"]
    assert hi.loc["total_return", "strategy_net"] < lo.loc["total_return", "strategy_net"]


def test_knob_changes_never_refit_and_stay_consistent(board, kalman_run, prices, monkeypatch):
    run, _ = board
    fits = _count_fits(monkeypatch, KalmanForecaster) + _count_fits(monkeypatch, GarchForecaster)
    for k in (replace(bt.default_knobs(), signal_mode="long_only"),
              replace(bt.default_knobs(), cost_per_side=0.004, dead_band=0.001)):
        lb = bt.leaderboard(run, prices, k)
        single = bt.backtest_run(kalman_run, prices, k).summary
        assert lb.table.loc["kalman", "sharpe_net"] == pytest.approx(single.loc["sharpe", "strategy_net"],
                                                                     nan_ok=True)
    assert fits == []


def test_settings_bounds_come_from_app_yaml(tmp_config_dir):
    tmp_config_dir.set("app.yaml", "backtest_ui.max_cost_per_side", 0.002)
    assert bt.validate_knobs(replace(bt.default_knobs(), cost_per_side=0.003),
                             settings=load_app_settings())[0].field == "cost_per_side"


# ----------------------------------------------------------------------------- spec 010 classifiers


@pytest.fixture
def clf_run(fetcher):
    return service.run(make_request(model="lstm_dir"), fetcher=fetcher, model_overrides=TINY)


def test_min_confidence_knob_default_and_bounds():
    k = bt.default_knobs()
    assert k.min_confidence == load_backtest_settings().min_confidence == 0.0
    assert bt.validate_knobs(replace(k, min_confidence=0.95)) == []
    for bad in (-0.1, 0.96, float("nan")):
        issues = bt.validate_knobs(replace(k, min_confidence=bad))
        assert [i.field for i in issues] == ["min_confidence"]
    assert bt.to_settings(replace(k, min_confidence=0.6)).min_confidence == 0.6


def test_classifier_backtest_uses_class_path_without_fit(clf_run, prices, monkeypatch):
    from src.models.direction import LSTMDirectionClassifier
    calls = _count_fits(monkeypatch, LSTMDirectionClassifier)
    b = bt.backtest_run(clf_run, prices, bt.default_knobs())
    assert calls == []
    d = b.description
    assert (d.signal_source, d.target, d.dead_band_used, d.band_k) == ("class", "direction", False, 0.25)
    banded = bt.backtest_run(clf_run, prices, replace(bt.default_knobs(), dead_band=0.03))
    pd.testing.assert_frame_equal(b.ledger, banded.ledger)
    strict = bt.backtest_run(clf_run, prices, replace(bt.default_knobs(), min_confidence=0.9))
    assert (strict.ledger["position"].abs() > 0).sum() <= (b.ledger["position"].abs() > 0).sum()


@pytest.fixture
def mixed(prices, clf_run):
    run = bt.run_comparison(_creq(("garch", "lstm_dir")), prices, model_overrides=TINY,
                            runs={clf_run.request: clf_run})
    return run, bt.leaderboard(run, prices, bt.default_knobs())


def test_mixed_comparison_one_plan_and_reuse(mixed, clf_run):
    run, _ = mixed
    assert run.reused == ("lstm_dir",)
    assert run.result.results["lstm_dir"] is clf_run.scored.result
    plans = {id(r.plan) for r in run.result.results.values()}
    assert all(r.plan == clf_run.scored.plan for r in run.result.results.values()) and plans


def test_failing_classifier_is_isolated(prices, monkeypatch):
    from src.models.direction import RNNDirectionClassifier

    def boom(self, train_df):
        raise RuntimeError("softmax exploded")
    monkeypatch.setattr(RNNDirectionClassifier, "fit", boom)
    run = bt.run_comparison(_creq(("garch", "rnn_dir")), prices, model_overrides=TINY)
    assert "rnn_dir" in run.failed and "garch" in run.result.results


def test_leaderboard_classifier_row(mixed):
    run, lb = mixed
    row = lb.table.loc["lstm_dir"]
    for col in ("rmse", "mae", "mape", "rmse_ratio"):
        assert np.isnan(row[col]), col
    agg = run.result.results["lstm_dir"].aggregate
    assert row["dir_acc"] == agg["dir_acc"]
    for col in ("bal_acc", "log_loss", "flat_share"):
        assert row[col] == agg[col]
        assert np.isnan(lb.table.loc["garch", col])
    assert row["note"] == "direction classifier (band k=0.25, min confidence 0)"
    assert lb.description["min_confidence"] == 0.0
    view = bt.measure_view(lb, "net")
    for label in ("Balanced accuracy", "Log loss", "Flat calls"):
        assert label in view.columns
    csv = bt.leaderboard_csv(lb).splitlines()[0]
    assert "bal_acc" in csv and "flat_share" in csv
    payload = json.loads(bt.comparison_json(lb))
    assert payload["rows"]["lstm_dir"]["rmse"] is None
    assert payload["rows"]["lstm_dir"]["bal_acc"] is not None
