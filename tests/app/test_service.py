"""Service layer of the forecast UI (spec 006, contracts/app_service.md)."""

from __future__ import annotations

import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.app import service
from src.app.errors import UserFacingError
from src.app.service import RunRequest, ValidationIssue
from src.app.settings import load_app_settings
from src.data.errors import DataUnavailableError
from src.models.kalman import KalmanConvergenceWarning, KalmanForecaster
from src.validation import FoldProgress, make_fold_spec, make_folds
from tests.app.conftest import END, START, TINY, make_request
from tests.conftest import FakeFetcher

CUTOFF = date(2026, 6, 1)


def _fields(issues: list[ValidationIssue]) -> list[str]:
    return [i.field for i in issues]


# ----------------------------------------------------------------------------- T015 validation

class _NoFetch:
    def fetch(self, *a, **k):  # pragma: no cover - must never run
        raise AssertionError("validation must not download")


def test_valid_request_has_no_issues():
    assert service.validate_request(make_request()) == []


def test_request_is_hashable_and_resolves_aliases():
    a = make_request(ticker="JPY=X")
    assert a.ticker == "USDJPY=X"
    assert hash(a) == hash(make_request(ticker="USDJPY=X"))
    assert {a: 1}[make_request(ticker="USDJPY=X")] == 1


@pytest.mark.parametrize("kw,field", [
    (dict(start=END, end=START), "dates"),
    (dict(start=END, end=END), "dates"),
    (dict(start=CUTOFF, end=CUTOFF + timedelta(days=60)), "start"),
    (dict(model="naive"), "model"),
    (dict(model="arima"), "model"),
    (dict(horizon=3), "horizon"),
    (dict(scheme="kfold"), "scheme"),
    (dict(target="volatility"), "target"),
    (dict(ticker="AAPL"), "asset"),
])
def test_invalid_inputs(kw, field):
    issues = service.validate_request(make_request(**kw))
    assert field in _fields(issues)
    assert all(i.message for i in issues)


def test_end_after_cutoff_alone_is_valid():
    assert service.validate_request(make_request(end=CUTOFF + timedelta(days=90))) == []


def _minimum(scheme: str, h: int) -> int:
    s = load_app_settings()
    spec = make_fold_spec(h)
    if scheme == "walk_forward":
        return spec.train_size + spec.purge_gap + spec.min_last_test
    return s.quick_split.min_train_rows + max(h, spec.purge_gap) + s.quick_split.min_test_rows


@pytest.mark.parametrize("ticker,calendar", [("BTC-USD", "7d"), ("EURUSD=X", "weekday")])
@pytest.mark.parametrize("scheme", ["walk_forward", "quick_split"])
def test_range_too_short(ticker, calendar, scheme):
    need = _minimum(scheme, 1)
    days = need - 2 if calendar == "7d" else math.floor((need - 2) * 7 / 5)
    issues = service.validate_request(make_request(ticker=ticker, scheme=scheme,
                                                   start=END - timedelta(days=days), end=END))
    assert _fields(issues) == ["dates"]
    assert str(need) in issues[0].message


def test_validation_never_downloads(monkeypatch):
    monkeypatch.setattr(service, "load_series", lambda *a, **k: pytest.fail("downloaded"))
    service.validate_request(make_request(start=END, end=START))
    service.validate_request(make_request(start=CUTOFF, end=CUTOFF + timedelta(days=9)))


# ----------------------------------------------------------------------------- T016 scoring

@pytest.fixture
def btc(fetcher):
    df, quality = service.load_data(make_request(), fetcher=fetcher)
    return df


@pytest.mark.parametrize("h", [1, 5, 10])
def test_quick_plan_is_one_fold(btc, h):
    s = load_app_settings()
    plan = service.plan_summary(make_request(horizon=h), btc)
    assert len(plan.folds) == 1
    f = plan.folds[0]
    assert len(f.purge) >= h
    assert f.test.stop == len(btc)
    assert len(f.test) == max(math.ceil(s.quick_split.test_fraction * len(btc)), s.quick_split.min_test_rows)
    assert f.train.start == 0 and f.train.stop == f.purge.start


def test_walk_forward_plan_matches_validation_config(btc):
    plan = service.plan_summary(make_request(scheme="walk_forward"), btc)
    ref = make_folds(btc.index, make_fold_spec(1))
    assert [f.test for f in plan.folds] == [f.test for f in ref.folds]
    assert plan.spec == ref.spec


@pytest.mark.parametrize("target", ["price", "log_return"])
def test_run_scored_records_and_metrics(btc, target):
    req = make_request(target=target)
    seen: list[FoldProgress] = []
    sf = service.run_scored(req, btc, on_fold=seen.append)
    rec = sf.records
    for col in ["fold", "y_true", "y_pred", "baseline_pred", "scored", "sigma", "lower", "upper"]:
        assert col in rec.columns, col
    assert rec.index.equals(btc.index[sf.plan.folds[0].test])
    assert rec["baseline_pred"].notna().all()
    assert list(sf.metrics.index) == ["model", "naive"]
    assert ("mape" in sf.metrics.columns) == (target == "price")
    assert seen and seen[-1].done == seen[-1].total == 2 * len(sf.plan.folds)


# ----------------------------------------------------------------------------- T017 forward forecast

@pytest.mark.parametrize("model", ["garch", "kalman", "rnn", "lstm"])
@pytest.mark.parametrize("target", ["price", "log_return"])
@pytest.mark.parametrize("h", [1, 5])
def test_forward_forecast(btc, model, target, h):
    req = make_request(model=model, target=target, horizon=h)
    fw = service.run_forward(req, btc, calendar="7d", model_overrides=TINY)
    assert np.isfinite(fw.y_pred)
    for v in (fw.sigma, fw.lower, fw.upper):
        assert v is not None and np.isfinite(v)
    assert fw.lower <= fw.y_pred <= fw.upper
    assert fw.origin_date == fw.fit_end == btc.index[-1]
    assert fw.fit_start == btc.index[0]
    assert fw.target_date == btc.index[-1] + pd.Timedelta(days=h)
    assert fw.calendar_note is None


def test_forward_forecast_weekday_calendar(fetcher):
    # 2026-05-29 is a Friday: one business day later is Monday 2026-06-01 (exchange holidays ignored)
    req = make_request(ticker="EURUSD=X", end=date(2026, 5, 29))
    df, _ = service.load_data(req, fetcher=fetcher)
    assert df.index[-1] == pd.Timestamp("2026-05-29")
    fw = service.run_forward(req, df, calendar="weekday")
    assert fw.target_date == pd.Timestamp("2026-06-01")
    assert fw.calendar_note and "holiday" in fw.calendar_note
    fw5 = service.run_forward(make_request(ticker="EURUSD=X", end=date(2026, 5, 29), horizon=5), df,
                              calendar="weekday")
    assert fw5.target_date == pd.Timestamp("2026-06-05")


# ----------------------------------------------------------------------------- T018 leakage / holdout

def test_end_after_cutoff_is_truncated_everywhere(fetcher):
    req = make_request(end=CUTOFF + timedelta(days=120))
    res = service.run(req, fetcher=fetcher)
    assert res.quality.truncated_by_holdout
    cutoff = pd.Timestamp(CUTOFF)
    assert res.scored.records.index.max() < cutoff
    assert res.forward.origin_date < cutoff
    assert res.forward.fit_end < cutoff
    assert all(c[2] < CUTOFF for c in fetcher.calls)          # nothing at/after the cutoff fetched


def test_start_after_cutoff_is_refused_without_download(fetcher):
    req = make_request(start=CUTOFF + timedelta(days=1), end=CUTOFF + timedelta(days=200))
    with pytest.raises(UserFacingError) as e:
        service.run(req, fetcher=fetcher)
    assert e.value.step == "input"
    assert fetcher.calls == []


def test_final_eval_mode_is_blocked(fetcher, tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    with pytest.raises(UserFacingError) as e:
        service.run(make_request(), fetcher=fetcher)
    assert e.value.step == "config"
    assert fetcher.calls == []


@pytest.mark.parametrize("scheme", ["quick_split", "walk_forward"])
def test_later_rows_do_not_change_earlier_forecasts(btc, scheme):
    req = make_request(scheme=scheme)
    k = 30
    bumped = btc.copy()
    bumped.iloc[-k:, bumped.columns.get_loc("close")] *= 5
    bumped["log_return"] = np.log(bumped["close"]).diff()
    a = service.run_scored(req, btc).records
    b = service.run_scored(req, bumped).records
    first_bumped = btc.index[-k]
    # a bumped row can influence forecasts only from (first_bumped + h rows) on; check strictly before
    before = a.index < first_bumped
    assert before.any()
    pd.testing.assert_series_equal(a.loc[before, "y_pred"], b.loc[before, "y_pred"])
    pd.testing.assert_series_equal(a.loc[before, "baseline_pred"], b.loc[before, "baseline_pred"])


@pytest.mark.parametrize("h", [1, 5, 10])
def test_quick_plan_purge_gap(btc, h):
    f = service.plan_summary(make_request(horizon=h), btc).folds[0]
    assert f.test.start - (f.train.stop - 1) - 1 >= h


# ----------------------------------------------------------------------------- T019 run level

def test_identical_runs_are_identical(fetcher):
    req = make_request(model="lstm", target="price")
    a = service.run(req, fetcher=fetcher, model_overrides=TINY)
    b = service.run(req, fetcher=fetcher, model_overrides=TINY)
    pd.testing.assert_frame_equal(a.scored.records, b.scored.records)
    pd.testing.assert_frame_equal(a.scored.metrics, b.scored.metrics)
    assert a.forward == b.forward


def test_fit_failure_names_model(fetcher, monkeypatch):
    def boom(self, train_df):
        raise RuntimeError("optimizer exploded")
    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    with pytest.raises(UserFacingError) as e:
        service.run(make_request(), fetcher=fetcher)
    assert e.value.step == "fit"
    assert "kalman" in e.value.message


def test_forward_failure_is_forecast_step(fetcher, monkeypatch):
    monkeypatch.setattr(service, "run_forward",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope")))
    with pytest.raises(UserFacingError) as e:
        service.run(make_request(), fetcher=fetcher)
    assert e.value.step == "forecast"
    assert "Traceback" not in e.value.message


def test_model_warnings_become_notes(fetcher, monkeypatch):
    original = KalmanForecaster.fit

    def warn_then_fit(self, train_df):
        warnings.warn("Kalman MLE did not converge (test)", KalmanConvergenceWarning)
        return original(self, train_df)
    monkeypatch.setattr(KalmanForecaster, "fit", warn_then_fit)
    res = service.run(make_request(), fetcher=fetcher)
    assert any("did not converge" in n for n in res.notes)


def test_failing_fetcher_is_data_unavailable():
    f = FakeFetcher(use_fixtures=False)
    f.fail.add("BTC-USD")
    with pytest.raises(UserFacingError) as e:
        service.run(make_request(), fetcher=f)
    assert e.value.step == "data"
    assert "data unavailable" in e.value.message.lower()


def test_empty_provider_frame_is_data_unavailable():
    f = FakeFetcher(frames={"BTC-USD": FakeFetcher(use_fixtures=False)._frame("BTC-USD").iloc[:0]},
                    use_fixtures=False)
    with pytest.raises(UserFacingError) as e:
        service.run(make_request(), fetcher=f)
    assert e.value.step == "data"


class _Stop(BaseException):
    """Stands in for Streamlit's script-control interrupt (a BaseException subclass)."""


def test_store_run_success():
    results: dict = {}
    req = make_request()
    out = service.store_run(results, req, lambda: "RESULT")
    assert out == "RESULT" and results == {req: "RESULT"}


@pytest.mark.parametrize("exc", [_Stop(), UserFacingError("fit", "x"), KeyboardInterrupt()])
def test_store_run_leaves_results_untouched_on_failure(exc):
    old = make_request(model="garch")
    results = {old: "OLD"}

    def run_fn():
        raise exc
    with pytest.raises(type(exc)):
        service.store_run(results, make_request(), run_fn)
    assert results == {old: "OLD"}


def test_stop_during_folds_saves_nothing(fetcher):
    results: dict = {}
    req = make_request(scheme="walk_forward")

    def on_fold(p: FoldProgress) -> None:
        if p.done == 2:
            raise _Stop
    with pytest.raises(_Stop):
        service.store_run(results, req, lambda: service.run(req, fetcher=fetcher, on_fold=on_fold))
    assert results == {}


# ----------------------------------------------------------------------------- page helpers

def test_estimate_folds_close_to_exact(btc):
    req = make_request(scheme="walk_forward")
    est = service.estimate_folds(req)
    exact = len(service.plan_summary(req, btc).folds)
    assert est is not None and abs(est - exact) <= 1
    assert service.estimate_folds(make_request()) == 1
    assert service.estimate_folds(make_request(start=END, end=START)) is None


def test_run_with_preloaded_data_skips_download(fetcher):
    req = make_request()
    data = service.load_data(req, fetcher=fetcher)
    n_calls = len(fetcher.calls)
    res = service.run(req, fetcher=fetcher, data=data)
    assert len(fetcher.calls) == n_calls
    assert res.quality is data[1]


def test_page_hooks_defaults():
    assert service.get_fetcher() is None
    assert service.MODEL_OVERRIDES == {}


# ----------------------------------------------------------------------------- T031 metrics table

@pytest.mark.parametrize("scheme", ["quick_split", "walk_forward"])
def test_metric_ratios_and_same_periods(btc, scheme):
    m = service.run_scored(make_request(scheme=scheme, target="price"), btc).metrics
    assert m.loc["naive", "rmse_ratio"] == pytest.approx(1.0)
    assert m.loc["naive", "mae_ratio"] == pytest.approx(1.0)
    assert m.loc["model", "rmse_ratio"] == pytest.approx(m.loc["model", "rmse"] / m.loc["naive", "rmse"])
    assert m.loc["model", "mae_ratio"] == pytest.approx(m.loc["model", "mae"] / m.loc["naive", "mae"])
    assert m.loc["model", "n_test"] == m.loc["naive", "n_test"]


# ----------------------------------------------------------------------------- 008 T009

def test_scored_forecast_keeps_its_comparison(btc):
    from src.validation.compare import BASELINE_LABEL
    sf = service.run_scored(make_request(), btc)
    assert sf.comparison is not None
    assert sf.comparison.plan == sf.plan
    assert set(sf.comparison.results) == {"kalman", BASELINE_LABEL}
    assert sf.comparison.results["kalman"].records["y_pred"].equals(sf.records["y_pred"])


# ----------------------------------------------------------------------------- spec 010 direction classifiers


def test_classifier_request_target_is_direction():
    a = make_request(model="lstm_dir", target="price")
    b = make_request(model="lstm_dir", target="log_return")
    assert a.target == b.target == "direction"
    assert a == b and hash(a) == hash(b)
    assert make_request(model="lstm", target="price").target == "price"


def test_direction_target_only_for_classifiers():
    assert service.validate_request(make_request(model="rnn_dir")) == []
    issues = service.validate_request(make_request(model="kalman", target="direction"))
    assert _fields(issues) == ["target"]


@pytest.fixture
def clf_run(fetcher):
    return service.run(make_request(model="lstm_dir", horizon=5), fetcher=fetcher, model_overrides=TINY)


def test_classifier_run_has_scores_and_no_forward(clf_run):
    from src.validation import ClassificationResult
    assert clf_run.kind == "classifier"
    assert clf_run.forward is None
    sc = clf_run.scored
    assert isinstance(sc, service.ScoredClassification)
    assert isinstance(sc.result, ClassificationResult)
    assert list(sc.metrics.index) == ["model", "majority", "persistence"]
    for col in ("accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share", "n_scored"):
        assert col in sc.metrics.columns
    assert sc.description.target == "direction"
    assert sc.plan is sc.result.plan
    assert not any("past the end" in n for n in clf_run.notes)


def test_classifier_uses_the_forecaster_plan(fetcher, clf_run):
    df, _ = service.load_data(clf_run.request, fetcher=fetcher)
    plan = service.plan_summary(clf_run.request, df)
    assert clf_run.scored.plan == plan


def test_forecaster_run_kind(fetcher):
    r = service.run(make_request(), fetcher=fetcher)
    assert r.kind == "forecaster" and r.forward is not None


def test_classifier_reuse_when_only_target_changes(fetcher):
    results = {}
    req = make_request(model="rnn_dir", target="price")
    service.store_run(results, req, lambda: service.run(req, fetcher=fetcher, model_overrides=TINY))
    assert make_request(model="rnn_dir", target="log_return") in results
