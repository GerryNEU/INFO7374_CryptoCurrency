"""Report block and CSV/JSON exports (spec 006, FR-020/021/022, SC-005, research R11-R12)."""

from __future__ import annotations

import io
import json
import subprocess
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.app import report, service
from src.app.service import RunRequest
from src.models import registry
from tests.app.conftest import TINY, make_request
from tests.conftest import FakeFetcher

KEYS = ["asset", "asset_name", "asset_class", "calendar", "model", "model_label", "model_config",
        "target", "horizon", "requested_start", "requested_end", "actual_start", "actual_end",
        "n_rows", "truncated_by_holdout", "scheme", "fold_spec", "n_folds", "dropped_last", "seed",
        "evaluation_mode", "price_source", "forward", "code_version", "generated_at"]
CUTOFF = date(2026, 6, 1)


@pytest.fixture
def result(fetcher):
    return service.run(make_request(model="kalman", target="price", horizon=5), fetcher=fetcher)


# ----------------------------------------------------------------------------- T029 build_report

def test_report_has_every_field(result):
    r = result.report
    assert list(r) == KEYS
    req, q = result.request, result.quality
    assert r["asset"] == "BTC-USD" and r["asset_name"] == "Bitcoin"
    assert r["asset_class"] == "crypto" and r["calendar"] == "7d"
    assert r["model"] == "kalman" and r["model_label"] == registry.get("kalman").label
    assert r["model_config"] == registry.model_config("kalman")
    assert (r["target"], r["horizon"]) == ("price", 5)
    assert r["requested_start"] == req.start.isoformat() and r["requested_end"] == req.end.isoformat()
    assert r["actual_start"] == q.actual_start.isoformat() and r["actual_end"] == q.actual_end.isoformat()
    assert r["n_rows"] == q.n_rows and r["truncated_by_holdout"] is False
    assert r["scheme"] == "quick_split" and r["n_folds"] == 1
    assert r["fold_spec"]["purge_gap"] >= 5
    assert r["seed"] == 42
    assert r["evaluation_mode"] == "development" and r["price_source"] == "corrected"
    fw = r["forward"]
    assert fw["origin_date"] == result.forward.origin_date.date().isoformat()
    assert fw["target_date"] == result.forward.target_date.date().isoformat()
    assert fw["fit_start"] and fw["fit_end"] and "calendar_note" in fw
    assert r["code_version"] and r["generated_at"]


def test_walk_forward_report(fetcher):
    r = service.run(make_request(scheme="walk_forward"), fetcher=fetcher).report
    assert r["scheme"] == "walk_forward" and r["n_folds"] > 1


def test_code_version_fallback(monkeypatch):
    def broken(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", broken)
    assert report.code_version() == "unknown"


def test_report_json_reproduces_the_run(fetcher, result):
    """SC-005: the report alone is enough to rerun and get the same numbers."""
    r = json.loads(report.report_json(result))["report"]
    again = service.run(RunRequest(ticker=r["asset"], start=r["requested_start"], end=r["requested_end"],
                                   model=r["model"], target=r["target"], horizon=r["horizon"],
                                   scheme=r["scheme"]), fetcher=FakeFetcher(use_fixtures=False))
    pd.testing.assert_frame_equal(again.scored.metrics, result.scored.metrics)
    assert again.forward.y_pred == result.forward.y_pred


# ----------------------------------------------------------------------------- T030 exports

def _csv(res) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(report.forecasts_csv(res)), parse_dates=["date"])


def test_forecasts_csv(result):
    df = _csv(result)
    assert list(df.columns) == ["date", "kind", "fold", "y_true", "y_pred", "sigma", "lower", "upper",
                                "baseline_pred"]
    scored, forward = df[df["kind"] == "scored"], df[df["kind"] == "forward"]
    assert len(scored) == len(result.scored.records) and len(forward) == 1
    assert scored["date"].tolist() == list(result.scored.records.index)
    f = forward.iloc[0]
    assert f["date"] == result.forward.target_date
    assert np.isclose(f["y_pred"], result.forward.y_pred)
    assert pd.isna(f["y_true"]) and pd.isna(f["fold"]) and pd.isna(f["baseline_pred"])


def test_forecasts_csv_without_intervals(fetcher, monkeypatch):
    # a model that returns only y_pred leaves the interval columns empty
    res = service.run(make_request(), fetcher=fetcher)
    rec = res.scored.records.drop(columns=["sigma", "lower", "upper"])
    stripped = service.RunResult(res.request, service.ScoredForecast(rec, res.scored.metrics, res.scored.plan,
                                                                     res.scored.description),
                                 service.ForwardForecast(**{**res.forward.__dict__, "sigma": None,
                                                            "lower": None, "upper": None}),
                                 res.report, res.quality, res.notes)
    df = _csv(stripped)
    assert df[["sigma", "lower", "upper"]].isna().all().all()


def test_report_json(result):
    raw = report.report_json(result)
    doc = json.loads(raw.decode("utf-8"))
    assert list(doc) == ["report", "metrics", "data_quality", "notes"]
    assert doc["report"]["requested_start"] == result.request.start.isoformat()
    rows = {m["row"]: m for m in doc["metrics"]}
    assert set(rows) == {"model", "naive"}
    assert np.isclose(rows["model"]["rmse"], result.scored.metrics.loc["model", "rmse"])
    assert isinstance(doc["notes"], list)


# ----------------------------------------------------------------------------- T036 data quality

def test_data_quality_lists_corrections_and_truncation():
    base = FakeFetcher(use_fixtures=False)._frame("BTC-USD").copy()
    spike_day = pd.Timestamp("2025-03-10")
    i = base.index.get_loc(spike_day)
    c = base.columns.get_loc("close")
    base.iloc[i, c] *= 3.0                                       # one-day spike ...
    base.iloc[i + 1, c] = base.iloc[i - 1, c]                    # ... that fully reverses next day
    f = FakeFetcher(frames={"BTC-USD": base}, use_fixtures=False)
    res = service.run(make_request(end=CUTOFF + timedelta(days=40)), fetcher=f)
    dq = json.loads(report.report_json(res))["data_quality"]
    assert dq["n_rows"] == res.quality.n_rows
    assert dq["truncated_by_holdout"] is True
    assert dq["actual_end"] == (CUTOFF - timedelta(days=1)).isoformat()
    assert any(c["date"] == "2025-03-10" and c.get("rule") for c in dq["corrected"])
    assert isinstance(dq["dropped"], list)


# ----------------------------------------------------------------------------- spec 010 classifier report


@pytest.fixture
def clf_result(fetcher):
    return service.run(make_request(model="rnn_dir", horizon=5), fetcher=fetcher, model_overrides=TINY)


def test_classifier_report(clf_result):
    r = clf_result.report
    assert r["target"] == "direction" and r["model"] == "rnn_dir"
    assert "forward" not in r
    assert r["band_k"] == 0.25
    assert len(r["bands"]) == r["n_folds"]
    c = r["classification"]
    assert set(c["scores"]) == {"model", "majority", "persistence"}
    assert set(c["scores"]["model"]) >= {"accuracy", "bal_acc", "macro_f1", "log_loss", "dir_acc", "flat_share"}
    assert np.array(c["confusion"]).shape == (3, 3)
    assert isinstance(c["collapsed"], bool)
    assert set(c["class_counts"][0]) == {"fold", "n_train_down", "n_train_flat", "n_train_up",
                                         "n_test_down", "n_test_flat", "n_test_up"}
    json.loads(report.report_json(clf_result))


def test_classifier_csv(clf_result):
    frame = pd.read_csv(io.BytesIO(report.forecasts_csv(clf_result)))
    assert list(frame.columns) == ["date", "fold", "move", "band", "y_true", "p_down", "p_flat", "p_up",
                                   "y_class", "base_majority", "base_persistence"]
    assert len(frame) == len(clf_result.scored.result.records)
