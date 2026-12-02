"""Holdout step (spec 009 T035; FR-015–FR-019, FR-018a; research R6)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from src.analysis import holdout as ho
from src.analysis.comparison import run_grid, save_grid
from src.analysis.errors import ManifestError, ManifestMismatchError
from src.analysis.holdout import (holdout_backtest_table, holdout_metrics_table, holdout_runs,
                                  run_holdout)
from src.analysis.manifest import freeze
from src.analysis.settings import load_analysis_settings
from src.validation.errors import HoldoutModeError, HoldoutReuseWarning
from tests.analysis._helpers import CUTOFF, FIXED_TODAY, btc_fetcher, set_mode, write_analysis


def runs_lines(settings):
    path = settings.outputs.holdout / "runs.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


@pytest.fixture
def frozen(tiny, fetcher):
    """Grid saved and manifest frozen in dev mode, then the mode switched to final_eval."""
    settings = load_analysis_settings()
    save_grid(run_grid(settings, fetcher=fetcher), settings.outputs.dev)
    freeze(settings, grid_source=settings.outputs.dev)
    set_mode(tiny, "final_eval")
    return load_analysis_settings()


# ------------------------------------------------------------------------------- refusals
def test_refuses_in_dev_mode(tiny):
    f = btc_fetcher()
    settings = load_analysis_settings()
    freeze(settings)
    with pytest.raises(HoldoutModeError):
        run_holdout(settings, fetcher=f, today=FIXED_TODAY)
    assert f.calls == [] and runs_lines(settings) == []


def test_refuses_without_manifest(tiny):
    set_mode(tiny, "final_eval")
    f = btc_fetcher()
    settings = load_analysis_settings()
    with pytest.raises(ManifestError):
        run_holdout(settings, fetcher=f, today=FIXED_TODAY)
    assert f.calls == [] and runs_lines(settings) == []


def test_refuses_when_settings_drift(frozen, tiny):
    tiny.set("backtest.yaml", "cost_per_side", 0.002)
    f = btc_fetcher()
    with pytest.raises(ManifestMismatchError) as exc:
        run_holdout(load_analysis_settings(), fetcher=f, today=FIXED_TODAY)
    assert "backtest.cost_per_side" in exc.value.differences
    assert f.calls == [] and runs_lines(frozen) == []


# ----------------------------------------------------------------------------------- runs
def test_matching_run_scores_every_frozen_model(frozen, fetcher):
    out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    assert set(out.results) == {"garch/log_return/1", "kalman/log_return/1", "naive/log_return/1"}
    for r in out.results.values():
        assert r.records.index.min() >= pd.Timestamp(CUTOFF)
        assert r.records.index.max() < pd.Timestamp(FIXED_TODAY)
        assert r.description.evaluation == "final_holdout"
    assert out.reloaded is False and out.forced is False
    assert out.n_completed_runs == 1 and out.total_completed_runs == 1
    assert out.end_exclusive == FIXED_TODAY.isoformat()
    lines = runs_lines(frozen)
    assert [x["status"] for x in lines] == ["started", "completed"]
    done = lines[1]
    assert done["run_id"] == f"{out.manifest.short}/run-001"
    assert len(done["fingerprint"]) == 64
    assert done["end_exclusive"] == "2026-10-01"
    assert done["holdout_start"] == "2026-06-01" and done["holdout_end"] == "2026-09-30"
    assert set(done["n_scored"]) == set(out.results)
    assert (frozen.outputs.holdout / done["results_dir"] / "summary.json").is_file()
    assert lines[0]["results_dir"] is None and lines[0]["n_scored"] is None
    assert set(out.backtests) == set(out.results)


def test_second_call_reloads_without_data(frozen, fetcher):
    first = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    f2 = btc_fetcher()
    second = run_holdout(frozen, fetcher=f2, today=FIXED_TODAY)
    assert second.reloaded is True and f2.calls == []
    assert len(runs_lines(frozen)) == 2
    pd.testing.assert_frame_equal(second.comparison, first.comparison)
    for k in first.results:
        pd.testing.assert_frame_equal(second.results[k].records, first.results[k].records,
                                      check_freq=False)
        pd.testing.assert_frame_equal(second.backtests[k].summary, first.backtests[k].summary)


def test_forced_rerun(frozen, fetcher):
    run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HoldoutReuseWarning)      # must not escape to the caller
        out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY, force=True)
    assert out.forced is True and out.reloaded is False
    assert out.run_id.endswith("run-002")
    assert out.n_completed_runs == 2
    assert runs_lines(frozen)[-1]["forced"] is True


def test_first_run_of_second_manifest_is_not_forced(frozen, tiny, fetcher):
    run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    set_mode(tiny, "dev")
    tiny.set("models/garch.yaml", "init_variance", "guideline")
    second = freeze(load_analysis_settings())
    assert second.prior_holdout_runs == 1
    set_mode(tiny, "final_eval")
    out = run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    assert out.forced is False
    assert out.total_completed_runs == 2 and out.n_completed_runs == 1
    assert out.frozen_after_holdout is True


def test_crash_leaves_incomplete_run_that_is_not_reloaded(frozen, fetcher, monkeypatch):
    real = ho._save_results

    def crash(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(ho, "_save_results", crash)
    with pytest.raises(RuntimeError, match="disk full"):
        run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    monkeypatch.setattr(ho, "_save_results", real)
    out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    assert out.reloaded is False and out.forced is False
    assert out.run_id.endswith("run-002")
    runs = holdout_runs(frozen.outputs.holdout)
    assert [r.status for r in runs] == ["started", "completed"]


def test_one_model_failing_is_recorded(frozen, fetcher, monkeypatch):
    from src.models.kalman import KalmanForecaster

    def boom(self, train_df):
        raise RuntimeError("kalman broke")

    monkeypatch.setattr(KalmanForecaster, "fit", boom)
    out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    assert "kalman broke" in out.failed["kalman/log_return/1"]
    assert {"garch/log_return/1", "naive/log_return/1"} <= set(out.results)
    assert runs_lines(frozen)[-1]["status"] == "completed"


# --------------------------------------------------------------------------- comparison
def test_comparison_joins_walk_forward_when_fingerprints_match(frozen, fetcher):
    out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    assert out.comparison_note is None
    assert {"rmse_wf", "rmse_holdout"} <= set(out.comparison.columns)
    assert np.isfinite(out.comparison["rmse_wf"]).all()
    assert np.isfinite(out.comparison["rmse_holdout"]).all()


def test_comparison_empty_with_stale_grid(tiny, fetcher):
    settings = load_analysis_settings()
    save_grid(run_grid(settings, fetcher=fetcher), settings.outputs.dev)    # grid with old settings
    tiny.set("models/garch.yaml", "min_train_obs", 200)
    freeze(load_analysis_settings())
    set_mode(tiny, "final_eval")
    out = run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    assert out.comparison["rmse_wf"].isna().all()
    assert "different settings" in out.comparison_note


def test_comparison_empty_without_grid(tiny, fetcher):
    freeze(load_analysis_settings())
    set_mode(tiny, "final_eval")
    out = run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    assert out.comparison["rmse_wf"].isna().all()
    assert "no saved development grid" in out.comparison_note


def test_horizon_10_short_holdout(tiny, fetcher):
    write_analysis(tiny, grid=[{"models": ["garch"], "targets": ["log_return"], "horizons": [10]}])
    freeze(load_analysis_settings())
    set_mode(tiny, "final_eval")
    out = run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    n = runs_lines(load_analysis_settings())[-1]["n_scored"]["garch/log_return/10"]
    assert 0 < n <= 122
    assert not out.failed


def test_tables(frozen, fetcher):
    out = run_holdout(frozen, fetcher=fetcher, today=FIXED_TODAY)
    m = holdout_metrics_table(out)
    assert set(m["model"]) == {"garch", "kalman", "naive"}
    b = holdout_backtest_table(out)
    assert {"total_return_net", "total_return_gross", "buy_hold_total_return_net"} <= set(b.columns)
