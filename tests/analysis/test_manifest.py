"""Frozen manifest (spec 009 T027; FR-013, FR-014, FR-016; research R5)."""

from __future__ import annotations

import json
import subprocess

import pytest

from src.analysis import manifest as mf
from src.analysis.errors import AnalysisModeError, ManifestError
from src.analysis.manifest import (active_manifest, current_settings, diff_manifest, fingerprint,
                                   freeze, list_manifests)
from src.analysis.settings import load_analysis_settings
from tests.analysis._helpers import set_mode, write_analysis


@pytest.fixture
def settings(tiny):
    return load_analysis_settings()


def test_fingerprint_stable_and_metadata_free(settings):
    block = current_settings(settings)
    shuffled = json.loads(json.dumps(block, sort_keys=False))
    shuffled = dict(reversed(list(shuffled.items())))
    assert fingerprint(block) == fingerprint(shuffled)
    m = freeze(settings)
    assert m.fingerprint == fingerprint(block)
    assert len(m.fingerprint) == 64 and m.short == m.fingerprint[:12]


def test_float_formatting_does_not_change_fingerprint(settings, tiny):
    fp = fingerprint(current_settings(settings))
    path = tiny.dir / "backtest.yaml"
    path.write_text(path.read_text().replace("cost_per_side: 0.001", "cost_per_side: 1.0e-3"))
    assert fingerprint(current_settings(load_analysis_settings())) == fp


@pytest.mark.parametrize(("file", "key", "value"), [
    ("models/garch.yaml", "init_variance", "guideline"),
    ("backtest.yaml", "cost_per_side", 0.002),
    ("validation.yaml", "test_size", 20),
    ("experiment.yaml", "seed", 7),
])
def test_setting_changes_change_fingerprint(settings, tiny, file, key, value):
    fp = fingerprint(current_settings(settings))
    tiny.set(file, key, value)
    assert fingerprint(current_settings(load_analysis_settings())) != fp


@pytest.mark.parametrize("override", [{"comparison_start": "2025-02-01"}, {"price_source": "raw"}])
def test_analysis_changes_change_fingerprint(settings, tiny, override):
    fp = fingerprint(current_settings(settings))
    write_analysis(tiny, **override)
    assert fingerprint(current_settings(load_analysis_settings())) != fp


def test_models_sorted_with_naive_per_group(settings):
    models = current_settings(settings)["models"]
    keys = [(m["key"], m["target"], m["horizon"]) for m in models]
    assert keys == sorted(keys)
    assert ("naive", "log_return", 1) in keys
    assert {m["key"] for m in models} == {"garch", "kalman", "naive"}


def test_freeze_versions(settings, tiny):
    a = freeze(settings)
    folder = settings.outputs.manifests
    path_a = folder / f"manifest-{a.short}.json"
    bytes_a = path_a.read_bytes()
    assert (folder / "ACTIVE").read_text().strip() == a.short
    again = freeze(settings)
    assert again.fingerprint == a.fingerprint
    assert len(list(folder.glob("manifest-*.json"))) == 1

    tiny.set("backtest.yaml", "cost_per_side", 0.002)
    b = freeze(load_analysis_settings())
    assert b.fingerprint != a.fingerprint
    assert len(list(folder.glob("manifest-*.json"))) == 2
    assert path_a.read_bytes() == bytes_a                     # FR-014: never overwritten
    assert active_manifest(folder).fingerprint == b.fingerprint
    assert [m.fingerprint for m in list_manifests(folder)] == [a.fingerprint, b.fingerprint]


def test_active_manifest_errors(settings):
    folder = settings.outputs.manifests
    with pytest.raises(ManifestError, match="no active manifest"):
        active_manifest(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ACTIVE").write_text("deadbeef0000\n")
    with pytest.raises(ManifestError, match="does not exist"):
        active_manifest(folder)


def test_diff_manifest(settings, tiny):
    m = freeze(settings)
    assert diff_manifest(m, settings) == []
    tiny.set("backtest.yaml", "cost_per_side", 0.002)
    tiny.set("models/garch.yaml", "init_variance", "guideline")
    diffs = diff_manifest(m, load_analysis_settings())
    assert "backtest.cost_per_side" in diffs
    assert "models[garch/log_return/1].hyperparams.init_variance" in diffs


def test_prior_holdout_runs_counts_completed_only(settings):
    from src.analysis.manifest import count_completed_runs

    m = freeze(settings)
    assert m.prior_holdout_runs == 0
    runs = settings.outputs.holdout / "runs.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    runs.write_text(json.dumps({"status": "started", "fingerprint": "x"}) + "\n"
                    + json.dumps({"status": "completed", "fingerprint": "x"}) + "\n")
    assert count_completed_runs(settings.outputs.holdout) == 1
    assert count_completed_runs(settings.outputs.holdout, "x") == 1
    assert count_completed_runs(settings.outputs.holdout, "y") == 0


def test_prior_holdout_runs_recorded_outside_fingerprint(settings, tiny):
    runs = settings.outputs.holdout / "runs.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    runs.write_text(json.dumps({"status": "completed", "fingerprint": "other"}) + "\n")
    m = freeze(settings)
    assert m.prior_holdout_runs == 1
    assert m.fingerprint == fingerprint(current_settings(settings))


def test_code_version_unknown_without_git(settings, monkeypatch):
    def fail(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(mf.subprocess, "run", fail)
    assert freeze(settings).code_version == "unknown"


def test_freeze_refuses_in_final_eval(settings, tiny):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        freeze(load_analysis_settings())
    assert not settings.outputs.manifests.exists() or not any(settings.outputs.manifests.iterdir())


def test_corrupt_manifest_detected(settings):
    m = freeze(settings)
    path = settings.outputs.manifests / f"manifest-{m.short}.json"
    raw = json.loads(path.read_text())
    raw["settings"]["seed"] = 999
    path.write_text(json.dumps(raw))
    with pytest.raises(ManifestError, match="corrupt"):
        active_manifest(settings.outputs.manifests)


def test_subprocess_is_used_for_git():
    assert mf.subprocess is subprocess
