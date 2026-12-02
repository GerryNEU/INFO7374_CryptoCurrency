"""Leakage tests for the analysis layer (spec 009 T017, T026, T036; constitution VII).

- The EDA / comparison / freeze paths refuse in final_eval mode before any data access.
- In dev mode, nothing they produce reaches the cutoff, and perturbing post-cutoff source rows
  changes none of their outputs.
- The holdout step never edits configs/data.yaml.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.eda import eda_report, load_eda_series
from src.analysis.errors import AnalysisModeError
from src.analysis.settings import load_analysis_settings
from tests.analysis._helpers import CUTOFF, btc_fetcher, set_mode, synthetic_btc


def perturbed_fetcher():
    frame = synthetic_btc()
    after = frame.index >= pd.Timestamp(CUTOFF)
    frame.loc[after, ["open", "high", "low", "close", "adj_close"]] *= 1.5
    return btc_fetcher(frame)


# ------------------------------------------------------------------------------------- EDA
def test_eda_refuses_in_final_eval_before_any_fetch(tiny, fetcher):
    set_mode(tiny, "final_eval")
    with pytest.raises(AnalysisModeError):
        load_eda_series(load_analysis_settings(), fetcher=fetcher)
    assert fetcher.calls == []


def test_eda_outputs_ignore_post_cutoff_rows(tiny, tmp_path, monkeypatch):
    settings = load_analysis_settings()
    a = eda_report(load_eda_series(settings, fetcher=btc_fetcher()))
    # fresh cache so the perturbed source is really read
    tiny.set("data.yaml", "cache_dir", str(tmp_path / "cache2"))
    b = eda_report(load_eda_series(load_analysis_settings(), fetcher=perturbed_fetcher()))
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key])


# ------------------------------------------------------------------------------ comparison
def test_grid_and_freeze_refuse_in_final_eval_before_any_fetch(tiny, fetcher):
    from src.analysis.comparison import run_grid
    from src.analysis.manifest import freeze

    set_mode(tiny, "final_eval")
    settings = load_analysis_settings()
    with pytest.raises(AnalysisModeError):
        run_grid(settings, fetcher=fetcher)
    with pytest.raises(AnalysisModeError):
        freeze(settings)
    assert fetcher.calls == []


def test_grid_outputs_end_before_cutoff_and_ignore_post_cutoff_rows(tiny, tmp_path):
    from src.analysis.comparison import forecast_leaderboard, run_grid

    a = run_grid(load_analysis_settings(), fetcher=btc_fetcher())
    for g in a.cells.values():
        for r in g.comparison.results.values():
            assert r.records.index.max() < pd.Timestamp(CUTOFF)
    tiny.set("data.yaml", "cache_dir", str(tmp_path / "cache3"))
    b = run_grid(load_analysis_settings(), fetcher=perturbed_fetcher())
    pd.testing.assert_frame_equal(forecast_leaderboard(a), forecast_leaderboard(b))


# --------------------------------------------------------------------------------- holdout
def test_holdout_never_edits_data_yaml(tiny, fetcher):
    from pathlib import Path

    from src.analysis.holdout import run_holdout
    from src.analysis.manifest import freeze
    from tests.analysis._helpers import FIXED_TODAY

    freeze(load_analysis_settings())
    set_mode(tiny, "final_eval")
    path = tiny.dir / "data.yaml"
    before = path.read_bytes()
    run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY, force=True)
    assert path.read_bytes() == before

    src = Path(__file__).resolve().parents[2] / "src" / "analysis"
    for py in src.glob("*.py"):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            if "data.yaml" in line:          # only ever mentioned in messages and docstrings
                assert not any(w in line for w in ("write", "open(", "safe_dump", ".set(")), f"{py}:{n}"
