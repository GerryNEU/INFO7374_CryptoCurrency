"""Re-running the comparison reproduces its numbers (spec 009 T054; SC-007)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.comparison import forecast_leaderboard, load_grid, run_grid, save_grid
from src.analysis.settings import load_analysis_settings
from src.validation.compare import BASELINE_LABEL
from tests.analysis._helpers import TINY, write_analysis

pytestmark = pytest.mark.slow


def test_grid_is_reproducible(tiny, fetcher, tmp_path):
    write_analysis(tiny, grid=[
        {"models": ["garch", "kalman"], "targets": ["log_return"], "horizons": [1]},
        {"models": ["rnn"], "targets": ["log_return"], "horizons": [1]},
    ])
    settings = load_analysis_settings()
    a = run_grid(settings, fetcher=fetcher, overrides=TINY)
    b = run_grid(settings, fetcher=fetcher, overrides=TINY)
    ga, gb = a.cells[("log_return", 1)], b.cells[("log_return", 1)]
    for label in ("garch", "kalman", BASELINE_LABEL):
        pd.testing.assert_frame_equal(ga.comparison.results[label].records,
                                      gb.comparison.results[label].records, check_exact=True)
        pd.testing.assert_series_equal(ga.comparison.results[label].aggregate,
                                       gb.comparison.results[label].aggregate, check_exact=True)
    pd.testing.assert_series_equal(ga.comparison.results["rnn"].aggregate,
                                   gb.comparison.results["rnn"].aggregate, check_exact=False, rtol=1e-6)

    back = load_grid(save_grid(a, tmp_path / "dev"))
    pd.testing.assert_frame_equal(forecast_leaderboard(back), forecast_leaderboard(a))
