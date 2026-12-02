"""Analysis-layer errors (spec 009 T005)."""

from __future__ import annotations

from src.analysis.errors import AnalysisModeError, ManifestError, ManifestMismatchError, ReportError
from src.data.errors import HoldoutViolationError


def test_mode_error_is_a_holdout_violation():
    assert issubclass(AnalysisModeError, HoldoutViolationError)


def test_mismatch_lists_differences():
    err = ManifestMismatchError(["backtest.cost_per_side", "seed"])
    assert isinstance(err, ManifestError)
    assert err.differences == ["backtest.cost_per_side", "seed"]
    assert "backtest.cost_per_side" in str(err) and "seed" in str(err)


def test_report_error_lists_missing():
    err = ReportError(["table:eda_summary", "figure:x.png"])
    assert err.missing == ["table:eda_summary", "figure:x.png"]
    assert "eda_summary" in str(err)
