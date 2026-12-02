"""configs/analysis.yaml parsing (spec 009 T007; contracts/config_schema.md)."""

from __future__ import annotations

from datetime import date

import pytest

from src.analysis.settings import GridCell, load_analysis_settings
from src.data.errors import ConfigError
from tests.analysis._helpers import write_analysis


def test_report_profile_has_the_16_fr010_cells():
    s = load_analysis_settings()
    assert s.profile == "report"
    assert s.asset == "BTC-USD"
    assert len(s.grid) == 16
    h1 = {c for c in s.grid if c.horizon == 1}
    assert len(h1) == 8
    assert {c.model for c in s.grid if c.horizon in (5, 10)} == {"garch", "kalman"}
    assert GridCell("lstm", "price", 1) in s.grid
    assert s.eda_start == date(2014, 9, 17)
    assert s.comparison_start == date(2018, 1, 1)
    assert s.dev_end == date(2026, 5, 31)
    assert s.dev_end_exclusive == date(2026, 6, 1)


def test_diagnostics_and_outputs_root_defaults():
    s = load_analysis_settings()
    assert s.diagnostics_target == "log_return"
    assert s.diagnostics_horizon == 1
    assert s.outputs_root is None


def test_quick_profile_reroots_outputs(tmp_config_dir):
    s = load_analysis_settings("quick")
    root = tmp_config_dir.root
    assert s.outputs_root == root / "data" / "processed" / "quick"
    assert s.outputs.figures == root / "data/processed/quick/reports/figures"
    assert s.outputs.report_out == root / "data/processed/quick/docs/final_report.md"
    assert s.outputs.report_template == root / "docs/report/final_report.template.md"
    report = load_analysis_settings("report")
    assert report.outputs.tables == root / "reports" / "tables"


def test_unknown_profile():
    with pytest.raises(ConfigError, match="analysis.yaml.*profile"):
        load_analysis_settings("nope")


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        ({"surprise": 1}, "surprise"),
        ({"grid": [{"models": ["naive"], "targets": ["price"], "horizons": [1]}]}, "grid"),
        ({"grid": [{"models": ["garch"], "targets": ["price"], "horizons": [7]}]}, "grid"),
        ({"grid": [{"models": ["garch"], "targets": ["price"], "horizons": [1]},
                   {"models": ["garch"], "targets": ["price"], "horizons": [1]}]}, "grid"),
        ({"ljung_box_lags": [10, 5]}, "ljung_box_lags"),
        ({"alpha": 0.5}, "alpha"),
        ({"comparison_start": "2010-01-01"}, "comparison_start"),
        ({"comparison_start": "2026-06-01"}, "comparison_start"),
        ({"adf_regression": {"log_price": "xx", "log_return": "c"}}, "adf_regression"),
        ({"diagnostics": {"target": "volume", "horizon": 1}}, "diagnostics.target"),
        ({"diagnostics": {"target": "log_return", "horizon": 3}}, "diagnostics.horizon"),
    ],
)
def test_bad_values_name_the_key(tmp_config_dir, overrides, key):
    write_analysis(tmp_config_dir, **overrides)
    with pytest.raises(ConfigError) as exc:
        load_analysis_settings()
    assert "analysis.yaml" in str(exc.value)
    assert key in str(exc.value)


def test_profile_may_not_override_outputs(tmp_config_dir):
    content = tmp_config_dir.read("analysis.yaml")
    content["profiles"]["quick"]["outputs"] = {"figures": "x"}
    tmp_config_dir.write("analysis.yaml", content)
    with pytest.raises(ConfigError, match="outputs"):
        load_analysis_settings("quick")
