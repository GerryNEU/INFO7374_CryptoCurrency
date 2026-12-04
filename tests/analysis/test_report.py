"""Report rendering (spec 009 T042; FR-020, FR-021; research R10)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.artifacts import save_table
from src.analysis.errors import ReportError
from src.analysis.labels import RunLabel
from src.analysis.manifest import freeze
from src.analysis.report import IMAGE_LINK, TABLE_MARKER, render_report
from src.analysis.settings import load_analysis_settings

ROOT = Path(__file__).resolve().parents[2]
LABEL = RunLabel("BTC-USD", "2020-01-01", "2020-12-31", "descriptive")

# contracts/notebooks.md "Expected figures and tables": every name the report template may use.
ALLOWED_TABLES = {
    "eda_summary", "eda_stationarity", "eda_ljung_box", "eda_arch_lm",
    "dev_forecast_leaderboard", "dev_backtest_net", "dev_backtest_gross", "dev_failures",
    "dev_garch_params", "dev_garch_diagnostics", "dev_kalman_diagnostics",
    "holdout_forecast_metrics", "holdout_vs_walk_forward", "holdout_backtest",
    # spec 011: volatility-forecast evaluation (src/analysis/volatility.py)
    "dev_volatility_btc", "dev_volatility_summary",
    # spec 012: position sizing (src/analysis/sizing.py)
    "dev_sizing_btc_h1",
    # spec 015: significance, interval calibration and cost sensitivity (src/analysis/significance.py)
    "dev_dm", "dev_coverage", "dev_break_even", "holdout_dm", "holdout_coverage",
}
UI_SCREENSHOTS = {"overview", "forecast", "forecast-night", "backtest", "classifier", "compare", "models", "findings"}
ALLOWED_FIGURES = re.compile(
    r"^(eda_(price|returns|hist_qq|acf_returns|acf_sq_returns|rolling_vol)"
    r"|dev_volatility_btc_h1"
    r"|dev_cost_sensitivity_h1"
    r"|dev_(forecast|equity)_[a-z]+_(price|log_return)_h1"
    r"|holdout_(forecast|equity)_[a-z]+_(price|log_return)_h(1|5|10)"
    r"|holdout_vs_wf_rmse)$")


@pytest.fixture
def settings(tiny, tmp_path):
    template = tmp_path / "template.md"
    template.write_text("# Report\n\n<!-- table:demo -->\n\n![fig](../reports/figures/demo.png)\n\n"
                        "## Holdout\n\n<!-- holdout:meta -->\n")
    content = tiny.read("analysis.yaml")
    content["outputs"]["report_template"] = str(template)
    tiny.write("analysis.yaml", content)
    return load_analysis_settings()


def _complete_run(settings, fp: str, forced: bool = False, n: int = 1) -> None:
    runs = settings.outputs.holdout / "runs.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    with runs.open("a") as fh:
        rec = {"run_id": f"{fp[:12]}/run-{n:03d}", "fingerprint": fp, "status": "completed",
               "forced": forced, "ts": "2026-10-01T00:00:00+00:00", "models": [],
               "holdout_start": "2026-06-01", "holdout_end": "2026-09-30",
               "end_exclusive": "2026-10-01", "n_scored": {}, "failed": {}, "results_dir": "x"}
        fh.write(json.dumps(rec) + "\n")


def _fill(settings):
    save_table(pd.DataFrame({"a": [1.5]}), "demo", LABEL, settings)
    fig_dir = settings.outputs.figures
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "demo.png").write_bytes(b"\x89PNG")
    m = freeze(settings)
    _complete_run(settings, m.fingerprint)
    return m


def test_render_replaces_markers(settings):
    m = _fill(settings)
    out = render_report(settings)
    assert out == settings.outputs.report_out
    text = out.read_text()
    assert LABEL.render() in text and "1.5" in text
    assert m.short in text and m.fingerprint in text
    assert "1 completed, not forced" in text
    assert "across all manifests:** 1" in text
    assert "<!--" not in text
    assert "frozen after the holdout" not in text


def test_meta_warns_when_frozen_after_holdout(settings, tiny):
    m = _fill(settings)
    tiny.set("backtest.yaml", "cost_per_side", 0.002)
    s2 = load_analysis_settings()
    m2 = freeze(s2)                      # prior_holdout_runs == 1
    _complete_run(s2, m2.fingerprint, forced=False)
    text = render_report(s2).read_text()
    assert m2.short in text and "frozen after the holdout had been seen" in text
    assert "across all manifests:** 2" in text


def test_forced_flag_shown(settings):
    m = _fill(settings)
    _complete_run(settings, m.fingerprint, forced=True, n=2)
    assert "includes a forced re-run" in render_report(settings).read_text()


def test_all_missing_items_reported_at_once(settings):
    with pytest.raises(ReportError) as exc:
        render_report(settings)
    missing = exc.value.missing
    assert "table:demo" in missing
    assert "figure:../reports/figures/demo.png" in missing
    assert any(x.startswith("holdout:manifest") for x in missing)
    assert not settings.outputs.report_out.exists()


def _cli(tiny, profile: str):
    env = {**os.environ, "INFO7374_CONFIG_DIR": str(tiny.dir)}
    return subprocess.run([sys.executable, "-m", "src.analysis.report", "--profile", profile],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)


def test_cli_exit_codes(settings, tiny):
    res = _cli(tiny, "report")
    assert res.returncode == 1 and "table:demo" in res.stderr
    _fill(settings)
    res = _cli(tiny, "report")
    assert res.returncode == 0, res.stderr
    assert "wrote" in res.stdout


def test_template_uses_only_contract_names():
    text = (ROOT / "docs" / "report" / "final_report.template.md").read_text()
    tables = set(TABLE_MARKER.findall(text))
    assert tables and tables <= ALLOWED_TABLES, tables - ALLOWED_TABLES
    links = IMAGE_LINK.findall(text)
    # UI screenshots (spec 014, section 8) live under docs/ui/real/; every other image is an analysis figure.
    screenshots = [Path(link).stem for link in links if link.startswith("ui/real/")]
    figures = [Path(link).stem for link in links if not link.startswith("ui/real/")]
    assert figures
    for name in figures:
        assert ALLOWED_FIGURES.match(name), name
    assert set(screenshots) <= UI_SCREENSHOTS, set(screenshots) - UI_SCREENSHOTS
    assert "<!-- holdout:meta -->" in text
