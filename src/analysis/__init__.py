"""BTC analysis, frozen-model holdout run and report assembly (spec 009).

Layer rule: this package imports from ``src.data``, ``src.models.registry``, ``src.validation`` and
``src.strategy``; it never imports ``src.app``. Only notebooks and tests import it.
Public API: specs/009-btc-analysis-report/contracts/analysis_api.md.
"""

from __future__ import annotations

from src.analysis.artifacts import save_figure, save_table
from src.analysis.comparison import (GridGroup, GridRun, backtest_leaderboard, failures_table,
                                     forecast_leaderboard, grid_label, label_key, load_grid,
                                     progress_printer, run_grid, save_grid)
from src.analysis.diagnostics import (GarchDiagnostics, KalmanDiagnostics, diagnostics_label,
                                      diagnostics_table, fit_for_diagnostics, garch_params_table)
from src.analysis.eda import EdaData, eda_report, load_eda_series, rolling_volatility, squared_returns
from src.analysis.errors import AnalysisModeError, ManifestError, ManifestMismatchError, ReportError
from src.analysis.figures import (acf_pacf_chart, equity_chart, forecast_chart, histogram_qq,
                                  holdout_vs_wf_chart, price_chart, returns_chart, rolling_vol_chart)
from src.analysis.guard import require_dev_mode
from src.analysis.holdout import (HoldoutOutcome, HoldoutRunRecord, holdout_backtest_table,
                                  holdout_label, holdout_metrics_table, holdout_runs, load_holdout,
                                  run_holdout)
from src.analysis.labels import RunLabel, costs_text
from src.analysis.manifest import (FrozenManifest, active_manifest, current_settings, diff_manifest,
                                   fingerprint, freeze, list_manifests)
from src.analysis.settings import AnalysisSettings, GridCell, load_analysis_settings
from src.analysis.stats import (ReturnSummary, TestResult, acf_pacf, adf_test, arch_lm, jarque_bera,
                                kpss_test, ljung_box, return_summary, stationarity_table, tests_frame)



def render_report(settings: AnalysisSettings | None = None):
    """Render the final report (see ``src.analysis.report.render_report``).

    Imported lazily so ``python -m src.analysis.report`` does not import the module twice.
    """
    from src.analysis.report import render_report as _render
    return _render(settings)


__all__ = [
    "AnalysisModeError", "AnalysisSettings", "EdaData", "GridCell", "ManifestError",
    "ManifestMismatchError", "ReportError", "ReturnSummary", "RunLabel", "TestResult",
    "acf_pacf", "acf_pacf_chart", "adf_test", "arch_lm", "costs_text", "eda_report", "equity_chart",
    "forecast_chart", "histogram_qq", "holdout_vs_wf_chart", "jarque_bera", "kpss_test",
    "ljung_box", "load_analysis_settings", "load_eda_series", "price_chart", "require_dev_mode",
    "return_summary", "returns_chart", "rolling_vol_chart", "rolling_volatility", "save_figure",
    "save_table", "squared_returns", "stationarity_table", "tests_frame",
    # US2
    "FrozenManifest", "GarchDiagnostics", "GridGroup", "GridRun", "KalmanDiagnostics",
    "active_manifest", "backtest_leaderboard", "current_settings", "diagnostics_table",
    "diff_manifest", "failures_table", "fingerprint", "fit_for_diagnostics", "forecast_leaderboard",
    "freeze", "garch_params_table", "list_manifests", "load_grid", "progress_printer", "run_grid",
    "save_grid", "grid_label", "label_key", "diagnostics_label",
    # US3, US4
    "HoldoutOutcome", "HoldoutRunRecord", "holdout_backtest_table", "holdout_label",
    "holdout_metrics_table", "holdout_runs", "load_holdout", "run_holdout", "render_report",
]
