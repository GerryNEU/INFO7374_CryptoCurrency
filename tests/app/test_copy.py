"""Shared texts (spec 013, contracts/views.md copy.py): one definition used by both front ends."""

import ast
from pathlib import Path

from src.app import copy
from src.models import registry

PAGE = Path(__file__).resolve().parents[2] / "src" / "app" / "streamlit_app.py"
SHARED = ("TARGET_LABELS", "SHOWN_TARGETS", "SCHEME_LABELS", "METRIC_LABELS", "SIGNAL_LABELS", "FILL_LABELS",
          "SUMMARY_COLUMNS", "STALE", "MODEL_NOTES", "HOW_TO_READ", "PCT_MEASURES", "SIGNED_MEASURES",
          "CLASS_SCORE_LABELS", "CLASS_NAMES", "COUNT_ROWS", "LANDING_STEPS")


def test_streamlit_page_imports_instead_of_redefining():
    # The page script runs main() on import, so the check reads its source.
    tree = ast.parse(PAGE.read_text())
    assigned = {t.id for node in tree.body if isinstance(node, ast.Assign)
                for t in node.targets if isinstance(t, ast.Name)}
    assert not assigned & set(SHARED)
    imported = {a.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "src.app.copy"
                for a in node.names}
    assert imported >= {n for n in SHARED if n in PAGE.read_text()}


def test_every_selectable_model_has_a_note():
    assert {s.key for s in registry.selectable()} <= set(copy.MODEL_NOTES)


def test_how_to_read_sections():
    assert set(copy.HOW_TO_READ) == {"forecast", "backtest", "compare"}
    assert all(copy.HOW_TO_READ.values())


def test_copy_is_plain_data():
    src = Path(copy.__file__).read_text()
    assert "import streamlit" not in src and "plotly" not in src


def test_every_measure_label_has_a_hover_definition():
    from src.app.backtesting import CLASS_LABELS, FORECAST_LABELS, MEASURE_LABELS
    from src.app.findings import COLUMN_FORMATS
    from src.app.views import summary_rows
    labels = {*copy.METRIC_LABELS.values(), *copy.CLASS_SCORE_LABELS.values(), *MEASURE_LABELS.values(),
              *FORECAST_LABELS.values(), *CLASS_LABELS.values(), *summary_rows().values(),
              *(label for label, _ in COLUMN_FORMATS.values())} - {"Status"}
    missing = sorted(label for label in labels if not copy.metric_help(label))
    assert not missing


def test_leaderboard_suffixes_reuse_the_base_definition():
    assert copy.metric_help("Sharpe (net)").startswith(copy.METRIC_HELP["Sharpe"])
    assert copy.metric_help("Sharpe (net)").endswith("(After costs.)")
    assert copy.metric_help("Turnover (gross)").endswith("(Before costs.)")
    assert copy.metric_help("Bitcoin") is None
