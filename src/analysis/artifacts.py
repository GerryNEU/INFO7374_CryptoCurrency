"""Saving report tables and figures (spec 009 FR-008, FR-009; research R7)."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.analysis.labels import RunLabel
from src.analysis.settings import AnalysisSettings

__all__ = ["save_table", "save_figure", "table_markdown"]

_NAME = re.compile(r"^[a-z0-9_]+$")
DPI = 150


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"artifact name must match ^[a-z0-9_]+$, got {name!r}")


def table_markdown(df: pd.DataFrame, label: RunLabel) -> str:
    """The label line, a blank line, then the table; NaN renders as an empty cell."""
    shown = df.astype(object).where(df.notna(), None)
    body = shown.to_markdown(floatfmt=".4g", missingval="")
    return f"{label.render()}\n\n{body}\n"


def save_table(df: pd.DataFrame, name: str, label: RunLabel, settings: AnalysisSettings
               ) -> tuple[Path, Path]:
    """Write ``<tables>/<name>.csv`` and ``<tables>/<name>.md``; return both paths."""
    _check_name(name)
    folder = settings.outputs.tables
    folder.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = folder / f"{name}.csv", folder / f"{name}.md"
    df.to_csv(csv_path, float_format="%.10g", date_format="%Y-%m-%d", na_rep="")
    md_path.write_text(table_markdown(df, label), encoding="utf-8")
    return csv_path, md_path


def save_figure(fig: Figure, name: str, settings: AnalysisSettings) -> Path:
    """Write ``<figures>/<name>.png`` at 150 dpi and close the figure."""
    _check_name(name)
    folder = settings.outputs.figures
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path
