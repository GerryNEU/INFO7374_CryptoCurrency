"""Table and figure saving (spec 009 T013)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis.artifacts import save_figure, save_table
from src.analysis.labels import RunLabel
from src.analysis.settings import load_analysis_settings

LABEL = RunLabel("BTC-USD", "2020-01-01", "2020-12-31", "descriptive")


@pytest.fixture
def settings():
    return load_analysis_settings()


def test_save_table_writes_csv_and_labelled_markdown(settings):
    df = pd.DataFrame({"a": [1.23456789, np.nan], "b": ["x", "y"]}, index=["r1", "r2"])
    csv_path, md_path = save_table(df, "demo_table", LABEL, settings)
    assert csv_path == settings.outputs.tables / "demo_table.csv"
    md = md_path.read_text()
    first, blank, *rest = md.splitlines()
    assert first == LABEL.render()
    assert blank == ""
    assert rest[0].startswith("|")
    assert "nan" not in md.lower()
    assert "1.235" in md
    csv = pd.read_csv(csv_path, index_col=0, keep_default_na=False)
    assert csv.loc["r2", "a"] == ""


def test_save_table_overwrites(settings):
    save_table(pd.DataFrame({"a": [1]}), "same", LABEL, settings)
    _, md = save_table(pd.DataFrame({"a": [2]}), "same", LABEL, settings)
    import re
    assert re.search(r"\|\s+0\s+\|\s+2\s+\|", md.read_text())


def test_save_figure(settings):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    path = save_figure(fig, "demo_fig", settings)
    assert path == settings.outputs.figures / "demo_fig.png"
    assert path.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)


@pytest.mark.parametrize("name", ["Bad", "with-dash", "a b", "", "x.png"])
def test_bad_names(settings, name):
    with pytest.raises(ValueError):
        save_table(pd.DataFrame({"a": [1]}), name, LABEL, settings)
