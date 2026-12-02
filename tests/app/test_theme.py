"""The page theme: fixed colours per entity, Plotly template, formatting and HTML escaping."""

from __future__ import annotations

import math

import plotly.graph_objects as go
import plotly.io as pio
import pytest

from src.app import theme as th
from src.models import registry
from src.strategy.compare import BUY_AND_HOLD
from src.validation.compare import BASELINE_LABEL


def test_reference_keys_match_the_layers_that_define_them():
    assert th.NAIVE_KEY == BASELINE_LABEL
    assert th.BUY_HOLD_KEY == BUY_AND_HOLD


def test_every_selectable_model_has_its_own_fixed_colour():
    keys = [s.key for s in registry.selectable()]
    assert set(keys) <= set(th.ENTITY_ORDER)
    colours = [th.series_line(k)["color"] for k in keys]
    assert len(set(colours)) == len(colours)
    # colour follows the entity, not the position in a subset (no repainting when a model is dropped)
    assert th.series_line("lstm") == th.series_line("lstm")
    assert th.series_line("lstm")["color"] == th.SERIES[th.ENTITY_ORDER.index("lstm")]


def test_reference_series_are_neutral_and_unknown_keys_never_get_a_series_hue():
    assert th.series_line(th.NAIVE_KEY)["color"] == th.INK_MUTED
    assert th.series_line(th.BUY_HOLD_KEY)["color"] == th.INK
    assert th.series_line("something_new")["color"] not in th.SERIES


def test_template_is_registered_and_applied():
    assert th.TEMPLATE in pio.templates
    fig = th.style(go.Figure(go.Scatter(x=[1, 2], y=[1, 2])), height=300, ytitle="Y", yformat=".0%")
    assert fig.layout.height == 300
    assert fig.layout.yaxis.title.text == "Y" and fig.layout.yaxis.tickformat == ".0%"
    assert fig.layout.template.layout.plot_bgcolor == th.SURFACE


def test_end_labels_never_overlap_and_skip_missing_values():
    fig = go.Figure()
    th.end_labels(fig, [("a", 1, 1.0), ("b", 1, 1.0), ("c", 1, 1.001), ("d", 1, math.nan), ("e", 1, 2.0)])
    ys = sorted(a.y for a in fig.layout.annotations)
    assert [a.text for a in fig.layout.annotations if a.text == "d"] == []
    assert len(ys) == 4
    gaps = [b - a for a, b in zip(ys, ys[1:])]
    assert min(gaps) >= 0.045 * (2.0 - 1.0) - 1e-12
    assert all(a.font.color == th.INK_MUTED for a in fig.layout.annotations)   # text wears text ink


@pytest.mark.parametrize("value, expected", [(0.0231, "0.0231"), (12345.678, "1.235e+04"),
                                             (None, "n/a"), (math.nan, "n/a"), ("x", "n/a")])
def test_num(value, expected):
    assert th.num(value) == expected


def test_percentages_and_deltas():
    assert th.pct(0.1234) == "12.3%"
    assert th.pct(-0.35, signed=True) == "-35.0%"
    assert th.pct(0.05, signed=True) == "+5.0%"
    assert th.pct(None) == "n/a"
    assert th.pp_delta(0.52, 0.50, against="naive") == "+2.0 pp vs naive"
    assert th.pp_delta(0.5, math.nan, against="naive") is None
    # identical values: a neutral "same as" text that the page shows in grey, never a green arrow
    assert th.pp_delta(-0.352, -0.352, against="B&H") == "same as B&H"
    assert th.diff_delta(-1.118, -1.118, against="B&H") == "same as B&H"
    assert th.delta_color("same as B&H") == "off" and th.delta_color(None) == "off"
    assert th.delta_color("+2.0 pp vs naive", "inverse") == "inverse"
    assert th.delta_arrow("same as B&H") == "off" and th.delta_arrow("+2.0 pp vs naive") == "auto"
    assert th.delta_arrow(None) == "auto"
    assert th.ratio_delta(0.69, against="naive") == "-31.0% vs naive"
    assert th.ratio_delta(None, against="naive") is None
    assert th.diff_delta(-0.4, -1.1, against="buy-and-hold") == "+0.70 vs buy-and-hold"


def test_html_fragments_escape_text():
    html = th.chips(["<b>x</b>", "a & b"], accent=0)
    assert "<b>" not in html and "&lt;b&gt;" in html and "a &amp; b" in html
    assert html.count('class="chip accent"') == 1
    assert "&lt;script&gt;" in th.hero("<script>", "t", "l")
    assert 'class="footer"' in th.footer("x") and 'class="section-label"' in th.section_label("x")
    assert 'class="step"' in th.step_card(1, "t", "b")


def test_number_formatters():
    assert th.fixed(2)(1.23456) == "1.23" and th.fixed(1)(None) == "n/a"
    assert th.count(366.0) == "366" and th.count(12345) == "12,345" and th.count("x") == "n/a"
    assert th.signed_pct(0.0123, 2) == "+1.23%"


def test_sign_colour_marks_gains_and_losses_only():
    assert th.POS_TEXT in th.sign_color(0.1)
    assert th.NEG_TEXT in th.sign_color(-0.1)
    assert th.sign_color(0.0) == "" and th.sign_color(math.nan) == "" and th.sign_color("note") == ""


def test_table_formats_without_touching_values_and_highlights_one_row():
    import pandas as pd
    df = pd.DataFrame({"Total return": [-0.2982, 0.05], "Sharpe": [-0.6286, 1.2], "Note": ["", "x"]},
                      index=["A", "B"])
    sty = th.table(df, cols={"Total return": th.pct, "Sharpe": th.fixed(2)},
                   signed_cols=["Total return"], highlight="B", muted=["A"])
    html = sty.to_html()
    assert "-29.8%" in html and "1.20" in html and "-0.63" in html
    assert th.ROW_HIGHLIGHT in html and th.INK_MUTED in html and th.NEG_TEXT in html
    assert sty.data.equals(df)                                   # raw numbers stay sortable


def test_table_row_formats_apply_per_measure():
    import pandas as pd
    df = pd.DataFrame({"Strategy net": [0.4974, 2.0, 250.0]}, index=["Max drawdown", "Turnover", "Days"])
    html = th.table(df, rows={"Max drawdown": th.pct, "Turnover": th.fixed(1), "Days": th.count}).to_html()
    assert "49.7%" in html and ">2.0<" in html and ">250<" in html


def test_sequential_cells_shade_by_count():
    import pandas as pd
    cm = pd.DataFrame([[0, 5], [10, 20]], index=["down", "up"], columns=["down", "up"])
    html = th.sequential_cells(cm).to_html()
    assert "#f6f7f9" in html and "#2370cd" in html             # empty cell lightest, largest darkest


def test_bar_colours_follow_the_line_colours():
    assert th.bar_color("garch") == th.series_line("garch")["color"]
    assert th.bar_color(th.NAIVE_KEY) not in th.SERIES and th.bar_color(th.BUY_HOLD_KEY) not in th.SERIES
