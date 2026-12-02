"""Look of the forecast page: one light palette, a Plotly template, CSS and value formatting.

Rendering only (no Streamlit import, no model logic). The colours are the validated light-mode
reference palette of the project's data-viz rules: models keep a fixed categorical slot by registry
key (colour follows the entity, never its rank), reference series (actual values, naive baseline,
buy-and-hold) use neutral inks, and the accent blue marks the selected model everywhere.
"""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# ----------------------------------------------------------------------------- palette

INK = "#191919"             # primary text and the "actual" series
INK_MUTED = "#666666"       # axis ticks, legends, secondary text, naive baseline
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
PLANE = "#f6f7f9"           # sidebar and secondary surfaces
ACCENT = "#257de0"          # the selected model
ACCENT_FILL = "rgba(37, 125, 224, 0.14)"
HIGHLIGHT = "#f47230"       # the unscored forward forecast
FONT = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif'  # Inter: config.toml
POS_TEXT = "#006c10"        # gains in tables (text ink, AA contrast on white)
NEG_TEXT = "#b3261e"        # losses in tables
ROW_HIGHLIGHT = "#e9f2fd"   # the best row of a leaderboard

# Fixed categorical order (validated: adjacent CVD ΔE ≥ 11.8, normal-vision ΔE ≥ 20.5 on white).
# Four slots are below 3:1 contrast on white, so charts that use them carry direct labels and the
# page always shows the same numbers in a table.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
ENTITY_ORDER = ("garch", "kalman", "rnn", "lstm", "rnn_dir", "lstm_dir")
NAIVE_KEY = "naive (baseline)"      # src.validation.compare.BASELINE_LABEL
BUY_HOLD_KEY = "buy_and_hold"       # src.strategy.compare.BUY_AND_HOLD
REFERENCE_LINES = {
    NAIVE_KEY: {"color": INK_MUTED, "dash": "dot", "width": 1.5},
    BUY_HOLD_KEY: {"color": INK, "dash": "dash", "width": 1.5},
}


def series_line(key: str) -> dict:
    """Line style for a model or reference series, fixed by its key."""
    if key in REFERENCE_LINES:
        return dict(REFERENCE_LINES[key])
    if key in ENTITY_ORDER:
        return {"color": SERIES[ENTITY_ORDER.index(key)], "width": 2}
    return {"color": INK_MUTED, "width": 2}       # unknown keys are never given a cycled hue


# ----------------------------------------------------------------------------- plotly

TEMPLATE = "forecast_lab"


def _template() -> go.layout.Template:
    axis = {"automargin": True, "showgrid": True, "gridcolor": GRID, "gridwidth": 1, "zeroline": False,
            "showline": True, "linecolor": AXIS, "ticks": "outside", "tickcolor": AXIS, "ticklen": 4,
            "tickfont": {"color": INK_MUTED, "size": 12},
            "title": {"font": {"color": INK_MUTED, "size": 12}, "standoff": 8}}
    return go.layout.Template(layout={
        "font": {"family": FONT, "color": INK, "size": 13},
        "paper_bgcolor": SURFACE, "plot_bgcolor": SURFACE, "colorway": list(SERIES),
        "xaxis": {**axis, "showgrid": False}, "yaxis": axis,
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0,
                   "font": {"color": INK_MUTED, "size": 12}, "bgcolor": "rgba(0,0,0,0)"},
        "hovermode": "x unified",
        "hoverlabel": {"bgcolor": SURFACE, "bordercolor": AXIS, "font": {"color": INK, "family": FONT}},
        "margin": {"l": 8, "r": 8, "t": 40, "b": 8},
    })


pio.templates[TEMPLATE] = _template()

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def style(fig: go.Figure, *, height: int, ytitle: str | None = None,
          yformat: str | None = None, hoverformat: str | None = None) -> go.Figure:
    """Apply the page template, a height, a y-axis title, tick format and hover format."""
    fig.update_layout(template=TEMPLATE, height=height)
    fig.update_yaxes(title_text=ytitle, tickformat=yformat, hoverformat=hoverformat or yformat)
    return fig


REFERENCE_BARS = {NAIVE_KEY: "#b0b0b0", BUY_HOLD_KEY: "#7a7a7a"}


def bar_color(key: str) -> str:
    """Bar fill for a model or reference series (same fixed slot as its line)."""
    return REFERENCE_BARS.get(key) or series_line(key)["color"]


def end_labels(fig: go.Figure, items: Iterable[tuple[str, object, float]], *,
               min_gap: float = 0.045) -> go.Figure:
    """Direct labels at the right end of lines: ``(text, x, y)``; text stays in the muted ink.

    Labels closer than ``min_gap`` of the y-range are pushed apart so they never overlap.
    """
    items = [(t, x, y) for t, x, y in items if y is not None and math.isfinite(y)]
    if not items:
        return fig
    ys = [y for _, _, y in items]
    span = (max(ys) - min(ys)) or abs(ys[0]) or 1.0
    gap = span * min_gap if max(ys) != min(ys) else 0.06 * span
    placed: list[tuple[str, object, float, float]] = []
    for text, x, y in sorted(items, key=lambda i: i[2]):
        shown = y if not placed else max(y, placed[-1][3] + gap)
        placed.append((text, x, y, shown))
    for text, x, _, shown in placed:
        fig.add_annotation(x=x, y=shown, text=text, xanchor="left", yanchor="middle", xshift=6,
                           showarrow=False, font={"color": INK_MUTED, "size": 12})
    fig.update_layout(margin={"r": 130})
    return fig


# ----------------------------------------------------------------------------- formatting

def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def num(x, digits: int = 4) -> str:
    """Significant-digit number, thousands separators; ``n/a`` when missing."""
    return f"{float(x):,.{digits}g}" if _finite(x) else "n/a"


def pct(x, digits: int = 1, *, signed: bool = False) -> str:
    """A fraction as a percentage (0.123 → 12.3%)."""
    if not _finite(x):
        return "n/a"
    return f"{float(x) * 100:{'+' if signed else ''}.{digits}f}%"


def same_as(against: str) -> str:
    """Delta text when a value equals its benchmark (shown grey, with ``delta_color="off"``)."""
    return f"same as {against}"


def pp_delta(a, b, *, against: str, digits: int = 1) -> str | None:
    """Difference of two fractions in percentage points, for ``st.metric`` deltas."""
    if not (_finite(a) and _finite(b)):
        return None
    d = (float(a) - float(b)) * 100
    if abs(d) < 0.5 * 10 ** -digits:
        return same_as(against)
    return f"{d:+.{digits}f} pp vs {against}"


def delta_color(delta: str | None, default: str = "normal") -> str:
    """``st.metric`` colour: grey for a missing or "same as" delta, else ``default``."""
    return "off" if delta is None or delta.startswith("same as") else default


def delta_arrow(delta: str | None) -> str:
    """No arrow on a "same as" delta (it is not a rise)."""
    return "off" if delta is not None and delta.startswith("same as") else "auto"


def ratio_delta(ratio, *, against: str, digits: int = 1) -> str | None:
    """A model/baseline ratio as a relative change (0.69 → "-31.0% vs naive")."""
    if not _finite(ratio):
        return None
    return f"{(float(ratio) - 1.0) * 100:+.{digits}f}% vs {against}"


def diff_delta(a, b, *, against: str, digits: int = 2) -> str | None:
    """Plain difference of two numbers, for ``st.metric`` deltas."""
    if not (_finite(a) and _finite(b)):
        return None
    d = float(a) - float(b)
    if abs(d) < 0.5 * 10 ** -digits:
        return same_as(against)
    return f"{d:+.{digits}f} vs {against}"


def signed_pct(x, digits: int = 1) -> str:
    return pct(x, digits, signed=True)


def fixed(digits: int):
    """Formatter with a fixed number of decimals (``n/a`` when missing)."""
    return lambda x: f"{float(x):,.{digits}f}" if _finite(x) else "n/a"


def count(x) -> str:
    return f"{float(x):,.0f}" if _finite(x) else "n/a"


def sign_color(x) -> str:
    """CSS for a gain (green) or a loss (red); nothing for zero or non-numbers."""
    if not _finite(x) or float(x) == 0:
        return ""
    return f"color: {POS_TEXT}" if float(x) > 0 else f"color: {NEG_TEXT}"


def table(df: pd.DataFrame, *, cols: dict | None = None, rows: dict | None = None,
          signed_cols: Iterable[str] = (), signed_rows: Iterable[str] = (),
          highlight: object | None = None, muted: Iterable[object] = ()):
    """A readable Styler: per-column / per-row formatters, green/red signs, one highlighted row.

    The underlying values are untouched (sorting and downloads still see raw numbers).
    """
    sty = df.style.format(precision=4, na_rep="n/a")
    for col, fmt in (cols or {}).items():
        if col in df.columns:
            sty = sty.format(fmt, subset=[col], na_rep="n/a")
    for row, fmt in (rows or {}).items():
        if row in df.index:
            sty = sty.format(fmt, subset=pd.IndexSlice[[row], :], na_rep="n/a")
    signed_cols = [c for c in signed_cols if c in df.columns]
    if signed_cols:
        sty = sty.map(sign_color, subset=signed_cols)
    signed_rows = [r for r in signed_rows if r in df.index]
    if signed_rows:
        sty = sty.map(sign_color, subset=pd.IndexSlice[signed_rows, :])
    muted = [m for m in muted if m in df.index]
    if (highlight is not None and highlight in df.index) or muted:
        def _row_css(row: pd.Series) -> list[str]:
            if row.name == highlight:
                return [f"background-color: {ROW_HIGHLIGHT}; font-weight: 600"] * len(row)
            if row.name in muted:
                return [f"color: {INK_MUTED}"] * len(row)
            return [""] * len(row)
        sty = sty.apply(_row_css, axis=1)
    return sty


def sequential_cells(df: pd.DataFrame):
    """One-hue (blue) light→dark cell shading for counts, e.g. a confusion matrix."""
    ramp = ["#f6f7f9", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd"]
    top = float(df.to_numpy().max()) if df.size else 0.0

    def _css(x) -> str:
        if not _finite(x) or top <= 0:
            return ""
        i = min(int(float(x) / top * (len(ramp) - 1) + 0.5), len(ramp) - 1)
        ink = SURFACE if i >= 4 else INK
        return f"background-color: {ramp[i]}; color: {ink}"
    return df.style.format(count).map(_css)


# ----------------------------------------------------------------------------- html fragments

def _esc(text: object) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def chips(items: Iterable[str], *, accent: int | None = 0) -> str:
    """A row of rounded labels; ``accent`` is the index drawn in the accent colour (or None)."""
    spans = [f'<span class="chip{" accent" if i == accent else ""}">{_esc(t)}</span>'
             for i, t in enumerate(items)]
    return f'<div class="chips">{"".join(spans)}</div>'


def hero(kicker: str, title: str, lead: str) -> str:
    return (f'<div class="hero"><div class="hero-kicker">{_esc(kicker)}</div>'
            f'<div class="hero-title">{_esc(title)}</div><div class="hero-lead">{_esc(lead)}</div></div>')


def step_card(number: int, title: str, body: str) -> str:
    return (f'<div class="step"><div class="step-n">{number}</div><div class="step-title">{_esc(title)}'
            f'</div><div class="step-body">{_esc(body)}</div></div>')


def section_label(text: str) -> str:
    return f'<div class="section-label">{_esc(text)}</div>'


def footer(text: str) -> str:
    return f'<div class="footer">{_esc(text)}</div>'


CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; }}
.hero {{ padding: 1.3rem 1.6rem 1.2rem; border: 1px solid {GRID}; border-radius: 14px;
  background: linear-gradient(120deg, #eef5fe 0%, {SURFACE} 65%); margin-bottom: 1rem; }}
.hero-kicker {{ font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; color: {ACCENT};
  font-weight: 650; }}
.hero-title {{ font-size: 2rem; font-weight: 750; color: {INK}; line-height: 1.2; margin: .2rem 0 .35rem; }}
.hero-lead {{ color: {INK_MUTED}; font-size: 1rem; max-width: 60rem; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: -.35rem 0 .9rem; }}
.chip {{ font-size: .8rem; padding: .12rem .62rem; border-radius: 999px; background: {PLANE};
  color: #3d3d3d; border: 1px solid #e3e7ec; white-space: nowrap; }}
.chip.accent {{ background: #e9f2fd; color: #1757ac; border-color: #cce3fd; font-weight: 600; }}
.section-label {{ font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: {INK_MUTED};
  font-weight: 650; margin: .9rem 0 .1rem; }}
.step {{ border: 1px solid {GRID}; border-radius: 12px; padding: 1rem 1.1rem; min-height: 11rem;
  background: {SURFACE}; }}
.step-n {{ width: 1.7rem; height: 1.7rem; border-radius: 999px; background: #e9f2fd; color: #1757ac;
  font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: .85rem; }}
.step-title {{ font-weight: 650; margin: .55rem 0 .2rem; color: {INK}; }}
.step-body {{ color: {INK_MUTED}; font-size: .9rem; }}
.footer {{ color: {INK_MUTED}; font-size: .8rem; border-top: 1px solid {GRID}; padding-top: .8rem;
  margin-top: 2.2rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
</style>
"""
