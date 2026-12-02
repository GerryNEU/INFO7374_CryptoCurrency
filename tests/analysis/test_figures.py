"""Figures (spec 009 T018, T028, T037)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from src.analysis import figures
from src.analysis.eda import load_eda_series, rolling_volatility
from src.analysis.settings import load_analysis_settings


@pytest.fixture
def data(tiny, fetcher):
    return load_eda_series(load_analysis_settings(), fetcher=fetcher)


def _title(fig: Figure) -> str:
    sup = fig._suptitle.get_text() if fig._suptitle else ""
    return sup + " " + " ".join(ax.get_title() for ax in fig.axes)


@pytest.mark.parametrize(("fn", "n_axes"), [("price_chart", 2), ("returns_chart", 1),
                                             ("histogram_qq", 2)])
def test_eda_figures(data, fn, n_axes):
    fig = getattr(figures, fn)(data)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == n_axes
    assert "BTC-USD" in _title(fig) and "2024-01-01..2026-05-31" in _title(fig)
    plt.close(fig)


def test_acf_pacf_and_rolling_vol(data):
    fig = figures.acf_pacf_chart(data.frame["log_return"], title="BTC-USD log returns",
                                 settings=data.settings)
    assert len(fig.axes) == 2 and "BTC-USD" in _title(fig)
    plt.close(fig)
    vol = rolling_volatility(data.frame, data.settings, asset=data.asset)
    fig = figures.rolling_vol_chart(vol)
    assert "BTC-USD" in _title(fig) and "2026-05-31" in _title(fig)
    plt.close(fig)


# ------------------------------------------------------------------------------------- dev
@pytest.fixture
def grid(tiny, fetcher):
    from src.analysis.comparison import run_grid
    return run_grid(load_analysis_settings(), fetcher=fetcher)


def test_forecast_chart(grid):
    result = grid.cells[("log_return", 1)].comparison.results["garch"]
    fig = figures.forecast_chart(result)
    ax = fig.axes[0]
    labels = [line.get_label() for line in ax.get_lines()]
    assert labels[:2] == ["actual", "forecast"]
    assert "interval" in [c.get_label() for c in ax.collections]     # GARCH gives lower/upper
    title = _title(fig)
    assert "garch" in title and "log_return h=1" in title and "walk forward" in title
    plt.close(fig)


def test_equity_chart(grid):
    bt = grid.cells[("log_return", 1)].backtest.results["garch"]
    fig = figures.equity_chart(bt)
    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    assert labels == ["strategy net", "strategy gross", "buy-and-hold net"]
    assert "cost 0.1%/side" in _title(fig)
    plt.close(fig)


# --------------------------------------------------------------------------------- holdout
def test_holdout_vs_wf_chart(tiny, fetcher):
    from src.analysis.comparison import run_grid, save_grid
    from src.analysis.holdout import run_holdout
    from src.analysis.manifest import freeze
    from tests.analysis._helpers import FIXED_TODAY, set_mode

    settings = load_analysis_settings()
    save_grid(run_grid(settings, fetcher=fetcher), settings.outputs.dev)
    freeze(settings)
    set_mode(tiny, "final_eval")
    out = run_holdout(load_analysis_settings(), fetcher=fetcher, today=FIXED_TODAY)
    fig = figures.holdout_vs_wf_chart(out)
    ax = fig.axes[0]
    assert len(ax.patches) == 2 * len(out.comparison)       # one wf + one holdout bar per model
    assert [t.get_text() for t in ax.get_xticklabels()] == list(out.comparison.index)
    assert out.manifest.short in _title(fig)
    plt.close(fig)
