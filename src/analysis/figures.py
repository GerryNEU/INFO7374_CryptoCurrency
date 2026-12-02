"""Static figures for the notebooks and the report (spec 009; research R8).

Each function returns a matplotlib ``Figure``; nothing is shown or saved here (see
``artifacts.save_figure``). Titles carry the asset and date range so a saved image stands alone.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats as sps
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

__all__ = ["price_chart", "returns_chart", "histogram_qq", "acf_pacf_chart", "rolling_vol_chart",
           "forecast_chart", "equity_chart", "holdout_vs_wf_chart"]


def _span(index: pd.Index) -> str:
    return f"{pd.Timestamp(index[0]).date()}..{pd.Timestamp(index[-1]).date()}"


def price_chart(data) -> Figure:
    """Close price on linear and log scales."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    close = data.frame["close"]
    a1.plot(close.index, close.to_numpy(), lw=0.8)
    a1.set_ylabel("close (USD)")
    a2.plot(close.index, close.to_numpy(), lw=0.8)
    a2.set_yscale("log")
    a2.set_ylabel("close (log scale)")
    fig.suptitle(f"{data.asset} close price, {_span(close.index)} ({data.price_source})")
    fig.tight_layout()
    return fig


def returns_chart(data) -> Figure:
    r = data.frame["log_return"]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(r.index, r.to_numpy(), lw=0.5)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("daily log return")
    ax.set_title(f"{data.asset} daily log returns, {_span(r.index)}")
    fig.tight_layout()
    return fig


def histogram_qq(data) -> Figure:
    """Return histogram with a same-mean/same-variance normal curve, and a normal QQ plot."""
    r = data.frame["log_return"].dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.hist(r.to_numpy(), bins=100, density=True, alpha=0.6, label="log returns")
    grid = np.linspace(r.min(), r.max(), 400)
    a1.plot(grid, sps.norm.pdf(grid, r.mean(), r.std()), lw=1.2, label="normal, same mean/std")
    a1.set_xlabel("daily log return")
    a1.legend(fontsize=8)
    qqplot(r.to_numpy(), line="s", ax=a2, markersize=2)
    a2.set_title("normal QQ plot")
    fig.suptitle(f"{data.asset} return distribution, {_span(data.frame.index)}")
    fig.tight_layout()
    return fig


def acf_pacf_chart(x: pd.Series, *, title: str, settings) -> Figure:
    """ACF and PACF with (1 − alpha) bands up to ``acf_max_lag``."""
    v = x.dropna()
    lags = int(min(settings.acf_max_lag, len(v) // 2 - 1))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    plot_acf(v.to_numpy(), lags=lags, alpha=settings.alpha, ax=a1, zero=False)
    plot_pacf(v.to_numpy(), lags=lags, alpha=settings.alpha, ax=a2, zero=False, method="ywadjusted")
    fig.suptitle(f"{title}, {_span(v.index)}")
    fig.tight_layout()
    return fig


def rolling_vol_chart(vol: pd.Series, *, asset: str | None = None) -> Figure:
    v = vol.dropna()
    asset = asset or vol.attrs.get("asset", "")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(v.index, v.to_numpy(), lw=0.8)
    ax.set_ylabel("annualized volatility")
    ax.set_title(f"{asset} {vol.name}, {_span(v.index)}")
    fig.tight_layout()
    return fig


def forecast_chart(result, actual: pd.Series | None = None) -> Figure:
    """Actual vs forecast for a walk-forward or holdout result, with interval bands if present."""
    d, rec = result.description, result.records
    fig, ax = plt.subplots(figsize=(10, 3.5))
    y_true = rec["y_true"] if actual is None else actual.reindex(rec.index)
    ax.plot(rec.index, y_true.to_numpy(), lw=0.7, label="actual")
    ax.plot(rec.index, rec["y_pred"].to_numpy(), lw=0.7, label="forecast")
    if {"lower", "upper"} <= set(rec.columns):
        ax.fill_between(rec.index, rec["lower"].to_numpy(), rec["upper"].to_numpy(), alpha=0.2,
                        label="interval")
    ax.set_ylabel(d.target)
    ax.legend(fontsize=8)
    ax.set_title(f"{d.asset} {d.model}: {d.target} h={d.horizon}, {_span(rec.index)} "
                 f"({d.evaluation.replace('_', ' ')})")
    fig.tight_layout()
    return fig


def equity_chart(bt) -> Figure:
    """Strategy equity net and gross of costs, and buy-and-hold net, on the same days."""
    d, led = bt.description, bt.ledger
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(led.index, led["equity_net"].to_numpy(), lw=0.9, label="strategy net")
    ax.plot(led.index, led["equity_gross"].to_numpy(), lw=0.9, ls="--", label="strategy gross")
    ax.plot(led.index, led["bh_equity_net"].to_numpy(), lw=0.9, label="buy-and-hold net")
    ax.set_ylabel("equity (start = 1)")
    ax.legend(fontsize=8)
    ax.set_title(f"{d.asset} {d.model}: {d.target} h={d.horizon}, {_span(led.index)} "
                 f"({d.evaluation.replace('_', ' ')}, cost {d.cost_per_side * 100:g}%/side)")
    fig.tight_layout()
    return fig


def holdout_vs_wf_chart(outcome, metric: str = "rmse") -> Figure:
    """One bar group per model: walk-forward vs holdout value of ``metric``."""
    table = outcome.comparison
    labels = list(table.index)
    wf = table.get(f"{metric}_wf", pd.Series(np.nan, index=table.index)).to_numpy(dtype=float)
    ho = table[f"{metric}_holdout"].to_numpy(dtype=float)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), 3.8))
    ax.bar(x - 0.2, wf, 0.4, label="walk-forward")
    ax.bar(x + 0.2, ho, 0.4, label="final holdout")
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(metric)
    ax.legend(fontsize=8)
    ax.set_title(f"{outcome.manifest.settings['asset']} {metric}: walk-forward vs holdout "
                 f"(manifest {outcome.manifest.fingerprint[:12]})")
    fig.tight_layout()
    return fig
