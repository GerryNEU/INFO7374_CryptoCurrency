"""Backtest every model of a multi-model comparison on one footing (spec 007 FR-018, research R11)."""

from __future__ import annotations

import pandas as pd

from src.strategy.engine import backtest
from src.strategy.errors import BacktestError
from src.strategy.results import BacktestComparison, BacktestResult
from src.strategy.settings import BacktestSettings, load_backtest_settings

__all__ = ["backtest_comparison", "TABLE_MEASURES", "BUY_AND_HOLD"]

BUY_AND_HOLD = "buy_and_hold"
TABLE_MEASURES: tuple[str, ...] = ("total_return", "annual_return", "annual_vol", "sharpe",
                                   "max_drawdown", "calmar", "turnover", "exposure_share", "hit_rate",
                                   "total_cost")


def _row(result: BacktestResult, net: str, gross: str) -> dict[str, float]:
    s = result.summary
    row: dict[str, float] = {}
    for m in TABLE_MEASURES:
        row[f"{m}_net"] = s.loc[m, net]
        row[f"{m}_gross"] = s.loc[m, gross]
    row["n_days"] = s.loc["n_days", net]
    return row


def backtest_comparison(comparison, prices: pd.DataFrame, *, settings: BacktestSettings | None = None
                        ) -> BacktestComparison:
    """One ``backtest`` per label (baseline included), then a leaderboard with buy-and-hold last."""
    settings = settings or load_backtest_settings()
    if not comparison.results:
        raise BacktestError("the comparison has no results to backtest")
    horizons = {label: r.description.horizon for label, r in comparison.results.items()}
    if len(set(horizons.values())) > 1:
        raise BacktestError(f"all models must share one horizon to be compared; got {horizons}")

    results = {label: backtest(r, prices, settings=settings) for label, r in comparison.results.items()}
    spans = {label: (r.description.start, r.description.end) for label, r in results.items()}
    if len(set(spans.values())) > 1:
        listing = ", ".join(f"{k}: {a.date()}..{b.date()}" for k, (a, b) in spans.items())
        raise BacktestError(f"backtest spans differ between models ({listing})")

    rows = {label: _row(r, "strategy_net", "strategy_gross") for label, r in results.items()}
    first = next(iter(results.values()))
    rows[BUY_AND_HOLD] = _row(first, "buy_hold_net", "buy_hold_gross")
    table = pd.DataFrame(rows).T.astype("float64")
    table.index.name = "label"
    return BacktestComparison(table=table, results=results, baseline_label=comparison.baseline_label)
