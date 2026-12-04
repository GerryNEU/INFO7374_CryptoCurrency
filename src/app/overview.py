"""Coin overview cards for the landing page (spec 013 FR-000, research.md R10, data-model.md Coin overview).

Each in-scope coin over the default period: latest close and its date, first close, change and a
downsampled sparkline. Data come through the normal loader (``load``), so the holdout cutoff and the
cache apply; a coin that fails gets an ``error`` instead of figures and never breaks the others.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.app import formatting as fmt
from src.app.errors import UserFacingError, to_user_error
from src.app.settings import AppSettings, default_dates
from src.app.views import cell, clean
from src.data.assets import list_assets

Loader = Callable[[str, date, date], tuple[pd.DataFrame, Any]]


def downsample(closes: pd.Series, n_points: int) -> pd.Series:
    """At most ``n_points`` evenly spaced points, always keeping the first and the last."""
    if len(closes) <= n_points:
        return closes
    idx = np.unique(np.linspace(0, len(closes) - 1, n_points).round().astype(int))
    return closes.iloc[idx]


def _error(err: UserFacingError) -> dict[str, Any]:
    return {"step": err.step, "message": err.message, "hint": err.hint, "issues": []}


def coin_card(asset, start: date, end: date, load: Loader, n_points: int) -> dict[str, Any]:
    """CoinOverview: ticker, name, latest_close, latest_date, first_close, change, period, sparkline, error."""
    base: dict[str, Any] = {"ticker": asset.ticker, "name": asset.name, "latest_close": None,
                            "latest_date": None, "first_close": None, "change": None,
                            "period": {"start": start.isoformat(), "end": end.isoformat()},
                            "sparkline": [], "error": None}
    try:
        df, _quality = load(asset.ticker, start, end)
        closes = df["close"].dropna()
        if closes.empty:
            raise UserFacingError("data", f"No closes for {asset.ticker} between {start} and {end}.")
    except Exception as exc:  # noqa: BLE001 - one card's failure never breaks the page
        return {**base, "error": _error(to_user_error(exc, step="data"))}
    first, last = float(closes.iloc[0]), float(closes.iloc[-1])
    spark = downsample(closes, n_points)
    return {**base,
            "latest_close": cell(last, fmt.fixed(2)),
            "latest_date": clean(closes.index[-1]),
            "first_close": cell(first, fmt.fixed(2)),
            "change": cell(last / first - 1.0 if first else None, fmt.signed_pct, signed=True),
            "sparkline": [[clean(i), clean(v)] for i, v in spark.items()]}


def coin_overview(settings: AppSettings, *, load: Loader, today: date | None = None) -> dict[str, Any]:
    """Overview: the default period and one card per in-scope coin (FR-000)."""
    start, end = default_dates(settings, today=today)
    n = settings.api.sparkline_points
    return {"period": {"start": start.isoformat(), "end": end.isoformat()},
            "coins": [coin_card(a, start, end, load, n) for a in list_assets()]}
