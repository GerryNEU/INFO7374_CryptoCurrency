"""Errors raised by the backtest engine (spec 007)."""

from __future__ import annotations

__all__ = ["BacktestError"]


class BacktestError(ValueError):
    """Inputs to a backtest are inconsistent (missing dates, mixed horizons, too few days, ...)."""
