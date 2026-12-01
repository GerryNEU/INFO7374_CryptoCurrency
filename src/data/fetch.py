"""Provider access. All network I/O goes through a ``Fetcher`` (research.md R1)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol, runtime_checkable

import pandas as pd

from src.data.errors import DataUnavailableError

RAW_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
_RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
           "Adj Close": "adj_close", "Volume": "volume"}


@runtime_checkable
class Fetcher(Protocol):
    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Daily bars for ``start..end`` (both inclusive), columns ``RAW_COLUMNS``, index ``date``."""
        ...


def normalize_provider_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten columns, rename to RAW_COLUMNS, tz-naive date index named ``date``, float64."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        level = "Price" if "Price" in (out.columns.names or []) else 0
        out.columns = out.columns.get_level_values(level)
    out = out.rename(columns=_RENAME)
    if "adj_close" not in out.columns and "close" in out.columns:
        out["adj_close"] = out["close"]
    for col in RAW_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    out = out[RAW_COLUMNS].astype("float64")
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"
    return out


class YFinanceFetcher:
    """Downloads unadjusted daily bars with ``yfinance.download``."""

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        import yfinance as yf

        where = f"{ticker} {start.isoformat()}..{end.isoformat()}"
        try:
            raw = yf.download(
                ticker,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),  # yfinance's end is exclusive
                interval="1d",
                auto_adjust=False,
                actions=False,
                progress=False,
                multi_level_index=False,
            )
        except Exception as exc:  # provider errors, rate limits, network failures
            raise DataUnavailableError(f"{where}: provider error: {exc}") from exc
        if raw is None or raw.empty:
            raise DataUnavailableError(f"{where}: provider returned no data")
        out = normalize_provider_frame(raw)
        out = out.loc[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
        if out.empty:
            raise DataUnavailableError(f"{where}: provider returned no rows in range")
        return out
