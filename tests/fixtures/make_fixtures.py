"""Regenerate the deterministic CSV fixtures used by the offline test suite.

Run from the repository root:  python tests/fixtures/make_fixtures.py
The CSVs are committed; this script only documents how they were built.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent
COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _frame(dates: pd.DatetimeIndex, close: np.ndarray, volume: np.ndarray) -> pd.DataFrame:
    close = pd.Series(close, index=dates)
    open_ = close.shift(1).fillna(close.iloc[0])
    df = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.005,
            "low": np.minimum(open_, close) * 0.995,
            "close": close,
            "adj_close": close,
            "volume": volume,
        },
        index=dates,
    )
    df.index.name = "date"
    return df.round(6)


def _random_walk(n: int, seed: int, vol: float, p0: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, vol, n)
    r[0] = 0.0
    return p0 * np.exp(np.cumsum(r))


def btc_7d() -> pd.DataFrame:
    """120 calendar days. Spike-and-reversal on 2023-03-01, permanent drop on 2023-04-01."""
    dates = pd.date_range("2023-01-01", "2023-04-30", freq="D")
    close = _random_walk(len(dates), seed=1, vol=0.02, p0=20_000.0)
    spike = dates.get_loc(pd.Timestamp("2023-03-01"))
    close[spike] = close[spike - 1] * 1.5                  # bad tick
    close[spike + 1] = close[spike - 1] * 1.002            # back to normal next day
    drop = dates.get_loc(pd.Timestamp("2023-04-01"))
    close[drop:] = close[drop:] * 0.7                      # genuine, non-reverting crash
    volume = np.random.default_rng(11).uniform(1e9, 3e9, len(dates))
    return _frame(dates, close, volume)


def eurusd_weekday() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", "2023-04-28")
    close = _random_walk(len(dates), seed=2, vol=0.004, p0=1.07)
    return _frame(dates, close, np.zeros(len(dates)))


def spx_weekday_holiday() -> pd.DataFrame:
    """Weekdays from 2022-12-01 with the 2023-02-20 (Presidents' Day) holiday removed."""
    dates = pd.bdate_range("2022-12-01", "2023-04-28")
    dates = dates[dates != pd.Timestamp("2023-02-20")]
    close = _random_walk(len(dates), seed=3, vol=0.01, p0=4_000.0)
    volume = np.random.default_rng(13).uniform(3e9, 5e9, len(dates))
    return _frame(dates, close, volume)


def cl_negative() -> pd.DataFrame:
    """Crude oil around April 2020, including the negative settlement on 2020-04-20."""
    dates = pd.bdate_range("2020-03-02", "2020-05-29")
    close = _random_walk(len(dates), seed=4, vol=0.03, p0=45.0)
    close[dates.get_loc(pd.Timestamp("2020-04-20"))] = -37.63
    volume = np.random.default_rng(14).uniform(2e5, 6e5, len(dates))
    return _frame(dates, close, volume)


def eth_late_start() -> pd.DataFrame:
    dates = pd.date_range("2023-02-15", "2023-04-30", freq="D")
    close = _random_walk(len(dates), seed=5, vol=0.025, p0=1_600.0)
    volume = np.random.default_rng(15).uniform(5e8, 9e8, len(dates))
    return _frame(dates, close, volume)


def factor_long_gap() -> pd.DataFrame:
    """Weekdays from 2022-12-01 with a 2023-03-06..2023-03-17 hole (> 4 days)."""
    dates = pd.bdate_range("2022-12-01", "2023-04-28")
    dates = dates[(dates < pd.Timestamp("2023-03-06")) | (dates > pd.Timestamp("2023-03-17"))]
    close = _random_walk(len(dates), seed=6, vol=0.003, p0=104.0)
    return _frame(dates, close, np.zeros(len(dates)))


FIXTURES = {
    "btc_7d": btc_7d,
    "eurusd_weekday": eurusd_weekday,
    "spx_weekday_holiday": spx_weekday_holiday,
    "cl_negative": cl_negative,
    "eth_late_start": eth_late_start,
    "factor_long_gap": factor_long_gap,
}


if __name__ == "__main__":
    for name, build in FIXTURES.items():
        build()[COLUMNS].to_csv(OUT / f"{name}.csv")
        print(f"wrote {name}.csv")
