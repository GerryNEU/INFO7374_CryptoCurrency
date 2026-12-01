"""Factor transforms and leakage-safe alignment onto a target calendar (research.md R4).

A factor value attached to target row *t* comes from the factor's latest observation dated on or
before ``ref(t)``, the target date ``lag`` rows before *t*. Values older than ``ffill_max_days``
calendar days are treated as unavailable instead of being carried forward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay, Day

from src.data.cleaning import _log_returns

TRANSFORMS = ("log_return", "level")


def factor_series(raw_df: pd.DataFrame, transform: str) -> pd.Series:
    """Transform a factor on its **own** calendar; missing values are dropped."""
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}, got {transform!r}")
    if raw_df.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))
    close = raw_df["close"].astype("float64").sort_index().dropna()
    close = close[~close.index.duplicated(keep="last")]
    out = _log_returns(close) if transform == "log_return" else close
    return out.dropna()


def reference_dates(target_index: pd.DatetimeIndex, lag: int, calendar: str) -> pd.DatetimeIndex:
    """``ref(t)``: the target date ``lag`` rows before *t*. Rows before the first ``lag`` target
    dates step back on the target's own calendar (7-day or weekday)."""
    if lag < 0:
        raise ValueError("lag must be >= 0")
    idx = pd.DatetimeIndex(target_index)
    if lag == 0 or len(idx) == 0:
        return idx
    step = Day() if calendar == "7d" else BDay()
    head = [idx[0] - step * (lag - i) for i in range(min(lag, len(idx)))]
    refs = list(head) + list(idx[: max(len(idx) - lag, 0)])
    return pd.DatetimeIndex(refs[: len(idx)])


def attach_factor(
    target_index: pd.DatetimeIndex,
    factor: pd.Series,
    lag: int,
    ffill_max_days: int,
    calendar: str = "7d",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return ``(values, filled, unavailable)`` aligned to ``target_index``.

    * ``filled``: the observation used is older than ``ref(t)``;
    * ``unavailable``: no observation within ``ffill_max_days`` of ``ref(t)`` (value is NaN).
    """
    idx = pd.DatetimeIndex(target_index)
    refs = reference_dates(idx, lag, calendar)
    left = pd.DataFrame({"ref": refs.astype("datetime64[ns]"), "pos": np.arange(len(idx))})
    fac = factor.dropna().sort_index()
    right = pd.DataFrame({
        "obs_date": pd.DatetimeIndex(fac.index).astype("datetime64[ns]"),
        "value": fac.to_numpy(dtype="float64"),
    })
    merged = pd.merge_asof(left.sort_values("ref"), right, left_on="ref", right_on="obs_date",
                           direction="backward").sort_values("pos")
    age = (merged["ref"] - merged["obs_date"]).dt.days
    valid = (merged["obs_date"].notna() & (age <= ffill_max_days) & merged["value"].notna()).to_numpy()
    values = pd.Series(np.where(valid, merged["value"].to_numpy(), np.nan), index=idx, dtype="float64")
    filled = pd.Series(valid & (merged["obs_date"] < merged["ref"]).to_numpy(), index=idx, dtype=bool)
    unavailable = pd.Series(~valid, index=idx, dtype=bool)
    return values, filled, unavailable


def rolling_vol(log_return: pd.Series, windows) -> pd.DataFrame:
    """Trailing rolling std of log returns (window includes *t*; needs a full window)."""
    return pd.DataFrame(
        {f"vol_{w}": log_return.rolling(w, min_periods=w).std() for w in windows},
        index=log_return.index,
    )


def log_volume(volume: pd.Series) -> pd.Series:
    return np.log1p(volume.astype("float64"))
