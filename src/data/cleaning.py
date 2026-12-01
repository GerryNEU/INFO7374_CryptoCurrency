"""Cleaning of a single raw daily series (research.md R5, R6; spec FR-007..FR-011).

Rules, in order:

1. Sort by date and keep the last row for duplicate dates.
2. Drop rows with a missing close (never forward-filled).
3. Log returns are computed on the raw close; a non-positive close voids the return on that row
   and the next one (``log_return_undefined``) but keeps the price row.
4. Jumps: ``|r_t| > jump_k * d_t`` where ``d_t = 1.4826 * MAD`` of the previous
   ``jump_mad_window`` returns (excluding *t*), requiring ``jump_min_periods`` of them.
5. Spike-reversal: a jump at *t* followed by an opposite-signed jump at *t+1* that brings the price
   back within ``reversal_tol * d_t`` of ``P_{t-1}`` is a provider recording error. With
   ``price_source="corrected"`` the close at *t* is replaced by the prior close; with ``"raw"`` it
   is only flagged. The last bar of a series is never corrected (it has no *t+1*).
6. ``close_raw`` always keeps the provider close; ``log_return`` is recomputed on the selected
   ``close``.
7. ``open_raw`` passes the provider open through unchanged (not spike-corrected). It exists only for
   the backtest's open-of-t+1 fill rule (spec 007, research R7); models never read it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import CleaningCfg

PriceSource = Literal["corrected", "raw"]
PRICE_SOURCES = ("corrected", "raw")
MAD_SCALE = 1.4826


@dataclass
class QualityReport:
    """Per-request data-quality record (data-model.md, Data Quality Report).

    ``dropped``/``corrected``/``jumps`` entries and list-valued ``unavailable`` entries each carry
    the date and the rule or reason that produced them (SC-006).
    """

    ticker: str = ""
    requested_start: date | None = None
    requested_end: date | None = None
    actual_start: date | None = None
    actual_end: date | None = None
    n_rows: int = 0
    truncated_by_holdout: bool = False
    dropped: list[dict[str, Any]] = field(default_factory=list)
    corrected: list[dict[str, Any]] = field(default_factory=list)
    jumps: list[dict[str, Any]] = field(default_factory=list)
    filled: dict[str, list[date]] = field(default_factory=dict)
    unavailable: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        return (f"{self.ticker} {self.actual_start}..{self.actual_end}: {self.n_rows} rows, "
                f"{len(self.dropped)} dropped, {len(self.corrected)} corrected, {len(self.jumps)} jumps, "
                f"truncated_by_holdout={self.truncated_by_holdout}")


def _scaled_mad(window: np.ndarray) -> float:
    window = window[~np.isnan(window)]
    if window.size == 0:
        return np.nan
    return MAD_SCALE * float(np.median(np.abs(window - np.median(window))))


def _log_returns(close: pd.Series) -> pd.Series:
    """Log returns; NaN wherever the current or previous close is non-positive."""
    positive = close.where(close > 0)
    return np.log(positive).diff()


def trailing_dispersion(r: pd.Series, cfg: CleaningCfg) -> pd.Series:
    """``d_t`` from the ``jump_mad_window`` returns strictly before *t*."""
    return r.shift(1).rolling(cfg.jump_mad_window, min_periods=cfg.jump_min_periods).apply(
        _scaled_mad, raw=True
    )


def clean_series(
    raw_df: pd.DataFrame,
    cfg: CleaningCfg,
    price_source: PriceSource = "corrected",
    ticker: str = "",
) -> tuple[pd.DataFrame, QualityReport]:
    if price_source not in PRICE_SOURCES:
        raise ValueError(f"price_source must be one of {PRICE_SOURCES}, got {price_source!r}")
    report = QualityReport(ticker=ticker)

    df = raw_df.sort_index(kind="stable")
    df = df[~df.index.duplicated(keep="last")]

    missing = df["close"].isna()
    report.dropped.extend({"date": ts.date(), "reason": "missing_close"} for ts in df.index[missing])
    df = df.loc[~missing]

    close_raw = df["close"].astype("float64")
    r = _log_returns(close_raw)

    # log_return_undefined: non-positive close voids this row's and the next row's return
    nonpos = close_raw <= 0
    undefined = nonpos | nonpos.shift(1, fill_value=False)
    if undefined.any():
        report.unavailable["log_return"] = [
            {"date": ts.date(), "reason": "log_return_undefined"} for ts in df.index[undefined]
        ]

    # jump detection on the raw returns, trailing dispersion only
    d = trailing_dispersion(r, cfg)
    threshold = cfg.jump_k * d
    is_jump = (r.abs() > threshold) & d.gt(0) & r.notna()

    r_next = r.shift(-1)
    jump_next = is_jump.shift(-1, fill_value=False)
    p_prev = close_raw.shift(1)
    p_next = close_raw.shift(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        back_to_level = np.abs(np.log(p_next / p_prev)) <= cfg.reversal_tol * d
    spike = (
        is_jump & jump_next & (np.sign(r) == -np.sign(r_next)) & back_to_level.fillna(False)
        & (p_prev > 0) & (p_next > 0)
    )
    spike = spike.fillna(False).astype(bool)
    reversal_bar = spike.shift(1, fill_value=False)

    close = close_raw.copy()
    for ts in df.index[spike]:
        pos = df.index.get_loc(ts)
        original = float(close_raw.iloc[pos])
        replacement = float(close.iloc[pos - 1])
        if price_source == "corrected":
            close.iloc[pos] = replacement
        report.corrected.append({
            "date": ts.date(),
            "original_close": original,
            "new_close": replacement if price_source == "corrected" else original,
            "rule": "spike_reversal" if price_source == "corrected" else "spike_reversal_not_applied",
        })

    flag_jump = is_jump & ~spike & ~reversal_bar
    report.jumps.extend(
        {"date": ts.date(), "log_return": float(r.loc[ts]), "threshold": float(threshold.loc[ts])}
        for ts in df.index[flag_jump]
    )

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["close_raw"] = close_raw
    if "open" in df.columns:
        out["open_raw"] = df["open"].astype("float64")
    out["log_return"] = _log_returns(close).where(~undefined)
    if "volume" in df.columns:
        out["volume"] = df["volume"].astype("float64")
    out["flag_jump"] = flag_jump.astype(bool)
    out["flag_corrected"] = spike.astype(bool)
    out.index.name = "date"

    report.n_rows = len(out)
    if len(out):
        report.actual_start = out.index[0].date()
        report.actual_end = out.index[-1].date()
    return out, report
