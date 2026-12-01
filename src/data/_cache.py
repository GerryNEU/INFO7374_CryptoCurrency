"""Internal raw-data cache: one Parquet file plus a JSON sidecar per ticker (research.md R2).

Not part of the public API. Callers go through ``src.data.loader`` so the holdout policy
cannot be bypassed.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.fetch import RAW_COLUMNS

_ONE_DAY = timedelta(days=1)


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


def _yfinance_version() -> str:
    try:
        import yfinance
        return str(getattr(yfinance, "__version__", "unknown"))
    except ImportError:
        return "unknown"


def slug(ticker: str) -> str:
    """File-system-safe name: ``EURUSD=X`` -> ``EURUSD_X``, ``^GSPC`` -> ``GSPC``."""
    return re.sub(r"[=^.\-]", "_", ticker).strip("_")


class RawCache:
    def __init__(self, cache_dir: Path | str):
        self.dir = Path(cache_dir)

    def _paths(self, ticker: str) -> tuple[Path, Path]:
        s = slug(ticker)
        return self.dir / f"{s}.parquet", self.dir / f"{s}.meta.json"

    def read(self, ticker: str) -> tuple[pd.DataFrame, dict[str, Any]] | None:
        parquet, meta_path = self._paths(ticker)
        if not (parquet.is_file() and meta_path.is_file()):
            return None
        df = pd.read_parquet(parquet)
        df.index = pd.DatetimeIndex(df.index, name="date")
        meta = json.loads(meta_path.read_text())
        meta["covered_start"] = date.fromisoformat(meta["covered_start"])
        meta["covered_end"] = date.fromisoformat(meta["covered_end"])
        return df, meta

    @staticmethod
    def missing_intervals(meta: dict[str, Any] | None, start: date, end: date) -> list[tuple[date, date]]:
        """Intervals of ``start..end`` not yet covered. Gaps next to the coverage are filled too,
        so the covered range always stays one contiguous interval."""
        if start > end:
            return []
        if meta is None:
            return [(start, end)]
        cs, ce = meta["covered_start"], meta["covered_end"]
        out: list[tuple[date, date]] = []
        if start < cs:
            out.append((start, cs - _ONE_DAY))
        if end > ce:
            out.append((ce + _ONE_DAY, end))
        return out

    def merge_and_write(self, ticker: str, new_df: pd.DataFrame, start: date, end: date) -> None:
        """Merge ``new_df`` (fetched for ``start..end``) into the cache and write atomically.

        Rows dated on/after today (UTC) are dropped, so ``covered_end`` is at most yesterday.
        ``end`` must be the end actually fetched (after any holdout clamp), not the user's request.
        """
        today = _utc_today()
        end = min(end, today - _ONE_DAY)
        new_df = new_df.loc[new_df.index < pd.Timestamp(today), RAW_COLUMNS].astype("float64")

        existing = self.read(ticker)
        if existing is not None:
            old_df, meta = existing
            merged = pd.concat([old_df, new_df])
            covered_start = min(meta["covered_start"], start)
            covered_end = max(meta["covered_end"], end)
        else:
            merged, covered_start, covered_end = new_df, start, end
        if covered_end < covered_start:
            return
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.index.name = "date"

        meta_out = {
            "ticker": ticker,
            "covered_start": covered_start.isoformat(),
            "covered_end": covered_end.isoformat(),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "yfinance_version": _yfinance_version(),
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        parquet, meta_path = self._paths(ticker)
        tmp_parquet = parquet.with_name(parquet.name + f".tmp{os.getpid()}")
        tmp_meta = meta_path.with_name(meta_path.name + f".tmp{os.getpid()}")
        try:
            merged.to_parquet(tmp_parquet)
            tmp_meta.write_text(json.dumps(meta_out, indent=2))
            os.replace(tmp_parquet, parquet)
            os.replace(tmp_meta, meta_path)
        finally:
            for tmp in (tmp_parquet, tmp_meta):
                if tmp.exists():
                    tmp.unlink()

    def invalidate(self, ticker: str) -> None:
        for path in self._paths(ticker):
            if path.exists():
                path.unlink()
