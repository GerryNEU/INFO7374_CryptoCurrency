"""Locked final holdout (Constitution II; research.md R7; spec FR-018, FR-019, FR-019a).

The access mode comes only from configuration (``holdout.mode``). There is deliberately no
argument anywhere in the data layer that can override it.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from src.config import HoldoutCfg
from src.data.errors import HoldoutViolationError


class HoldoutPolicy:
    def __init__(self, cfg: HoldoutCfg):
        self._cfg = cfg

    @property
    def cutoff(self) -> date:
        return self._cfg.cutoff

    @property
    def mode(self) -> str:
        return self._cfg.mode

    @property
    def is_dev(self) -> bool:
        return self._cfg.mode == "dev"

    def check_request(self, ticker: str, start: date, end: date) -> None:
        """Reject, in dev mode, a request that lies entirely inside the holdout."""
        if self.is_dev and start >= self.cutoff:
            raise HoldoutViolationError(
                f"{ticker} {start}..{end} lies entirely on/after the holdout cutoff {self.cutoff} "
                f"(holdout.mode is 'dev'; set 'final_eval' in configs/data.yaml only after freezing models)"
            )

    def fetch_end(self, end: date) -> date:
        """Last date that may be downloaded: clamped to the day before the cutoff in dev mode."""
        if self.is_dev:
            return min(end, self.cutoff - timedelta(days=1))
        return end

    def apply(self, df: pd.DataFrame, ticker: str, start: date, end: date) -> tuple[pd.DataFrame, bool]:
        """Truncate ``df`` to ``date < cutoff`` in dev mode; log the access in final_eval mode.

        Returns ``(frame, truncated_by_holdout)``.
        """
        self.check_request(ticker, start, end)
        cutoff_ts = pd.Timestamp(self.cutoff)
        if self.is_dev:
            truncated = end >= self.cutoff
            return df.loc[df.index < cutoff_ts], truncated
        if end >= self.cutoff:
            self._log_access(ticker, start, end)
        return df, False

    def _log_access(self, ticker: str, start: date, end: date) -> None:
        path = self._cfg.access_log
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ticker": ticker,
            "start": start.isoformat(),
            "end": end.isoformat(),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
