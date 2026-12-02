"""The FR-008 label line carried by every saved table (spec 009; data-model.md RunLabel)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.strategy.settings import BacktestSettings

__all__ = ["RunLabel", "SOURCES", "costs_text"]

SOURCES = ("walk-forward", "final holdout", "in-sample diagnostics", "descriptive")
_EVALUATION_SOURCE = {"walk_forward": "walk-forward", "final_holdout": "final holdout"}


def _day(value: date | pd.Timestamp | str) -> str:
    return pd.Timestamp(value).date().isoformat()


def costs_text(settings: BacktestSettings) -> str:
    """e.g. ``0.1% per side, gross and net``."""
    return f"{settings.cost_per_side * 100:g}% per side, gross and net"


@dataclass(frozen=True)
class RunLabel:
    """What a table describes. ``source`` is one of ``SOURCES``; ``costs`` is nullable."""

    asset: str
    start: date | pd.Timestamp | str
    end: date | pd.Timestamp | str
    source: str
    target: str | None = None
    horizon: int | None = None
    scheme: str | None = None
    costs: str | None = None

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")

    @classmethod
    def from_description(cls, description, *, costs: str | None = None) -> "RunLabel":
        """From a ``RunDescription`` (walk-forward or final holdout)."""
        d = description
        return cls(asset=d.asset, start=d.start, end=d.end,
                   source=_EVALUATION_SOURCE.get(d.evaluation, "walk-forward"),
                   target=d.target, horizon=d.horizon, scheme=d.fold_spec.get("scheme"), costs=costs)

    def render(self) -> str:
        parts = [self.asset, f"{_day(self.start)}..{_day(self.end)}"]
        if self.target is not None:
            parts.append(self.target if self.horizon is None else f"{self.target} h={self.horizon}")
        if self.scheme:
            parts.append(f"{self.scheme} scheme")
        parts.append(self.source)
        parts.append(self.costs if self.costs is not None else "no trading")
        return " · ".join(parts)
