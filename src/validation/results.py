"""Result types returned by the validation layer (data-model.md)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable

import pandas as pd

from src.validation.folds import FoldPlan

__all__ = ["RunDescription", "WalkForwardResult", "ComparisonResult"]


@dataclass(frozen=True)
class FoldProgress:
    """Counters passed to an ``on_fold`` callback after each fold (spec 006, validation_progress.md).

    Only counters, never data: a callback cannot leak into or alter results.
    """

    label: str  # model label being run
    fold: int   # fold number just finished
    done: int   # folds finished so far in this call
    total: int  # total folds in this call


OnFold = Callable[[FoldProgress], None]


@dataclass(frozen=True)
class RunDescription:
    """Every field the constitution and FR-016 require for reported metrics."""

    asset: str
    model: str
    start: pd.Timestamp
    end: pd.Timestamp
    target: str
    horizon: int
    fold_spec: dict[str, Any]
    n_folds: int
    seed: int
    evaluation: str
    dropped_last: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["start"] = self.start.date().isoformat()
        out["end"] = self.end.date().isoformat()
        out["fold_spec"] = dict(self.fold_spec)
        return out

    def __str__(self) -> str:
        fs = self.fold_spec
        parts = [
            self.asset,
            self.model,
            f"{self.target} h={self.horizon}",
            f"{self.start.date()}..{self.end.date()}",
            (f"{fs.get('scheme')} train={fs.get('train_size')} test={fs.get('test_size')} "
             f"step={fs.get('step')} gap={fs.get('purge_gap')}"),
            f"{self.n_folds} folds",
            f"seed={self.seed}",
            self.evaluation,
        ]
        if self.dropped_last:
            parts.append(f"dropped last test window {self.dropped_last}")
        return " | ".join(parts)


@dataclass(frozen=True, eq=False)
class WalkForwardResult:
    description: RunDescription
    plan: FoldPlan
    records: pd.DataFrame
    fold_metrics: pd.DataFrame
    aggregate: pd.Series
    mean_of_folds: pd.Series


@dataclass(frozen=True, eq=False)
class ComparisonResult:
    """Forecasters on one plan. Since spec 010, values may also be ``ClassificationResult``."""

    table: pd.DataFrame
    results: dict[str, Any]          # WalkForwardResult | ClassificationResult
    plan: FoldPlan
    baseline_label: str
