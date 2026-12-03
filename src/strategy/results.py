"""Result types returned by the backtest engine (spec 007, data-model.md)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any

import pandas as pd

__all__ = ["BacktestDescription", "BacktestResult", "BacktestComparison"]


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        return _jsonable(value.item())
    return value


@dataclass(frozen=True)
class BacktestDescription:
    """Everything needed to reproduce and judge a backtest (FR-015, constitution IV)."""

    asset: str
    model: str
    target: str
    horizon: int
    start: pd.Timestamp
    end: pd.Timestamp
    n_days: int
    validation_scheme: str
    evaluation: str
    fold_spec: dict[str, Any]
    signal_mode: str
    dead_band: float
    fill: str
    missing_forecast: str
    cost_per_side: float
    risk_free_rate: float
    annualization_factor: int
    calendar: str
    n_missing_forecast_days: int
    n_undefined_return_days: int
    n_open_fallback_days: int
    notes: tuple[str, ...] = field(default_factory=tuple)
    # spec 010: class-signal backtests
    signal_source: str = "forecast"          # "forecast" | "class"
    min_confidence: float = 0.0
    dead_band_used: bool = True
    band_k: float | None = None              # the classifier's flat-band multiplier (class runs)
    # spec 012: position sizing (defaults describe the sign-only 007 behaviour)
    sizing: str = "sign"                     # "sign" | "vol_target"
    target_vol: float | None = None
    max_leverage: float | None = None
    vol_source: str | None = None            # "forecast" | "ewma"
    n_missing_vol_days: int = 0              # decisions sent flat for lack of a volatility forecast

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _jsonable(getattr(self, f.name)) for f in fields(self)}

    def __str__(self) -> str:
        parts = [
            self.asset,
            self.model,
            f"{self.target} h={self.horizon}",
            f"{self.start.date()}..{self.end.date()} ({self.n_days} days)",
            f"{self.validation_scheme} / {self.evaluation}",
            (f"{self.signal_mode} band={self.dead_band:g} fill={self.fill} missing={self.missing_forecast}"
             if self.dead_band_used else
             f"{self.signal_mode} band=not used (class signal) min_conf={self.min_confidence:g}"
             + (f" flat band k={self.band_k:g}" if self.band_k is not None else "")
             + f" fill={self.fill} missing={self.missing_forecast}"),
            f"cost={self.cost_per_side:g}/side",
            f"annualization={self.annualization_factor} ({self.calendar})",
        ]
        if self.sizing == "vol_target":
            parts.append(f"vol target {self.target_vol:g} cap {self.max_leverage:g} ({self.vol_source} sigma)")
        return " | ".join(parts)


@dataclass(frozen=True, eq=False)
class BacktestResult:
    description: BacktestDescription
    ledger: pd.DataFrame
    summary: pd.DataFrame


@dataclass(frozen=True, eq=False)
class BacktestComparison:
    table: pd.DataFrame
    results: dict[str, BacktestResult]
    baseline_label: str
