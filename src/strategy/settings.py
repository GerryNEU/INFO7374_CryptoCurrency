"""Backtest settings from ``configs/backtest.yaml`` (spec 007, contracts/config_schema.md).

Every number the engine uses (cost rate, dead band, risk-free rate, minimum days, annualization
factors) comes from here; none is a literal in ``src/strategy`` (constitution V).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from src.config import Config, load_config, resolve_config_dir
from src.data.assets import resolve_asset
from src.data.errors import ConfigError

__all__ = ["BacktestSettings", "load_backtest_settings", "annualization_factor",
           "SIGNAL_MODES", "FILLS", "MISSING_POLICIES", "SIZING_MODES", "VOL_SOURCES", "SIZING_KEYS"]

CONFIG_FILE = "backtest.yaml"
SIGNAL_MODES: tuple[str, ...] = ("long_short", "long_only")
FILLS: tuple[str, ...] = ("close_next", "open_next")
MISSING_POLICIES: tuple[str, ...] = ("flat", "hold")
SIZING_MODES: tuple[str, ...] = ("sign", "vol_target")      # spec 012
VOL_SOURCES: tuple[str, ...] = ("forecast", "ewma")         # spec 012
SIZING_KEYS: tuple[str, ...] = ("sizing", "target_vol", "max_leverage", "vol_source")
_KEYS = ("cost_per_side", "signal_mode", "dead_band", "fill", "missing_forecast", "risk_free_rate",
         "min_days", "annualization", "min_confidence", *SIZING_KEYS)


def _fail(key: str, reason: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key}: {reason}")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _nonneg_float(key: str, value: Any) -> float:
    if not _is_number(value) or value < 0:
        raise _fail(key, f"must be a number >= 0, got {value!r}")
    return float(value)


def _positive_float(key: str, value: Any) -> float:
    if not _is_number(value) or not math.isfinite(value) or value <= 0:
        raise _fail(key, f"must be a finite number > 0, got {value!r}")
    return float(value)


def _unit_interval(key: str, value: Any) -> float:
    if not _is_number(value) or not 0.0 <= value < 1.0:
        raise _fail(key, f"must be a number in [0, 1), got {value!r}")
    return float(value)


def _choice(key: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise _fail(key, f"must be one of {list(choices)}, got {value!r}")
    return value


def _int(key: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(key, f"must be an integer >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class BacktestSettings:
    """Validated ``backtest.yaml`` (data-model.md BacktestSettings)."""

    cost_per_side: float
    signal_mode: str
    dead_band: float
    fill: str
    missing_forecast: str
    risk_free_rate: float
    min_days: int
    annualization: Mapping[str, int]
    min_confidence: float = 0.0      # spec 010: class signals only; [0, 1)
    # spec 012: position sizing. "sign" = ±1/0 per sleeve (the 007 behaviour); "vol_target" scales
    # each decision by min(target_vol / annualized sigma_hat, max_leverage).
    sizing: str = "sign"
    target_vol: float = 0.20
    max_leverage: float = 1.0
    vol_source: str = "forecast"

    def with_overrides(self, **overrides: Any) -> "BacktestSettings":
        """A validated copy with some fields replaced (tests, later the 008 UI)."""
        for key in overrides:
            if key not in _KEYS:
                raise _fail(key, f"unknown key; allowed keys are {list(_KEYS)}")
        raw = {f.name: getattr(self, f.name) for f in fields(self)}
        raw = {**raw, "annualization": dict(self.annualization), **overrides}
        return _validate(raw, load_config())


def _validate(raw: Any, cfg: Config) -> BacktestSettings:
    if not isinstance(raw, dict):
        raise _fail("(top level)", "expected a mapping of settings")
    for key in raw:
        if key not in _KEYS:
            raise _fail(key, f"unknown key; allowed keys are {list(_KEYS)}")
    for key in _KEYS:
        if key not in raw:
            raise _fail(key, "missing required key")

    rf = raw["risk_free_rate"]
    if not _is_number(rf):
        raise _fail("risk_free_rate", f"must be a number, got {rf!r}")

    ann = raw["annualization"]
    if not isinstance(ann, dict) or not ann:
        raise _fail("annualization", "must be a mapping of calendar -> periods per year")
    factors = {str(cal): _int(f"annualization.{cal}", n, 1) for cal, n in ann.items()}
    used: dict[str, list[str]] = {}
    for asset in cfg.assets:
        used.setdefault(asset.calendar, []).append(asset.ticker)
    for cal, tickers in used.items():
        if cal not in factors:
            raise _fail("annualization", f"no factor for calendar {cal!r}, used by {', '.join(tickers)}")

    return BacktestSettings(
        cost_per_side=_nonneg_float("cost_per_side", raw["cost_per_side"]),
        signal_mode=_choice("signal_mode", raw["signal_mode"], SIGNAL_MODES),
        dead_band=_nonneg_float("dead_band", raw["dead_band"]),
        fill=_choice("fill", raw["fill"], FILLS),
        missing_forecast=_choice("missing_forecast", raw["missing_forecast"], MISSING_POLICIES),
        risk_free_rate=float(rf),
        min_days=_int("min_days", raw["min_days"], 2),
        annualization=MappingProxyType(factors),
        min_confidence=_unit_interval("min_confidence", raw["min_confidence"]),
        sizing=_choice("sizing", raw["sizing"], SIZING_MODES),
        target_vol=_positive_float("target_vol", raw["target_vol"]),
        max_leverage=_positive_float("max_leverage", raw["max_leverage"]),
        vol_source=_choice("vol_source", raw["vol_source"], VOL_SOURCES),
    )


def load_backtest_settings(config_dir: str | Path | None = None) -> BacktestSettings:
    """Load and validate ``configs/backtest.yaml``; ``ConfigError`` names the file and key."""
    root = resolve_config_dir(config_dir)
    path = root / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{CONFIG_FILE}: invalid YAML: {exc}") from exc
    return _validate(content, load_config(root))


def annualization_factor(ticker: str, settings: BacktestSettings | None = None) -> int:
    """Periods per year for ``ticker``, from its ``assets.yaml`` calendar (FR-012, research R8)."""
    settings = settings or load_backtest_settings()
    asset = resolve_asset(ticker)
    try:
        return int(settings.annualization[asset.calendar])
    except KeyError:
        raise ConfigError(f"{CONFIG_FILE}: annualization: no factor for asset {asset.ticker} "
                          f"(calendar {asset.calendar!r})") from None
