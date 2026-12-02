"""Load and validate the YAML configuration in ``configs/`` (contracts/config_schema.md).

The config directory is, in order of precedence: the ``config_dir`` argument, the
``INFO7374_CONFIG_DIR`` environment variable, or ``<project root>/configs``. Relative paths inside
the files resolve against the parent of the config directory (the project root by default).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from src.data.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ENV = "INFO7374_CONFIG_DIR"

ASSET_CLASSES = ("crypto", "commodity", "fx")
CALENDARS = ("7d", "weekday")
TRANSFORMS = ("log_return", "level")
HOLDOUT_MODES = ("dev", "final_eval")
SCHEMES = ("expanding", "rolling")


@dataclass(frozen=True)
class AssetCfg:
    ticker: str
    name: str
    asset_class: str
    calendar: str
    has_volume: bool
    aliases: tuple[str, ...]
    in_scope: bool = True       # offered in the UI and the sweeps; false = configured but hidden


@dataclass(frozen=True)
class FactorCfg:
    key: str
    ticker: str
    transform: str
    lag: int


@dataclass(frozen=True)
class CleaningCfg:
    jump_mad_window: int
    jump_min_periods: int
    jump_k: float
    reversal_tol: float


@dataclass(frozen=True)
class PanelCfg:
    ffill_max_days: int
    rolling_windows: tuple[int, ...]


@dataclass(frozen=True)
class HoldoutCfg:
    cutoff: date
    mode: str
    access_log: Path


@dataclass(frozen=True)
class DataCfg:
    cache_dir: Path
    cleaning: CleaningCfg
    panel: PanelCfg
    holdout: HoldoutCfg


@dataclass(frozen=True)
class ExperimentCfg:
    seed: int
    horizon: int


@dataclass(frozen=True)
class ValidationCfg:
    """Walk-forward settings from ``validation.yaml`` (spec 002, contracts/config_schema.md)."""

    scheme: str
    min_train_size: int
    train_window: int
    test_size: int
    step: int | None
    purge_gap: int | None
    min_last_test_fraction: float
    max_folds: int
    final_eval_log: Path


@dataclass(frozen=True)
class Config:
    assets: tuple[AssetCfg, ...]
    factors: tuple[FactorCfg, ...]
    data: DataCfg
    experiment: ExperimentCfg
    validation: ValidationCfg
    config_dir: Path


def _fail(file: str, key: str, msg: str) -> ConfigError:
    return ConfigError(f"{file}: {key}: {msg}")


def _read(config_dir: Path, file: str) -> dict[str, Any]:
    path = config_dir / file
    if not path.is_file():
        raise ConfigError(f"{file}: file not found in {config_dir}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{file}: invalid YAML: {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{file}: top level must be a mapping")
    return content


def _get(node: dict[str, Any], file: str, key: str) -> Any:
    cur: Any = node
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise _fail(file, key, "missing")
        cur = cur[part]
    return cur


def _int(node, file, key, *, minimum: int) -> int:
    value = _get(node, file, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(file, key, f"must be an integer >= {minimum}, got {value!r}")
    return value


def _positive_float(node, file, key) -> float:
    value = _get(node, file, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(file, key, f"must be a number > 0, got {value!r}")
    return float(value)


def _choice(value: Any, file: str, key: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise _fail(file, key, f"must be one of {choices}, got {value!r}")
    return value


def _path(value: Any, root: Path, file: str, key: str) -> Path:
    if not isinstance(value, str) or not value:
        raise _fail(file, key, f"must be a non-empty path string, got {value!r}")
    p = Path(value)
    return p if p.is_absolute() else root / p


def _parse_assets(content: dict[str, Any]) -> tuple[tuple[AssetCfg, ...], tuple[FactorCfg, ...]]:
    file = "assets.yaml"
    raw_assets = _get(content, file, "assets")
    if not isinstance(raw_assets, list) or not raw_assets:
        raise _fail(file, "assets", f"must be a non-empty list, got {raw_assets!r}")

    assets: list[AssetCfg] = []
    seen_symbols: set[str] = set()
    for i, a in enumerate(raw_assets):
        where = f"assets[{i}]"
        ticker = _get(a, file, "ticker") if isinstance(a, dict) else None
        if not isinstance(ticker, str) or not ticker:
            raise _fail(file, f"{where}.ticker", "must be a non-empty string")
        aliases = a.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(x, str) and x for x in aliases):
            raise _fail(file, f"{where}.aliases", "must be a list of strings")
        has_volume = a.get("has_volume")
        if not isinstance(has_volume, bool):
            raise _fail(file, f"{where}.has_volume", f"must be true/false, got {has_volume!r}")
        in_scope = a.get("in_scope", True)
        if not isinstance(in_scope, bool):
            raise _fail(file, f"{where}.in_scope", f"must be true/false, got {in_scope!r}")
        if ticker in seen_symbols:
            raise _fail(file, f"{where}.ticker", f"duplicate ticker or alias {ticker!r}")
        seen_symbols.add(ticker)
        for alias in aliases:
            if alias in seen_symbols:
                raise _fail(file, f"{where}.aliases", f"duplicate ticker or alias {alias!r}")
            seen_symbols.add(alias)
        assets.append(AssetCfg(
            ticker=ticker,
            name=str(a.get("name", ticker)),
            asset_class=_choice(a.get("asset_class"), file, f"{where}.asset_class", ASSET_CLASSES),
            calendar=_choice(a.get("calendar"), file, f"{where}.calendar", CALENDARS),
            has_volume=has_volume,
            aliases=tuple(aliases),
            in_scope=in_scope,
        ))
    if not any(a.in_scope for a in assets):
        raise _fail(file, "assets", "at least one asset must have in_scope: true")

    raw_factors = content.get("factors") or []
    if not isinstance(raw_factors, list):
        raise _fail(file, "factors", "must be a list")
    factors: list[FactorCfg] = []
    seen_keys: set[str] = set()
    for i, f in enumerate(raw_factors):
        where = f"factors[{i}]"
        if not isinstance(f, dict):
            raise _fail(file, where, "must be a mapping")
        key = f.get("key")
        if not isinstance(key, str) or not key:
            raise _fail(file, f"{where}.key", "must be a non-empty string")
        if key in seen_keys:
            raise _fail(file, f"{where}.key", f"duplicate factor key {key!r}")
        seen_keys.add(key)
        ticker = f.get("ticker")
        if not isinstance(ticker, str) or not ticker:
            raise _fail(file, f"{where}.ticker", "must be a non-empty string")
        factors.append(FactorCfg(
            key=key,
            ticker=ticker,
            transform=_choice(f.get("transform"), file, f"{where}.transform", TRANSFORMS),
            lag=_int(f, file, "lag", minimum=0) if "lag" in f else 1,
        ))
    return tuple(assets), tuple(factors)


def _parse_data(content: dict[str, Any], root: Path) -> DataCfg:
    file = "data.yaml"
    cleaning = CleaningCfg(
        jump_mad_window=_int(content, file, "cleaning.jump_mad_window", minimum=2),
        jump_min_periods=_int(content, file, "cleaning.jump_min_periods", minimum=2),
        jump_k=_positive_float(content, file, "cleaning.jump_k"),
        reversal_tol=_positive_float(content, file, "cleaning.reversal_tol"),
    )
    windows = _get(content, file, "panel.rolling_windows")
    if (not isinstance(windows, list) or not windows
            or not all(isinstance(w, int) and not isinstance(w, bool) and w > 0 for w in windows)):
        raise _fail(file, "panel.rolling_windows", f"must be a list of positive integers, got {windows!r}")
    panel = PanelCfg(
        ffill_max_days=_int(content, file, "panel.ffill_max_days", minimum=0),
        rolling_windows=tuple(windows),
    )
    cutoff = _get(content, file, "holdout.cutoff")
    if isinstance(cutoff, str):
        try:
            cutoff = date.fromisoformat(cutoff)
        except ValueError:
            raise _fail(file, "holdout.cutoff", f"must be an ISO date, got {cutoff!r}") from None
    if not isinstance(cutoff, date):
        raise _fail(file, "holdout.cutoff", f"must be an ISO date, got {cutoff!r}")
    holdout = HoldoutCfg(
        cutoff=cutoff,
        mode=_choice(_get(content, file, "holdout.mode"), file, "holdout.mode", HOLDOUT_MODES),
        access_log=_path(_get(content, file, "holdout.access_log"), root, file, "holdout.access_log"),
    )
    return DataCfg(
        cache_dir=_path(_get(content, file, "cache_dir"), root, file, "cache_dir"),
        cleaning=cleaning,
        panel=panel,
        holdout=holdout,
    )


def _parse_experiment(content: dict[str, Any]) -> ExperimentCfg:
    file = "experiment.yaml"
    return ExperimentCfg(
        seed=_int(content, file, "seed", minimum=0),
        horizon=_int(content, file, "horizon", minimum=1),
    )


def _optional_int(node, file, key, *, minimum: int) -> int | None:
    value = _get(node, file, key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(file, key, f"must be null or an integer >= {minimum}, got {value!r}")
    return value


def _fraction(node, file, key) -> float:
    value = _get(node, file, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise _fail(file, key, f"must be a number with 0 < x <= 1, got {value!r}")
    return float(value)


def _parse_validation(content: dict[str, Any], root: Path) -> ValidationCfg:
    file = "validation.yaml"
    return ValidationCfg(
        scheme=_choice(_get(content, file, "scheme"), file, "scheme", SCHEMES),
        min_train_size=_int(content, file, "min_train_size", minimum=1),
        train_window=_int(content, file, "train_window", minimum=1),
        test_size=_int(content, file, "test_size", minimum=1),
        step=_optional_int(content, file, "step", minimum=1),
        purge_gap=_optional_int(content, file, "purge_gap", minimum=1),
        min_last_test_fraction=_fraction(content, file, "min_last_test_fraction"),
        max_folds=_int(content, file, "max_folds", minimum=1),
        final_eval_log=_path(_get(content, file, "final_eval_log"), root, file, "final_eval_log"),
    )


def resolve_config_dir(config_dir: str | Path | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir).resolve()
    env = os.environ.get(CONFIG_ENV)
    if env:
        return Path(env).resolve()
    return PROJECT_ROOT / "configs"


def load_config(config_dir: str | Path | None = None) -> Config:
    """Load and validate ``assets.yaml``, ``data.yaml``, ``experiment.yaml`` and ``validation.yaml``."""
    cdir = resolve_config_dir(config_dir)
    root = cdir.parent
    assets, factors = _parse_assets(_read(cdir, "assets.yaml"))
    return Config(
        assets=assets,
        factors=factors,
        data=_parse_data(_read(cdir, "data.yaml"), root),
        experiment=_parse_experiment(_read(cdir, "experiment.yaml")),
        validation=_parse_validation(_read(cdir, "validation.yaml"), root),
        config_dir=cdir,
    )
