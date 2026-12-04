"""UI settings from ``configs/app.yaml`` (spec 006, contracts/config_schema.md).

Model hyperparameters are not here: they stay in ``configs/models/*.yaml`` (FR-007).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from src.config import load_config, resolve_config_dir
from src.data.errors import ConfigError

CONFIG_FILE = "app.yaml"
SCHEMES: tuple[str, ...] = ("walk_forward", "quick_split")
_KEYS = ("default_asset", "default_years", "allowed_horizons", "default_scheme", "quick_split",
         "slow_models", "backtest_ui", "api")
_QUICK_KEYS = ("test_fraction", "min_test_rows", "min_train_rows")
_BACKTEST_UI_KEYS = ("max_cost_per_side", "cost_step", "max_dead_band", "dead_band_step",
                     "max_min_confidence", "min_confidence_step")
_API_KEYS = ("host", "port", "cors_origins", "job_history", "sse_heartbeat_s", "sparkline_points", "cache")
_API_CACHE_KEYS = ("data_entries", "backtest_entries")


@dataclass(frozen=True)
class QuickSplitSettings:
    test_fraction: float
    min_test_rows: int
    min_train_rows: int


@dataclass(frozen=True)
class BacktestUiSettings:
    """Bounds and steps of the editable trading-rule settings (spec 008, data-model.md)."""

    max_cost_per_side: float
    cost_step: float
    max_dead_band: float
    dead_band_step: float
    max_min_confidence: float = 0.95     # spec 010: minimum-confidence knob (classifiers)
    min_confidence_step: float = 0.05


@dataclass(frozen=True)
class ApiCacheSettings:
    data_entries: int
    backtest_entries: int


@dataclass(frozen=True)
class ApiSettings:
    """HTTP API server settings (spec 013, contracts/config_schema.md)."""

    host: str
    port: int
    cors_origins: tuple[str, ...]
    job_history: int
    sse_heartbeat_s: float
    sparkline_points: int
    cache: ApiCacheSettings


@dataclass(frozen=True)
class AppSettings:
    """Validated ``app.yaml`` (data-model.md AppSettings)."""

    default_asset: str
    default_years: int
    allowed_horizons: tuple[int, ...]
    default_scheme: str
    quick_split: QuickSplitSettings
    slow_models: tuple[str, ...]
    backtest_ui: BacktestUiSettings
    api: ApiSettings


def _fail(key: str, reason: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key}: {reason}")


def _int(key: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _fail(key, f"must be an integer >= {minimum}, got {value!r}")
    return value


def _positive(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(key, f"must be a number > 0, got {value!r}")
    return float(value)


def _backtest_ui(content: Any, root: Path) -> BacktestUiSettings:
    from src.strategy.settings import load_backtest_settings

    b = _mapping(content, _BACKTEST_UI_KEYS, "backtest_ui.")
    vals = {k: _positive(f"backtest_ui.{k}", b[k]) for k in _BACKTEST_UI_KEYS}
    if vals["max_min_confidence"] >= 1.0:
        raise _fail("backtest_ui.max_min_confidence", f"must be < 1, got {vals['max_min_confidence']:g}")
    for step, top in (("cost_step", "max_cost_per_side"), ("dead_band_step", "max_dead_band"),
                      ("min_confidence_step", "max_min_confidence")):
        if vals[step] > vals[top]:
            raise _fail(f"backtest_ui.{step}", f"must be <= {top} ({vals[top]:g}), got {vals[step]:g}")
    defaults = load_backtest_settings(root)
    if defaults.cost_per_side > vals["max_cost_per_side"]:
        raise _fail("backtest_ui.max_cost_per_side", f"must be >= the backtest.yaml cost_per_side "
                    f"default ({defaults.cost_per_side:g})")
    if defaults.dead_band > vals["max_dead_band"]:
        raise _fail("backtest_ui.max_dead_band", f"must be >= the backtest.yaml dead_band default "
                    f"({defaults.dead_band:g})")
    if defaults.min_confidence > vals["max_min_confidence"]:
        raise _fail("backtest_ui.max_min_confidence", f"must be >= the backtest.yaml min_confidence "
                    f"default ({defaults.min_confidence:g})")
    return BacktestUiSettings(**vals)


def _api(content: Any) -> ApiSettings:
    a = _mapping(content, _API_KEYS, "api.")
    host = a["host"]
    if not isinstance(host, str) or not host.strip():
        raise _fail("api.host", f"must be a non-empty string, got {host!r}")
    port = _int("api.port", a["port"], 1)
    if port > 65535:
        raise _fail("api.port", f"must be <= 65535, got {port}")
    origins = a["cors_origins"]
    if not isinstance(origins, list) or not all(isinstance(o, str) and o for o in origins):
        raise _fail("api.cors_origins", "must be a list of origin strings")
    c = _mapping(a["cache"], _API_CACHE_KEYS, "api.cache.")
    return ApiSettings(
        host=host, port=port, cors_origins=tuple(origins),
        job_history=_int("api.job_history", a["job_history"], 1),
        sse_heartbeat_s=_positive("api.sse_heartbeat_s", a["sse_heartbeat_s"]),
        sparkline_points=_int("api.sparkline_points", a["sparkline_points"], 2),
        cache=ApiCacheSettings(data_entries=_int("api.cache.data_entries", c["data_entries"], 1),
                               backtest_entries=_int("api.cache.backtest_entries", c["backtest_entries"], 1)))


def _mapping(content: Any, keys: tuple[str, ...], prefix: str = "") -> dict[str, Any]:
    if not isinstance(content, dict):
        raise _fail(prefix.rstrip(".") or "(top level)", "expected a mapping of settings")
    for key in content:
        if key not in keys:
            raise _fail(f"{prefix}{key}", f"unknown key; allowed keys are {list(keys)}")
    for key in keys:
        if key not in content:
            raise _fail(f"{prefix}{key}", "missing required key")
    return content


def load_app_settings(config_dir: str | Path | None = None) -> AppSettings:
    """Load and validate ``configs/app.yaml``; ``ConfigError`` names the file and key."""
    root = resolve_config_dir(config_dir)
    path = root / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{CONFIG_FILE}: invalid YAML: {exc}") from exc
    raw = _mapping(content, _KEYS)
    cfg = load_config(root)

    # Imported here: the registry imports every model (torch etc.), the settings loader should not
    # pay that cost at import time.
    from src.data.assets import resolve_asset
    from src.data.errors import UnknownAssetError
    from src.models import registry

    asset = raw["default_asset"]
    try:
        asset = resolve_asset(str(asset), cfg).ticker
    except UnknownAssetError:
        raise _fail("default_asset", f"unknown ticker {asset!r}") from None

    years = _int("default_years", raw["default_years"], 1)

    horizons = raw["allowed_horizons"]
    if not isinstance(horizons, list) or not horizons:
        raise _fail("allowed_horizons", "must be a non-empty list of integers >= 1")
    horizons = tuple(_int("allowed_horizons", h, 1) for h in horizons)
    if cfg.experiment.horizon not in horizons:
        raise _fail("allowed_horizons", f"must contain the experiment horizon {cfg.experiment.horizon}")

    scheme = raw["default_scheme"]
    if scheme not in SCHEMES:
        raise _fail("default_scheme", f"must be one of {list(SCHEMES)}, got {scheme!r}")

    q = _mapping(raw["quick_split"], _QUICK_KEYS, "quick_split.")
    frac = q["test_fraction"]
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 < frac < 1:
        raise _fail("quick_split.test_fraction", f"must satisfy 0 < x < 1, got {frac!r}")
    min_test = _int("quick_split.min_test_rows", q["min_test_rows"], max(horizons))
    min_train = _int("quick_split.min_train_rows", q["min_train_rows"], 1)

    slow = raw["slow_models"]
    if not isinstance(slow, list):
        raise _fail("slow_models", "must be a list of model keys")
    for key in slow:
        if key not in registry.REGISTRY:
            raise _fail("slow_models", f"unknown model {key!r}; known: {', '.join(registry.REGISTRY)}")

    return AppSettings(default_asset=asset, default_years=years, allowed_horizons=horizons,
                       default_scheme=scheme,
                       quick_split=QuickSplitSettings(float(frac), min_test, min_train),
                       slow_models=tuple(slow),
                       backtest_ui=_backtest_ui(raw["backtest_ui"], root),
                       api=_api(raw["api"]))


def _years_before(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:  # 29 February
        return d.replace(year=d.year - years, day=28)


def default_dates(settings: AppSettings, *, today: date | None = None) -> tuple[date, date]:
    """(start, end) shown when the page opens: the N years before the holdout cutoff in dev mode."""
    holdout = load_config().data.holdout
    end = holdout.cutoff - timedelta(days=1) if holdout.mode == "dev" else (today or date.today())
    return _years_before(end, settings.default_years), end
