"""``configs/analysis.yaml`` loader (spec 009 FR-002, FR-010, FR-011a, FR-012; research R11).

Schema: specs/009-btc-analysis-report/contracts/config_schema.md. Field rules: data-model.md
``AnalysisSettings``, ``GridCell`` and ``OutputPaths``. Every error is a ``ConfigError`` naming
``analysis.yaml`` and the dotted key.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd
import yaml

from src.config import load_config, resolve_config_dir
from src.data.assets import resolve_asset
from src.data.cleaning import PRICE_SOURCES
from src.data.errors import ConfigError, UnknownAssetError

__all__ = ["AnalysisSettings", "GridCell", "OutputPaths", "load_analysis_settings", "CONFIG_FILE"]

CONFIG_FILE = "analysis.yaml"
TARGETS = ("price", "log_return")
HORIZONS = (1, 5, 10)
ADF_REGRESSIONS = ("c", "ct", "n")
BASELINE_KEY = "naive"

_TOP_KEYS = ("asset", "price_source", "alpha", "ljung_box_lags", "arch_lm_lags", "acf_max_lag",
             "rolling_vol_window", "adf_regression", "diagnostics", "outputs", "profiles")
_PROFILE_ONLY = ("eda_start", "comparison_start", "grid", "outputs_root")
_OVERRIDABLE = tuple(k for k in _TOP_KEYS if k not in ("outputs", "profiles"))
_OUTPUT_KEYS = ("figures", "tables", "dev", "manifests", "holdout", "report_template", "report_out")


@dataclass(frozen=True)
class GridCell:
    """One (model, target, horizon) cell of the comparison grid (data-model.md GridCell)."""

    model: str
    target: str
    horizon: int

    @property
    def key(self) -> str:
        return f"{self.model}/{self.target}/{self.horizon}"


@dataclass(frozen=True)
class OutputPaths:
    """Resolved output locations (data-model.md OutputPaths); re-rooted under ``outputs_root``."""

    figures: Path
    tables: Path
    dev: Path
    manifests: Path
    holdout: Path
    report_template: Path
    report_out: Path


@dataclass(frozen=True)
class AnalysisSettings:
    """Validated settings for one profile (data-model.md AnalysisSettings)."""

    profile: str
    asset: str
    price_source: str
    alpha: float
    ljung_box_lags: tuple[int, ...]
    arch_lm_lags: int
    acf_max_lag: int
    rolling_vol_window: int
    adf_regression: Mapping[str, str]
    eda_start: date
    comparison_start: date
    grid: tuple[GridCell, ...]
    diagnostics_target: str
    diagnostics_horizon: int
    outputs_root: Path | None
    outputs: OutputPaths
    cutoff: date

    @property
    def dev_end(self) -> date:
        """Last development day (inclusive): the day before the holdout cutoff."""
        return self.cutoff - timedelta(days=1)

    @property
    def dev_end_exclusive(self) -> date:
        return self.cutoff

    def groups(self) -> list[tuple[str, int]]:
        """Distinct (target, horizon) pairs of the grid, in first-seen order."""
        seen: dict[tuple[str, int], None] = {}
        for cell in self.grid:
            seen.setdefault((cell.target, cell.horizon), None)
        return list(seen)

    def models_for(self, target: str, horizon: int) -> list[str]:
        return [c.model for c in self.grid if (c.target, c.horizon) == (target, horizon)]


# ------------------------------------------------------------------------------------- helpers
def _fail(key: str, msg: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key}: {msg}")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _int(key: str, v: Any, minimum: int) -> int:
    if not _is_int(v) or v < minimum:
        raise _fail(key, f"must be an integer >= {minimum}, got {v!r}")
    return int(v)


def _date(key: str, v: Any) -> date:
    if isinstance(v, date):
        return v
    try:
        return pd.Timestamp(str(v)).date()
    except (ValueError, TypeError):
        raise _fail(key, f"must be an ISO date, got {v!r}") from None


def _choice(key: str, v: Any, choices: tuple) -> Any:
    if v not in choices:
        raise _fail(key, f"must be one of {list(choices)}, got {v!r}")
    return v


def _model_keys() -> tuple[str, ...]:
    from src.models.registry import REGISTRY  # imported lazily: it pulls in torch
    return tuple(k for k in REGISTRY if k != BASELINE_KEY)


def _grid(raw: Any) -> tuple[GridCell, ...]:
    if not isinstance(raw, list) or not raw:
        raise _fail("grid", "must be a non-empty list of {models, targets, horizons} entries")
    keys = _model_keys()
    cells: list[GridCell] = []
    for i, entry in enumerate(raw):
        where = f"grid[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"models", "targets", "horizons"}:
            raise _fail(where, "each entry needs exactly the keys models, targets, horizons")
        for name in ("models", "targets", "horizons"):
            if not isinstance(entry[name], list) or not entry[name]:
                raise _fail(f"{where}.{name}", "must be a non-empty list")
        for m in entry["models"]:
            if m == BASELINE_KEY:
                raise _fail(f"{where}.models", "naive is added automatically; do not list it")
            _choice(f"{where}.models", m, keys)
        for t in entry["targets"]:
            _choice(f"{where}.targets", t, TARGETS)
        for h in entry["horizons"]:
            if not _is_int(h) or h not in HORIZONS:
                raise _fail(f"{where}.horizons", f"must be in {list(HORIZONS)}, got {h!r}")
        cells.extend(GridCell(m, t, int(h))
                     for m, t, h in product(entry["models"], entry["targets"], entry["horizons"]))
    dupes = sorted({c.key for c in cells if cells.count(c) > 1})
    if dupes:
        raise _fail("grid", f"duplicate cells after expansion: {dupes}")
    return tuple(cells)


def _outputs(raw: Any, root: Path, outputs_root: Path | None) -> OutputPaths:
    if not isinstance(raw, dict):
        raise _fail("outputs", "must be a mapping")
    unknown = set(raw) - set(_OUTPUT_KEYS)
    if unknown:
        raise _fail(f"outputs.{sorted(unknown)[0]}", f"unknown key; allowed keys are {list(_OUTPUT_KEYS)}")
    paths = {}
    for key in _OUTPUT_KEYS:
        if key not in raw or not isinstance(raw[key], str) or not raw[key]:
            raise _fail(f"outputs.{key}", "missing or not a path string")
        p = Path(raw[key])
        if p.is_absolute():
            paths[key] = p
        elif outputs_root is not None and key != "report_template":
            paths[key] = outputs_root / p
        else:
            paths[key] = root / p
    return OutputPaths(**paths)


def load_analysis_settings(profile: str = "report", config_dir: str | Path | None = None
                           ) -> AnalysisSettings:
    """Load and validate one profile of ``configs/analysis.yaml``."""
    cdir = resolve_config_dir(config_dir)
    root = cdir.parent
    path = cdir / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    try:
        content = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{CONFIG_FILE}: invalid YAML: {exc}") from exc
    if not isinstance(content, dict):
        raise _fail("(top level)", "expected a mapping")
    for key in content:
        if key not in _TOP_KEYS:
            raise _fail(key, f"unknown key; allowed keys are {list(_TOP_KEYS)}")

    profiles = content.get("profiles")
    if not isinstance(profiles, dict) or profile not in profiles:
        known = list(profiles) if isinstance(profiles, dict) else []
        raise _fail("profiles", f"unknown profile {profile!r}; known: {known}")
    prof = profiles[profile] or {}
    if not isinstance(prof, dict):
        raise _fail(f"profiles.{profile}", "must be a mapping")
    for key in prof:
        if key == "outputs":
            raise _fail(f"profiles.{profile}.outputs",
                        "a profile may not override outputs; use outputs_root instead")
        if key not in _PROFILE_ONLY and key not in _OVERRIDABLE:
            raise _fail(f"profiles.{profile}.{key}", "unknown key")
    merged = {**{k: v for k, v in content.items() if k != "profiles"}, **prof}

    cfg = load_config(cdir)
    cutoff = cfg.data.holdout.cutoff

    for key in ("asset", "price_source", "alpha", "ljung_box_lags", "arch_lm_lags", "acf_max_lag",
                "rolling_vol_window", "adf_regression", "diagnostics", "outputs",
                "eda_start", "comparison_start", "grid"):
        if key not in merged:
            raise _fail(key, "missing required key")

    try:
        asset = resolve_asset(str(merged["asset"]), cfg).ticker
    except UnknownAssetError as exc:
        raise _fail("asset", str(exc)) from None
    price_source = _choice("price_source", merged["price_source"], tuple(PRICE_SOURCES))

    alpha = merged["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 0.5:
        raise _fail("alpha", f"must be a number with 0 < alpha < 0.5, got {alpha!r}")

    lags = merged["ljung_box_lags"]
    if (not isinstance(lags, list) or not lags or not all(_is_int(x) and x >= 1 for x in lags)
            or any(b <= a for a, b in zip(lags, lags[1:]))):
        raise _fail("ljung_box_lags", f"must be a non-empty, strictly increasing list of integers >= 1, "
                                      f"got {lags!r}")

    adf = merged["adf_regression"]
    if not isinstance(adf, dict) or set(adf) != {"log_price", "log_return"}:
        raise _fail("adf_regression", "must have exactly the keys log_price and log_return")
    for k, v in adf.items():
        _choice(f"adf_regression.{k}", v, ADF_REGRESSIONS)

    diag = merged["diagnostics"]
    if not isinstance(diag, dict) or set(diag) != {"target", "horizon"}:
        raise _fail("diagnostics", "must have exactly the keys target and horizon")
    d_target = _choice("diagnostics.target", diag["target"], TARGETS)
    if not _is_int(diag["horizon"]) or diag["horizon"] not in HORIZONS:
        raise _fail("diagnostics.horizon", f"must be in {list(HORIZONS)}, got {diag['horizon']!r}")

    eda_start = _date("eda_start", merged["eda_start"])
    comparison_start = _date("comparison_start", merged["comparison_start"])
    if eda_start >= cutoff:
        raise _fail("eda_start", f"must be before the holdout cutoff {cutoff}, got {eda_start}")
    if comparison_start < eda_start:
        raise _fail("comparison_start", f"must not be before eda_start {eda_start}, got {comparison_start}")
    if comparison_start >= cutoff:
        raise _fail("comparison_start", f"must be before the holdout cutoff {cutoff}, got {comparison_start}")

    outputs_root = None
    if merged.get("outputs_root") is not None:
        raw_root = merged["outputs_root"]
        if not isinstance(raw_root, str) or not raw_root:
            raise _fail("outputs_root", "must be a path string")
        outputs_root = Path(raw_root) if Path(raw_root).is_absolute() else root / raw_root

    return AnalysisSettings(
        profile=profile,
        asset=asset,
        price_source=price_source,
        alpha=float(alpha),
        ljung_box_lags=tuple(int(x) for x in lags),
        arch_lm_lags=_int("arch_lm_lags", merged["arch_lm_lags"], 1),
        acf_max_lag=_int("acf_max_lag", merged["acf_max_lag"], 1),
        rolling_vol_window=_int("rolling_vol_window", merged["rolling_vol_window"], 2),
        adf_regression=MappingProxyType(dict(adf)),
        eda_start=eda_start,
        comparison_start=comparison_start,
        grid=_grid(merged["grid"]),
        diagnostics_target=d_target,
        diagnostics_horizon=int(diag["horizon"]),
        outputs_root=outputs_root,
        outputs=_outputs(merged["outputs"], root, outputs_root),
        cutoff=cutoff,
    )
