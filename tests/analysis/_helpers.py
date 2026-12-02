"""Shared helpers for the analysis tests (spec 009 T006). Test-only; never imported by ``src/``."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from tests.conftest import FakeFetcher, TmpConfig
from tests.models.garch_sim import simulate_garch

FIXED_TODAY = date(2026, 10, 1)       # injected "today" for every run_holdout call in tests
CUTOFF = date(2026, 6, 1)
SOURCE_START = "2017-06-01"
TINY_NN = {"hidden_size": 4, "n_layers": 1, "max_epochs": 3, "patience": 2}
TINY = {"rnn": TINY_NN, "lstm": TINY_NN}

# about 500 rows before the cutoff: 365 training rows + a few 30-row test folds
TINY_COMPARISON_START = "2025-01-15"
TINY_EDA_START = "2024-01-01"


def synthetic_btc(start: str = SOURCE_START, end: date | str = FIXED_TODAY, seed: int = 7,
                  p0: float = 5000.0) -> pd.DataFrame:
    """7-day OHLCV frame whose log returns follow a GARCH(1,1), so ARCH effects are present."""
    dates = pd.date_range(start, end, freq="D")
    r = simulate_garch(len(dates), mu=4e-4, omega=2e-5, alpha=0.10, beta=0.85, seed=seed)
    r[0] = 0.0
    close = p0 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996,
         "close": close, "adj_close": close,
         "volume": np.random.default_rng(seed).uniform(1e6, 2e6, len(dates))},
        index=pd.DatetimeIndex(dates, name="date"),
    )


def btc_fetcher(frame: pd.DataFrame | None = None) -> FakeFetcher:
    return FakeFetcher({"BTC-USD": synthetic_btc() if frame is None else frame}, use_fixtures=False)


def write_analysis(cfg: TmpConfig, *, profile: str = "report", **overrides: Any) -> None:
    """Rewrite ``analysis.yaml`` in the temp config: top-level keys or ``profiles.<profile>`` keys.

    Keys ``eda_start``, ``comparison_start``, ``grid`` and ``outputs_root`` go into the profile;
    everything else goes to the top level.
    """
    content = cfg.read("analysis.yaml")
    prof = content["profiles"].setdefault(profile, {})
    for key, value in overrides.items():
        if key in ("eda_start", "comparison_start", "grid", "outputs_root"):
            prof[key] = value
        else:
            content[key] = value
    cfg.write("analysis.yaml", content)


def tiny_analysis(cfg: TmpConfig, **overrides: Any) -> None:
    """Small grid and late start dates on the ``report`` profile (fast tests)."""
    base: dict[str, Any] = {
        "eda_start": TINY_EDA_START,
        "comparison_start": TINY_COMPARISON_START,
        "grid": [{"models": ["garch", "kalman"], "targets": ["log_return"], "horizons": [1]}],
    }
    base.update(overrides)
    write_analysis(cfg, **base)


def set_mode(cfg: TmpConfig, mode: str) -> None:
    cfg.set("data.yaml", "holdout.mode", mode)


def read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())
