"""Shared test fixtures.

Every test runs against a temporary copy of ``configs/`` (autouse), so the real ``data/`` cache
and holdout access log are never touched, and the holdout mode can be flipped per test.
"""

from __future__ import annotations

import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.errors import DataUnavailableError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CONFIG_ENV = "INFO7374_CONFIG_DIR"

COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]

# Ticker -> fixture file used by the default FakeFetcher.
FIXTURE_MAP = {
    "BTC-USD": "btc_7d",
    "EURUSD=X": "eurusd_weekday",
    "^GSPC": "spx_weekday_holiday",
    "^VIX": "spx_weekday_holiday",
    "CL=F": "cl_negative",
    "ETH-USD": "eth_late_start",
    "DX-Y.NYB": "factor_long_gap",
}

SEVEN_DAY = {"BTC-USD", "ETH-USD"}


def load_fixture(name: str) -> pd.DataFrame:
    df = pd.read_csv(FIXTURES / f"{name}.csv", parse_dates=["date"], index_col="date")
    return df[COLUMNS].astype("float64")


def synthetic_ohlcv(
    n: int | None = None,
    calendar: str = "7d",
    seed: int = 0,
    start: str = "2015-01-01",
    end: str | None = None,
    vol: float = 0.01,
    p0: float = 100.0,
    volume: bool = True,
) -> pd.DataFrame:
    """Random-walk OHLCV frame on a 7-day or weekday calendar."""
    if end is not None:
        dates = (pd.date_range(start, end, freq="D") if calendar == "7d"
                 else pd.bdate_range(start, end))
    else:
        assert n is not None, "give n or end"
        dates = (pd.date_range(start, periods=n, freq="D") if calendar == "7d"
                 else pd.bdate_range(start, periods=n))
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, vol, len(dates))
    r[0] = 0.0
    close = p0 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[close[0]], close[:-1]])
    df = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.005,
            "low": np.minimum(open_, close) * 0.995,
            "close": close,
            "adj_close": close,
            "volume": rng.uniform(1e6, 2e6, len(dates)) if volume else np.zeros(len(dates)),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    return df


class FakeFetcher:
    """Offline stand-in for ``YFinanceFetcher``.

    Serves frames from ``frames`` (default: the CSV fixtures); any other ticker gets a
    deterministic synthetic history from 2015-01-01 to 2026-11-30. Records every call.
    """

    def __init__(self, frames: dict[str, pd.DataFrame] | None = None, *, use_fixtures: bool = True):
        self.frames: dict[str, pd.DataFrame] = {}
        if use_fixtures:
            self.frames.update({t: load_fixture(f) for t, f in FIXTURE_MAP.items()})
        if frames:
            self.frames.update(frames)
        self.calls: list[tuple[str, date, date]] = []
        self.fail: set[str] = set()

    def _frame(self, ticker: str) -> pd.DataFrame:
        if ticker not in self.frames:
            seed = sum(ord(c) for c in ticker)
            calendar = "7d" if ticker in SEVEN_DAY else "weekday"
            self.frames[ticker] = synthetic_ohlcv(
                calendar=calendar, seed=seed, start="2015-01-01", end="2026-11-30",
                volume=not ticker.endswith("=X"),
            )
        return self.frames[ticker]

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((ticker, start, end))
        if ticker in self.fail:
            raise DataUnavailableError(f"{ticker}: simulated provider failure for {start}..{end}")
        df = self._frame(ticker)
        out = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))].copy()
        if out.empty:
            raise DataUnavailableError(f"{ticker}: no data for {start}..{end}")
        return out

    def calls_for(self, ticker: str) -> list[tuple[str, date, date]]:
        return [c for c in self.calls if c[0] == ticker]


class TmpConfig:
    """A temporary, editable copy of ``configs/`` wired in through ``INFO7374_CONFIG_DIR``."""

    def __init__(self, root: Path):
        self.root = root
        self.dir = root / "configs"
        shutil.copytree(ROOT / "configs", self.dir)
        self.set("data.yaml", "cache_dir", str(root / "data" / "raw"))
        self.set("data.yaml", "holdout.access_log", str(root / "data" / "holdout_access.log"))
        self.set("validation.yaml", "final_eval_log", str(root / "data" / "final_eval_runs.log"))

    @property
    def cache_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def access_log(self) -> Path:
        return self.root / "data" / "holdout_access.log"

    @property
    def final_eval_log(self) -> Path:
        return self.root / "data" / "final_eval_runs.log"

    def read(self, file: str) -> dict[str, Any]:
        return yaml.safe_load((self.dir / file).read_text())

    def write(self, file: str, content: dict[str, Any]) -> None:
        (self.dir / file).write_text(yaml.safe_dump(content, sort_keys=False))

    def set(self, file: str, dotted_key: str, value: Any) -> None:
        content = self.read(file)
        node = content
        *parents, leaf = dotted_key.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
        self.write(file, content)


@pytest.fixture(autouse=True)
def tmp_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TmpConfig:
    cfg = TmpConfig(tmp_path)
    monkeypatch.setenv(CONFIG_ENV, str(cfg.dir))
    return cfg


@pytest.fixture
def fake_fetcher() -> FakeFetcher:
    return FakeFetcher()


@pytest.fixture
def cutoff() -> date:
    return date(2026, 6, 1)


def day(s: str) -> date:
    return date.fromisoformat(s)


def plus(d: date, n: int) -> date:
    return d + timedelta(days=n)
