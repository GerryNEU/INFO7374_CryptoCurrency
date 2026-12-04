"""In-memory stores of the API process (spec 013, data-model.md Stores and Identifiers).

The equivalent of the Streamlit session state: finished runs and comparisons for the life of the
process, LRU-bounded backtests, leaderboards and market-data frames (research.md R4).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import asdict
from datetime import date
from typing import Any, Callable, Generic, Hashable, TypeVar

import pandas as pd

from src.app import service
from src.app.backtesting import ComparisonRequest
from src.app.service import RunRequest
from src.app.settings import AppSettings, load_app_settings
from src.data.cleaning import QualityReport

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
ID_LENGTH = 16


def _canonical(req: RunRequest | ComparisonRequest) -> str:
    def enc(v: Any) -> Any:
        if isinstance(v, date):
            return v.isoformat()
        if isinstance(v, tuple):
            return list(v)
        return v
    body = {k: enc(v) for k, v in asdict(req).items()}
    body["_kind"] = type(req).__name__
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def run_id(req: RunRequest) -> str:
    """data-model.md Identifiers: run_id — 16 hex chars of SHA-256 over the canonical request."""
    return hashlib.sha256(_canonical(req).encode()).hexdigest()[:ID_LENGTH]


def comparison_id(creq: ComparisonRequest) -> str:
    """data-model.md Identifiers: comparison_id — same rule over a ``ComparisonRequest``."""
    return hashlib.sha256(_canonical(creq).encode()).hexdigest()[:ID_LENGTH]


class LRU(Generic[K, V]):
    """A small thread-safe least-recently-used map with a fixed capacity."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._data: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: K, value: V) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class AppState:
    """Every store of one API app instance (tests get a fresh one per app)."""

    def __init__(self, settings: AppSettings | None = None):
        self.settings = settings or load_app_settings()
        cache = self.settings.api.cache
        self.runs: dict[str, service.RunResult] = {}                  # run_id → RunResult
        self.run_requests: dict[RunRequest, str] = {}                 # RunRequest → run_id
        self.comparisons: dict[str, Any] = {}                         # comparison_id → ComparisonRun
        self.backtests: LRU[tuple[str, Any], Any] = LRU(cache.backtest_entries)
        self.leaderboards: LRU[tuple[str, Any], Any] = LRU(cache.backtest_entries)
        self.data: LRU[tuple[str, date, date], tuple[pd.DataFrame, QualityReport]] = LRU(cache.data_entries)
        self._data_lock = threading.Lock()
        self._key_locks: dict[tuple[str, date, date], threading.Lock] = {}

    # -- runs
    def store_run(self, result: service.RunResult) -> str:
        rid = run_id(result.request)
        self.runs[rid] = result
        self.run_requests[result.request] = rid
        return rid

    def runs_by_request(self) -> dict[RunRequest, service.RunResult]:
        """The ``RunRequest → RunResult`` mapping ``backtesting`` uses for reuse."""
        return {req: self.runs[rid] for req, rid in list(self.run_requests.items())}

    # -- market data (the st.cache_data equivalent on top of the disk cache)
    def load_data(self, ticker: str, start: date, end: date,
                  loader: Callable[..., tuple[pd.DataFrame, QualityReport]] | None = None
                  ) -> tuple[pd.DataFrame, QualityReport]:
        key = (ticker, start, end)
        hit = self.data.get(key)
        if hit is not None:
            return hit
        with self._data_lock:
            lock = self._key_locks.setdefault(key, threading.Lock())
        with lock:                       # one download per key, even under concurrent requests
            hit = self.data.get(key)
            if hit is not None:
                return hit
            req = RunRequest(ticker=ticker, start=start, end=end, model="garch", target="price",
                             horizon=1, scheme="quick_split")
            value = (loader or service.load_data)(req, fetcher=service.get_fetcher())
            self.data.put(key, value)
            return value
