"""Model registry: the one place consumers find forecasters (spec 006, contracts/registry.md).

The UI (006), the backtester (007) and the leaderboard (008) build models only through this module,
so adding a model is one new ``ModelSpec`` line and no consumer change (FR-010).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from src.models.base import BaseForecaster
from src.models.garch import GarchForecaster, load_garch_config
from src.models.kalman import KalmanForecaster, load_kalman_config
from src.models.lstm import LSTMForecaster
from src.models.naive import NaiveForecaster
from src.models.recurrent import load_recurrent_config
from src.models.rnn import RNNForecaster

TARGETS: tuple[str, ...] = ("price", "log_return")
BASELINE_KEY = "naive"


@dataclass(frozen=True)
class ModelSpec:
    """One registry entry (data-model.md ModelSpec)."""

    key: str
    label: str
    cls: type[BaseForecaster]
    targets: tuple[str, ...] = TARGETS
    user_selectable: bool = True


_SPECS = (
    ModelSpec("garch", "GARCH(1,1)", GarchForecaster),
    ModelSpec("kalman", "Kalman Filter", KalmanForecaster),
    ModelSpec("rnn", "RNN", RNNForecaster),
    ModelSpec("lstm", "LSTM", LSTMForecaster),
    ModelSpec(BASELINE_KEY, "Naive (last value)", NaiveForecaster, user_selectable=False),
)
_REGISTRY: dict[str, ModelSpec] = {s.key: s for s in _SPECS}
REGISTRY: Mapping[str, ModelSpec] = MappingProxyType(_REGISTRY)

_CONFIG_LOADERS: dict[str, Callable[[], Any]] = {
    "garch": load_garch_config,
    "kalman": load_kalman_config,
    "rnn": lambda: load_recurrent_config("rnn"),
    "lstm": lambda: load_recurrent_config("lstm"),
}


def get(key: str) -> ModelSpec:
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(_REGISTRY)}") from None


def selectable() -> list[ModelSpec]:
    """The guideline models offered to the user, in display order (the baseline is excluded)."""
    return [s for s in _REGISTRY.values() if s.user_selectable]


def build(key: str, target: str, horizon: int, **overrides: Any) -> BaseForecaster:
    """A fresh, unfitted forecaster; ``overrides`` go to the constructor (tests use tiny settings)."""
    spec = get(key)
    if target not in spec.targets:
        raise ValueError(f"model {key!r} does not support target {target!r}; supported: {spec.targets}")
    return spec.cls(target, horizon, **overrides)


def model_config(key: str) -> dict[str, Any]:
    """Resolved hyperparameters of ``key`` from its ``configs/models/<key>.yaml`` ({} if none)."""
    get(key)
    loader = _CONFIG_LOADERS.get(key)
    return {} if loader is None else asdict(loader())
