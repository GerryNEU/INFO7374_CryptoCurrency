"""Model registry: the one place consumers find forecasters (spec 006, contracts/registry.md).

The UI (006), the backtester (007) and the leaderboard (008) build models only through this module,
so adding a model is one new ``ModelSpec`` line and no consumer change (FR-010).

Spec 010 adds the direction classifiers (``kind="classifier"``, target ``"direction"``): they follow
the separately declared ``DirectionClassifier`` contract (constitution 2.1.0 §III), and consumers
branch on ``ModelSpec.kind``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping

from src.models.base import BaseForecaster
from src.models.direction import (DirectionClassifier, LSTMDirectionClassifier, RNNDirectionClassifier,
                                  load_direction_config)
from src.models.garch import GarchForecaster, load_garch_config
from src.models.kalman import KalmanForecaster, load_kalman_config
from src.models.lstm import LSTMForecaster
from src.models.naive import NaiveForecaster
from src.models.recurrent import load_recurrent_config
from src.models.rnn import RNNForecaster

TARGETS: tuple[str, ...] = ("price", "log_return")
DIRECTION_TARGET = "direction"
BASELINE_KEY = "naive"
Kind = Literal["forecaster", "classifier"]


@dataclass(frozen=True)
class ModelSpec:
    """One registry entry (data-model.md ModelSpec)."""

    key: str
    label: str
    cls: type[BaseForecaster] | type[DirectionClassifier]
    targets: tuple[str, ...] = TARGETS
    user_selectable: bool = True
    kind: Kind = "forecaster"


_SPECS = (
    ModelSpec("garch", "GARCH(1,1)", GarchForecaster),
    ModelSpec("kalman", "Kalman Filter", KalmanForecaster),
    ModelSpec("rnn", "RNN", RNNForecaster),
    ModelSpec("lstm", "LSTM", LSTMForecaster),
    ModelSpec("rnn_dir", "RNN direction classifier", RNNDirectionClassifier, targets=(DIRECTION_TARGET,),
              kind="classifier"),
    ModelSpec("lstm_dir", "LSTM direction classifier", LSTMDirectionClassifier,
              targets=(DIRECTION_TARGET,), kind="classifier"),
    ModelSpec(BASELINE_KEY, "Naive (last value)", NaiveForecaster, user_selectable=False),
)
_REGISTRY: dict[str, ModelSpec] = {s.key: s for s in _SPECS}
REGISTRY: Mapping[str, ModelSpec] = MappingProxyType(_REGISTRY)

_CONFIG_LOADERS: dict[str, Callable[[], Any]] = {
    "garch": load_garch_config,
    "kalman": load_kalman_config,
    "rnn": lambda: load_recurrent_config("rnn"),
    "lstm": lambda: load_recurrent_config("lstm"),
    "rnn_dir": lambda: load_direction_config("rnn_dir"),
    "lstm_dir": lambda: load_direction_config("lstm_dir"),
}


def get(key: str) -> ModelSpec:
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(_REGISTRY)}") from None


def selectable(kind: Kind | None = None) -> list[ModelSpec]:
    """Models offered to the user in display order (forecasters, then classifiers; no baseline)."""
    return [s for s in _REGISTRY.values() if s.user_selectable and (kind is None or s.kind == kind)]


def is_classifier(key: str) -> bool:
    """True for a registered direction classifier (unknown keys are not classifiers)."""
    spec = _REGISTRY.get(key)
    return spec is not None and spec.kind == "classifier"


def build(key: str, target: str, horizon: int, **overrides: Any) -> BaseForecaster | DirectionClassifier:
    """A fresh, unfitted model; ``overrides`` go to the constructor (tests use tiny settings).

    Classifiers ignore ``target`` (their target is always ``"direction"``, FR-019b).
    """
    spec = get(key)
    if spec.kind == "classifier":
        return spec.cls(horizon, **overrides)
    if target not in spec.targets:
        raise ValueError(f"model {key!r} does not support target {target!r}; supported: {spec.targets}")
    return spec.cls(target, horizon, **overrides)


def model_config(key: str) -> dict[str, Any]:
    """Resolved hyperparameters of ``key`` from its ``configs/models/<key>.yaml`` ({} if none)."""
    get(key)
    loader = _CONFIG_LOADERS.get(key)
    return {} if loader is None else asdict(loader())
