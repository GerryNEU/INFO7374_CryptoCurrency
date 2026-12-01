"""Model registry (spec 006, contracts/registry.md)."""

import pytest

from src.models import registry
from src.models.base import BaseForecaster

TINY = {"hidden_size": 4, "n_layers": 1, "max_epochs": 3, "patience": 2}


def test_keys_and_order():
    assert list(registry.REGISTRY) == ["garch", "kalman", "rnn", "lstm", "naive"]


def test_key_matches_forecaster_name():
    for key, spec in registry.REGISTRY.items():
        assert spec.key == key
        assert spec.cls.name == key
        assert issubclass(spec.cls, BaseForecaster)


def test_labels_unique_and_non_empty():
    labels = [s.label for s in registry.REGISTRY.values()]
    assert all(labels) and len(set(labels)) == len(labels)


def test_selectable_excludes_baseline():
    keys = [s.key for s in registry.selectable()]
    assert keys == ["garch", "kalman", "rnn", "lstm"]
    assert registry.BASELINE_KEY == "naive"
    assert registry.get("naive").user_selectable is False


@pytest.mark.parametrize("key", ["garch", "kalman", "rnn", "lstm", "naive"])
@pytest.mark.parametrize("target", ["price", "log_return"])
def test_build_returns_unfitted_model(key, target):
    assert target in registry.get(key).targets
    m = registry.build(key, target, 5)
    assert isinstance(m, registry.get(key).cls)
    assert m.target == target and m.horizon == 5
    assert not m.is_fitted


def test_build_passes_overrides():
    m = registry.build("rnn", "log_return", 1, **TINY)
    assert m.config.hidden_size == 4 and m.config.max_epochs == 3


def test_build_returns_fresh_instances():
    assert registry.build("garch", "price", 1) is not registry.build("garch", "price", 1)


def test_unknown_key():
    with pytest.raises(KeyError, match="known: garch, kalman, rnn, lstm, naive"):
        registry.build("arima", "price", 1)


def test_unsupported_target(monkeypatch):
    spec = registry.get("garch")
    monkeypatch.setattr(registry, "_REGISTRY", {**registry._REGISTRY,
                                                "garch": registry.ModelSpec(spec.key, spec.label,
                                                                            spec.cls, ("log_return",))})
    with pytest.raises(ValueError, match="does not support target 'price'"):
        registry.build("garch", "price", 1)


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        registry.REGISTRY["x"] = registry.get("garch")  # type: ignore[index]


def test_model_config():
    assert registry.model_config("naive") == {}
    lstm = registry.model_config("lstm")
    assert lstm["hidden_size"] == 16 and lstm["max_epochs"] == 200
    assert registry.model_config("garch")["init_variance"] == "unconditional"
    assert registry.model_config("kalman")["state_model"] in {"local_level", "local_linear_trend"}
