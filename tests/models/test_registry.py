"""Model registry (spec 006, contracts/registry.md)."""

import pytest

from src.models import registry
from src.models.base import BaseForecaster

TINY = {"hidden_size": 4, "n_layers": 1, "max_epochs": 3, "patience": 2}


def test_keys_and_order():
    assert list(registry.REGISTRY) == ["garch", "kalman", "rnn", "lstm", "rnn_dir", "lstm_dir", "naive"]


def test_key_matches_model_name_and_kind():
    from src.models.direction import DirectionClassifier
    for key, spec in registry.REGISTRY.items():
        assert spec.key == key
        assert spec.cls.name == key
        base = DirectionClassifier if spec.kind == "classifier" else BaseForecaster
        assert issubclass(spec.cls, base)


def test_labels_unique_and_non_empty():
    labels = [s.label for s in registry.REGISTRY.values()]
    assert all(labels) and len(set(labels)) == len(labels)


def test_selectable_excludes_baseline():
    keys = [s.key for s in registry.selectable()]
    assert keys == ["garch", "kalman", "rnn", "lstm", "rnn_dir", "lstm_dir"]
    assert [s.key for s in registry.selectable(kind="forecaster")] == ["garch", "kalman", "rnn", "lstm"]
    assert [s.key for s in registry.selectable(kind="classifier")] == ["rnn_dir", "lstm_dir"]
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
    with pytest.raises(KeyError, match="known: garch, kalman, rnn, lstm, rnn_dir, lstm_dir, naive"):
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


# ----------------------------------------------------------------------------- spec 010 classifiers


@pytest.mark.parametrize("key,label,cell", [("rnn_dir", "RNN direction classifier", "RNNDirectionClassifier"),
                                            ("lstm_dir", "LSTM direction classifier", "LSTMDirectionClassifier")])
def test_classifier_entries(key, label, cell):
    spec = registry.get(key)
    assert (spec.label, spec.cls.__name__, spec.targets, spec.kind, spec.user_selectable) == \
        (label, cell, ("direction",), "classifier", True)


def test_forecasters_default_to_forecaster_kind():
    for key in ("garch", "kalman", "rnn", "lstm", "naive"):
        assert registry.get(key).kind == "forecaster"


@pytest.mark.parametrize("target", ["price", "log_return", "direction"])
def test_build_classifier_ignores_target(target):
    m = registry.build("lstm_dir", target, 5, **TINY)
    assert m.horizon == 5 and m.target == "direction" and not m.is_fitted
    assert registry.is_classifier("lstm_dir") and not registry.is_classifier("garch")


def test_classifier_model_config():
    cfg = registry.model_config("lstm_dir")
    assert cfg["band_k"] == 0.25 and cfg["class_weighting"] == "inverse_frequency"
    assert "interval_level" not in cfg
