"""configs/models/{rnn,lstm}.yaml loading and validation (spec 005 FR-021, FR-022; contracts/config_schema.md)."""

import pytest

from src.data.errors import ConfigError
from src.models.recurrent import FIELDS, RecurrentConfig, load_recurrent_config

PRODUCTION = dict(n_layers=2, hidden_size=16, window=20, dropout=0.0, learning_rate=0.001,
                  batch_size=32, max_epochs=200, patience=10, min_delta=0.0, grad_clip=1.0,
                  val_fraction=0.15, min_fit_samples=32, interval_level=0.95,
                  collapse_threshold=0.10)


@pytest.mark.parametrize("name", ["rnn", "lstm"])
def test_production_values_and_seed_from_experiment(name, tmp_config_dir):
    cfg = load_recurrent_config(name)
    assert isinstance(cfg, RecurrentConfig)
    for key, value in PRODUCTION.items():
        assert getattr(cfg, key) == value, key
    assert cfg.seed == tmp_config_dir.read("experiment.yaml")["seed"]


def test_overrides_take_precedence():
    cfg = load_recurrent_config("lstm", {"hidden_size": 4, "max_epochs": 3, "seed": 7, "grad_clip": None})
    assert (cfg.hidden_size, cfg.max_epochs, cfg.seed, cfg.grad_clip) == (4, 3, 7, None)


def test_yaml_edit_is_picked_up(tmp_config_dir):
    tmp_config_dir.set("models/rnn.yaml", "architecture.hidden_size", 8)
    assert load_recurrent_config("rnn").hidden_size == 8


def test_unknown_override_is_type_error():
    with pytest.raises(TypeError, match="hidden"):
        load_recurrent_config("rnn", {"hidden": 3})


BAD = [("n_layers", 0), ("n_layers", 4), ("hidden_size", 0), ("window", 0), ("dropout", 1.0),
       ("dropout", -0.1), ("learning_rate", 0), ("batch_size", 0), ("max_epochs", 0),
       ("patience", 0), ("min_delta", -1), ("grad_clip", 0), ("val_fraction", 0),
       ("val_fraction", 0.5), ("min_fit_samples", 0), ("interval_level", 1.0),
       ("interval_level", 0), ("collapse_threshold", 1.0), ("seed", -1), ("n_layers", 2.5),
       ("hidden_size", True), ("learning_rate", "fast")]


@pytest.mark.parametrize("field,value", BAD)
def test_invalid_override_names_field_and_range(field, value):
    with pytest.raises(ValueError, match=field) as err:
        load_recurrent_config("lstm", {field: value})
    assert "must be" in str(err.value)


SECTION = {"n_layers": "architecture", "hidden_size": "architecture", "window": "inputs",
           "max_epochs": "training", "val_fraction": "training", "interval_level": "uncertainty",
           "collapse_threshold": "diagnostics"}


@pytest.mark.parametrize("field,value", [b for b in BAD if b[0] in SECTION])
def test_invalid_yaml_value_is_config_error(field, value, tmp_config_dir):
    tmp_config_dir.set("models/lstm.yaml", f"{SECTION[field]}.{field}", value)
    with pytest.raises(ConfigError, match=rf"models/lstm.yaml: {SECTION[field]}.{field}"):
        load_recurrent_config("lstm")


def test_missing_and_unknown_yaml_keys(tmp_config_dir):
    content = tmp_config_dir.read("models/rnn.yaml")
    del content["training"]["patience"]
    tmp_config_dir.write("models/rnn.yaml", content)
    with pytest.raises(ConfigError, match="training.patience: missing"):
        load_recurrent_config("rnn")
    content["training"]["patience"] = 10
    content["training"]["shuffle"] = True
    tmp_config_dir.write("models/rnn.yaml", content)
    with pytest.raises(ConfigError, match="training.shuffle: unknown key"):
        load_recurrent_config("rnn")


def test_missing_file_is_config_error(tmp_config_dir):
    (tmp_config_dir.dir / "models" / "rnn.yaml").unlink()
    with pytest.raises(ConfigError, match="rnn.yaml"):
        load_recurrent_config("rnn")


def test_null_grad_clip_in_yaml(tmp_config_dir):
    tmp_config_dir.set("models/rnn.yaml", "training.grad_clip", None)
    assert load_recurrent_config("rnn").grad_clip is None


def test_fields_cover_dataclass():
    assert set(FIELDS) == set(PRODUCTION) | {"seed"}
