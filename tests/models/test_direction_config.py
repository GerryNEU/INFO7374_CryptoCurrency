"""configs/models/{rnn_dir,lstm_dir}.yaml loading and validation (spec 010; contracts/config_schema.md,
data-model.md DirectionConfig)."""

import pytest

from src.data.errors import ConfigError
from src.models.direction import DIRECTION_FIELDS, DirectionConfig, load_direction_config

PRODUCTION = dict(n_layers=2, hidden_size=16, window=20, dropout=0.0, learning_rate=0.001,
                  batch_size=32, max_epochs=200, patience=10, min_delta=0.0, grad_clip=1.0,
                  val_fraction=0.15, min_fit_samples=32, class_weighting="inverse_frequency",
                  band_k=0.25, collapse_share=0.95)


@pytest.mark.parametrize("name", ["rnn_dir", "lstm_dir"])
def test_production_values_and_seed_from_experiment(name, tmp_config_dir):
    cfg = load_direction_config(name)
    assert isinstance(cfg, DirectionConfig)
    for key, value in PRODUCTION.items():
        assert getattr(cfg, key) == value, key
    assert cfg.seed == tmp_config_dir.read("experiment.yaml")["seed"]
    assert set(DIRECTION_FIELDS) == set(PRODUCTION) | {"seed"}


def test_overrides_take_precedence():
    cfg = load_direction_config("lstm_dir", {"hidden_size": 4, "band_k": 0.5, "class_weighting": "none",
                                             "grad_clip": None, "seed": 3})
    assert (cfg.hidden_size, cfg.band_k, cfg.class_weighting, cfg.grad_clip, cfg.seed) == (4, 0.5, "none",
                                                                                           None, 3)


def test_yaml_edit_is_picked_up(tmp_config_dir):
    tmp_config_dir.set("models/rnn_dir.yaml", "labels.band_k", 1.0)
    assert load_direction_config("rnn_dir").band_k == 1.0


def test_unknown_override_is_type_error():
    with pytest.raises(TypeError, match="interval_level"):
        load_direction_config("rnn_dir", {"interval_level": 0.9})


BAD = [("n_layers", 0), ("n_layers", 4), ("hidden_size", 0), ("window", 0), ("dropout", 1.0),
       ("learning_rate", 0), ("batch_size", 0), ("max_epochs", 0), ("patience", 0),
       ("min_delta", -1), ("grad_clip", 0), ("val_fraction", 0.5), ("min_fit_samples", 0),
       ("class_weighting", "balanced"), ("class_weighting", 1), ("band_k", -0.1), ("band_k", 5.5),
       ("band_k", True), ("collapse_share", 1 / 3), ("collapse_share", 1.01), ("collapse_share", "x"),
       ("seed", -1)]


@pytest.mark.parametrize("field,value", BAD)
def test_invalid_override_names_field(field, value):
    with pytest.raises(ValueError, match=field) as err:
        load_direction_config("lstm_dir", {field: value})
    assert "must be" in str(err.value)


def test_bounds_are_inclusive_where_documented():
    assert load_direction_config("rnn_dir", {"band_k": 0}).band_k == 0.0
    assert load_direction_config("rnn_dir", {"band_k": 5}).band_k == 5.0
    assert load_direction_config("rnn_dir", {"collapse_share": 1}).collapse_share == 1.0


SECTION = {"n_layers": "architecture", "window": "inputs", "max_epochs": "training",
           "class_weighting": "training", "band_k": "labels", "collapse_share": "diagnostics"}


@pytest.mark.parametrize("field,value", [b for b in BAD if b[0] in SECTION])
def test_invalid_yaml_value_is_config_error(field, value, tmp_config_dir):
    tmp_config_dir.set("models/lstm_dir.yaml", f"{SECTION[field]}.{field}", value)
    with pytest.raises(ConfigError, match=rf"models/lstm_dir.yaml: {SECTION[field]}.{field}"):
        load_direction_config("lstm_dir")


def test_missing_and_unknown_keys(tmp_config_dir):
    content = tmp_config_dir.read("models/rnn_dir.yaml")
    del content["labels"]["band_k"]
    tmp_config_dir.write("models/rnn_dir.yaml", content)
    with pytest.raises(ConfigError, match="labels.band_k: missing"):
        load_direction_config("rnn_dir")
    content["labels"]["band_k"] = 0.25
    content["labels"]["band"] = 0.1
    tmp_config_dir.write("models/rnn_dir.yaml", content)
    with pytest.raises(ConfigError, match="labels.band: unknown key"):
        load_direction_config("rnn_dir")
    del content["labels"]["band"]
    content["uncertainty"] = {"interval_level": 0.95}
    tmp_config_dir.write("models/rnn_dir.yaml", content)
    with pytest.raises(ConfigError, match="uncertainty: unknown key"):
        load_direction_config("rnn_dir")


def test_missing_file_is_config_error(tmp_config_dir):
    (tmp_config_dir.dir / "models" / "lstm_dir.yaml").unlink()
    with pytest.raises(ConfigError, match="lstm_dir.yaml"):
        load_direction_config("lstm_dir")
