"""configs/models/garch.yaml loading and validation (contracts/config_schema.md)."""

from __future__ import annotations

import pytest

from src.data.errors import ConfigError
from src.models.garch import GarchConfig, GarchForecaster, load_garch_config

FILE = "models/garch.yaml"


def test_defaults_from_committed_file():
    assert load_garch_config() == GarchConfig()
    cfg = load_garch_config()
    assert cfg.init_variance == "unconditional"
    assert cfg.dist == "normal"
    assert cfg.interval_level == 0.95
    assert cfg.min_train_obs == 250
    assert cfg.scale == 100.0


@pytest.mark.parametrize("key, value", [
    ("init_variance", "ARCH"),
    ("dist", "cauchy"),
    ("interval_level", 0.0),
    ("interval_level", 1.0),
    ("interval_level", "high"),
    ("min_train_obs", 5),
    ("min_train_obs", 3.5),
    ("min_train_obs", True),
    ("scale", 0.0),
    ("scale", -1.0),
    ("init_denominator_tol", 0.0),
    ("min_return_std", -1e-3),
    ("min_return_std", float("nan")),
])
def test_out_of_domain_value_in_file(tmp_config_dir, key, value):
    tmp_config_dir.set(FILE, key, value)
    with pytest.raises(ConfigError) as exc:
        load_garch_config()
    msg = str(exc.value)
    assert FILE in msg and key in msg


def test_init_variance_error_lists_both_values(tmp_config_dir):
    tmp_config_dir.set(FILE, "init_variance", "ARCH")
    with pytest.raises(ConfigError, match="unconditional") as exc:
        load_garch_config()
    assert "guideline" in str(exc.value)


def test_unknown_key_in_file(tmp_config_dir):
    tmp_config_dir.set(FILE, "p", 2)
    with pytest.raises(ConfigError, match="unknown key"):
        load_garch_config()


def test_missing_file(tmp_config_dir):
    (tmp_config_dir.dir / "models" / "garch.yaml").unlink()
    with pytest.raises(ConfigError, match="file not found"):
        load_garch_config()


def test_missing_key_takes_default(tmp_config_dir):
    content = tmp_config_dir.read(FILE)
    del content["dist"]
    tmp_config_dir.write(FILE, content)
    assert load_garch_config().dist == "normal"


def test_overrides_win_and_are_validated(tmp_config_dir):
    tmp_config_dir.set(FILE, "dist", "t")
    cfg = load_garch_config(init_variance="guideline")
    assert cfg.init_variance == "guideline" and cfg.dist == "t"
    assert load_garch_config(dist="normal").dist == "normal"
    with pytest.raises(ConfigError, match="interval_level"):
        load_garch_config(interval_level=2.0)
    with pytest.raises(ConfigError, match="unknown"):
        load_garch_config(bogus=1)


def test_reads_from_env_config_dir(tmp_config_dir):
    tmp_config_dir.set(FILE, "interval_level", 0.9)
    assert load_garch_config().interval_level == 0.9
    assert GarchForecaster("log_return", 1).config.interval_level == 0.9


def test_constructor_validates_at_build_time():
    with pytest.raises(ConfigError, match="guideline"):
        GarchForecaster("log_return", 1, init_variance="ARCH")
    m = GarchForecaster("price", 5, init_variance="guideline")
    assert m.config.init_variance == "guideline"
    assert m.hyperparams == {"init_variance": "guideline"}


def test_from_config_passes_overrides():
    m = GarchForecaster.from_config("log_return", dist="t")
    assert m.config.dist == "t"
    assert m.horizon == 1
