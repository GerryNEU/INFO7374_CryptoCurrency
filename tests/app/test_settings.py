"""App settings from configs/app.yaml (spec 006, data-model.md AppSettings)."""

from datetime import date

import pytest

from src.app.settings import AppSettings, default_dates, load_app_settings
from src.data.errors import ConfigError

CUTOFF = date(2026, 6, 1)


def test_real_defaults():
    s = load_app_settings()
    assert isinstance(s, AppSettings)
    assert s.default_asset == "BTC-USD"
    assert s.default_years == 5
    assert s.allowed_horizons == (1, 5, 10)
    assert s.default_scheme == "walk_forward"
    assert s.quick_split.test_fraction == 0.2
    assert s.quick_split.min_test_rows == 30
    assert s.quick_split.min_train_rows == 120
    assert s.slow_models == ("rnn", "lstm")


@pytest.mark.parametrize("key,value,match", [
    ("default_asset", "AAPL", "default_asset"),
    ("default_years", 0, "default_years"),
    ("allowed_horizons", [], "allowed_horizons"),
    ("allowed_horizons", [0, 1], "allowed_horizons"),
    ("allowed_horizons", [5, 10], "allowed_horizons"),        # misses experiment horizon 1
    ("default_scheme", "kfold", "default_scheme"),
    ("quick_split.test_fraction", 0.0, "quick_split.test_fraction"),
    ("quick_split.test_fraction", 1.0, "quick_split.test_fraction"),
    ("quick_split.min_test_rows", 5, "quick_split.min_test_rows"),   # < max horizon 10
    ("quick_split.min_train_rows", 0, "quick_split.min_train_rows"),
    ("slow_models", ["rnn", "prophet"], "slow_models"),
])
def test_invalid_values(tmp_config_dir, key, value, match):
    tmp_config_dir.set("app.yaml", key, value)
    with pytest.raises(ConfigError, match=rf"app\.yaml: {match}"):
        load_app_settings()


def test_unknown_and_missing_keys(tmp_config_dir):
    content = tmp_config_dir.read("app.yaml")
    tmp_config_dir.write("app.yaml", {**content, "theme": "dark"})
    with pytest.raises(ConfigError, match=r"app\.yaml: theme: unknown key"):
        load_app_settings()
    del content["slow_models"]
    tmp_config_dir.write("app.yaml", content)
    with pytest.raises(ConfigError, match=r"app\.yaml: slow_models: missing"):
        load_app_settings()


def test_missing_file(tmp_config_dir):
    (tmp_config_dir.dir / "app.yaml").unlink()
    with pytest.raises(ConfigError, match=r"app\.yaml"):
        load_app_settings()


def test_default_dates_dev_mode():
    start, end = default_dates(load_app_settings())
    assert end == date(2026, 5, 31)
    assert start == date(2021, 5, 31)


def test_default_dates_final_eval(tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    start, end = default_dates(load_app_settings(), today=date(2026, 12, 1))
    assert end == date(2026, 12, 1) and start == date(2021, 12, 1)
