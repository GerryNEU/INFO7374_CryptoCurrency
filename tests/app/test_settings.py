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
    assert s.slow_models == ("rnn", "lstm", "rnn_dir", "lstm_dir")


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


# ----------------------------------------------------------------------------- 008 backtest_ui

def test_backtest_ui_defaults():
    b = load_app_settings().backtest_ui
    assert (b.max_cost_per_side, b.cost_step, b.max_dead_band, b.dead_band_step) == (
        0.01, 0.0005, 0.05, 0.0005)


@pytest.mark.parametrize("key,value", [
    ("max_cost_per_side", 0), ("max_cost_per_side", -0.01), ("max_cost_per_side", True),
    ("cost_step", 0.0), ("max_dead_band", "x"), ("dead_band_step", -1),
    ("cost_step", 0.02),             # step > max_cost_per_side
    ("dead_band_step", 0.06),        # step > max_dead_band
    ("max_cost_per_side", 0.0005),   # below the backtest.yaml cost default 0.001
])
def test_backtest_ui_invalid(tmp_config_dir, key, value):
    tmp_config_dir.set("app.yaml", f"backtest_ui.{key}", value)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\."):
        load_app_settings()


def test_backtest_ui_dead_band_default_above_max(tmp_config_dir):
    tmp_config_dir.set("backtest.yaml", "dead_band", 0.1)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\.max_dead_band"):
        load_app_settings()


def test_backtest_ui_unknown_and_missing_keys(tmp_config_dir):
    content = tmp_config_dir.read("app.yaml")
    content["backtest_ui"]["theme"] = 1
    tmp_config_dir.write("app.yaml", content)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\.theme: unknown key"):
        load_app_settings()
    del content["backtest_ui"]["theme"], content["backtest_ui"]["cost_step"]
    tmp_config_dir.write("app.yaml", content)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\.cost_step: missing"):
        load_app_settings()


# ----------------------------------------------------------------------------- spec 010 min_confidence bounds


def test_min_confidence_bounds_load():
    b = load_app_settings().backtest_ui
    assert (b.max_min_confidence, b.min_confidence_step) == (0.95, 0.05)


@pytest.mark.parametrize("key,value", [("max_min_confidence", 0), ("max_min_confidence", 1.0),
                                       ("max_min_confidence", True), ("min_confidence_step", -0.1),
                                       ("min_confidence_step", 0.99)])
def test_min_confidence_bounds_invalid(tmp_config_dir, key, value):
    tmp_config_dir.set("app.yaml", f"backtest_ui.{key}", value)
    with pytest.raises(ConfigError, match=rf"app\.yaml: backtest_ui\.{key}"):
        load_app_settings()


def test_min_confidence_default_above_max(tmp_config_dir):
    tmp_config_dir.set("backtest.yaml", "min_confidence", 0.9)
    tmp_config_dir.set("app.yaml", "backtest_ui.max_min_confidence", 0.5)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\.max_min_confidence"):
        load_app_settings()


def test_min_confidence_bound_missing(tmp_config_dir):
    content = tmp_config_dir.read("app.yaml")
    del content["backtest_ui"]["min_confidence_step"]
    tmp_config_dir.write("app.yaml", content)
    with pytest.raises(ConfigError, match=r"app\.yaml: backtest_ui\.min_confidence_step: missing"):
        load_app_settings()


# ----------------------------------------------------------------------------- api block (spec 013)

def test_api_defaults():
    a = load_app_settings().api
    assert (a.host, a.port) == ("127.0.0.1", 8000)
    assert a.cors_origins == ("http://localhost:5173",)
    assert a.job_history == 20 and a.sse_heartbeat_s == 15.0 and a.sparkline_points == 120
    assert (a.cache.data_entries, a.cache.backtest_entries) == (32, 256)


@pytest.mark.parametrize("key,value", [
    ("api.host", ""), ("api.host", 5), ("api.port", 0), ("api.port", 70000), ("api.port", "8000"),
    ("api.cors_origins", "http://x"), ("api.cors_origins", [""]), ("api.job_history", 0),
    ("api.sse_heartbeat_s", 0), ("api.sparkline_points", 1), ("api.cache.data_entries", 0),
    ("api.cache.backtest_entries", 1.5),
])
def test_api_invalid(tmp_config_dir, key, value):
    tmp_config_dir.set("app.yaml", key, value)
    with pytest.raises(ConfigError, match=rf"app\.yaml: {key.replace('.', chr(92) + '.')}: "):
        load_app_settings()


@pytest.mark.parametrize("path", [("api",), ("api", "port"), ("api", "cache"), ("api", "cache", "data_entries")])
def test_api_missing_keys(tmp_config_dir, path):
    content = tmp_config_dir.read("app.yaml")
    node = content
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    tmp_config_dir.write("app.yaml", content)
    with pytest.raises(ConfigError, match=rf"{chr(92)}.".join(path) + ": missing"):
        load_app_settings()
