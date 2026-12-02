"""BacktestSettings loading and validation (spec 007, contracts/config_schema.md)."""

from __future__ import annotations

import pytest

from src.data.errors import ConfigError
from src.strategy.settings import BacktestSettings, annualization_factor, load_backtest_settings

FILE = "backtest.yaml"


def test_defaults_load():
    s = load_backtest_settings()
    assert isinstance(s, BacktestSettings)
    assert s.cost_per_side == 0.001
    assert s.signal_mode == "long_short"
    assert s.dead_band == 0.0
    assert s.fill == "close_next"
    assert s.missing_forecast == "flat"
    assert s.risk_free_rate == 0.0
    assert s.min_days == 60
    assert dict(s.annualization) == {"7d": 365, "weekday": 252}


def _expect(tmp_config_dir, key_prefix, **edits):
    content = tmp_config_dir.read(FILE)
    for k, v in edits.items():
        if v is _DELETE:
            content.pop(k)
        else:
            content[k] = v
    tmp_config_dir.write(FILE, content)
    with pytest.raises(ConfigError, match=rf"^backtest\.yaml: {key_prefix}"):
        load_backtest_settings()


_DELETE = object()


@pytest.mark.parametrize("key", ["cost_per_side", "fill", "annualization"])
def test_missing_key(tmp_config_dir, key):
    _expect(tmp_config_dir, key, **{key: _DELETE})


def test_unknown_key(tmp_config_dir):
    _expect(tmp_config_dir, "slippage", slippage=0.0)


@pytest.mark.parametrize("key,value", [
    ("cost_per_side", -0.001),
    ("cost_per_side", "ten bps"),
    ("dead_band", -1e-4),
    ("signal_mode", "short_only"),
    ("fill", "vwap"),
    ("missing_forecast", "interpolate"),
    ("min_days", 1),
    ("min_days", True),
    ("min_days", 2.5),
    ("risk_free_rate", "zero"),
])
def test_bad_values(tmp_config_dir, key, value):
    _expect(tmp_config_dir, key, **{key: value})


def test_annualization_missing_calendar_names_asset(tmp_config_dir):
    content = tmp_config_dir.read(FILE)
    content["annualization"] = {"7d": 365}
    tmp_config_dir.write(FILE, content)
    with pytest.raises(ConfigError, match=r"annualization.*weekday.*EURUSD=X"):
        load_backtest_settings()


@pytest.mark.parametrize("value", [0, -5, 252.5, True])
def test_annualization_bad_value(tmp_config_dir, value):
    content = tmp_config_dir.read(FILE)
    content["annualization"]["weekday"] = value
    tmp_config_dir.write(FILE, content)
    with pytest.raises(ConfigError, match=r"^backtest\.yaml: annualization\.weekday"):
        load_backtest_settings()


def test_with_overrides_validates():
    s = load_backtest_settings()
    t = s.with_overrides(fill="open_next", cost_per_side=0.0)
    assert t.fill == "open_next" and t.cost_per_side == 0.0
    assert s.fill == "close_next"  # original untouched
    with pytest.raises(ConfigError, match="fill"):
        s.with_overrides(fill="vwap")
    with pytest.raises(ConfigError, match="dead_band"):
        s.with_overrides(dead_band=-1.0)
    with pytest.raises(ConfigError, match="unknown"):
        s.with_overrides(leverage=2)


def test_annualization_factor_by_calendar():
    s = load_backtest_settings()
    assert annualization_factor("BTC-USD", s) == 365
    assert annualization_factor("EURUSD=X", s) == 252
    assert annualization_factor("JPY=X", s) == 252   # alias
    assert annualization_factor("GC=F", s) == 252


def test_annualization_factor_follows_yaml(tmp_config_dir):
    tmp_config_dir.set(FILE, "annualization.7d", 360)
    assert annualization_factor("BTC-USD") == 360


def test_annualization_factor_unmapped_calendar_names_asset():
    s = load_backtest_settings()
    # Bypass validation to simulate a settings object without the weekday mapping.
    broken = BacktestSettings(**{**s.__dict__, "annualization": {"7d": 365}})
    with pytest.raises(ConfigError, match=r"EURUSD=X.*weekday"):
        annualization_factor("EURUSD=X", broken)


# ----------------------------------------------------------------------------- spec 010: min_confidence


def test_min_confidence_default_and_override():
    s = load_backtest_settings()
    assert s.min_confidence == 0.0
    assert s.with_overrides(min_confidence=0.6).min_confidence == 0.6


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5, True, "high"])
def test_min_confidence_invalid(tmp_config_dir, value):
    _expect(tmp_config_dir, "min_confidence", min_confidence=value)


def test_min_confidence_missing(tmp_config_dir):
    _expect(tmp_config_dir, "min_confidence", min_confidence=_DELETE)
