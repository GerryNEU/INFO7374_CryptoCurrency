from datetime import date
from pathlib import Path

import pytest

from src.config import load_config
from src.data.errors import ConfigError
from tests.conftest import ROOT


def test_real_configs_load():
    cfg = load_config(ROOT / "configs")
    assert len(cfg.assets) == 10
    assert [f.key for f in cfg.factors] == ["dxy", "vix", "spx", "eth"]
    assert cfg.data.holdout.cutoff == date(2026, 6, 1)
    assert cfg.data.holdout.mode == "dev"
    assert cfg.experiment.seed == 42 and cfg.experiment.horizon == 1
    assert cfg.data.panel.rolling_windows == (20, 60)
    # relative paths resolve against the project root
    assert cfg.data.cache_dir == ROOT / "data" / "raw"
    assert cfg.data.holdout.access_log == ROOT / "data" / "holdout_access.log"


def test_load_config_reads_env_dir(tmp_config_dir):
    tmp_config_dir.set("experiment.yaml", "horizon", 5)
    cfg = load_config()
    assert cfg.experiment.horizon == 5
    assert cfg.data.cache_dir == tmp_config_dir.cache_dir


def test_load_config_explicit_dir(tmp_config_dir):
    tmp_config_dir.set("experiment.yaml", "seed", 7)
    assert load_config(tmp_config_dir.dir).experiment.seed == 7


def _mutate_assets(fn):
    def apply(c):
        content = c.read("assets.yaml")
        fn(content)
        c.write("assets.yaml", content)
    return apply


INVALID = [
    ("assets.yaml", "assets", _mutate_assets(lambda d: d["assets"].pop())),
    ("assets.yaml", "ticker", _mutate_assets(lambda d: d["assets"][1].update(ticker="BTC-USD"))),
    ("assets.yaml", "aliases", _mutate_assets(lambda d: d["assets"][0].update(aliases=["JPY=X"]))),
    ("assets.yaml", "key", _mutate_assets(lambda d: d["factors"][1].update(key="dxy"))),
    ("assets.yaml", "lag", _mutate_assets(lambda d: d["factors"][0].update(lag=-1))),
    ("assets.yaml", "asset_class", _mutate_assets(lambda d: d["assets"][0].update(asset_class="equity"))),
    ("assets.yaml", "calendar", _mutate_assets(lambda d: d["assets"][0].update(calendar="5d"))),
    ("assets.yaml", "transform", _mutate_assets(lambda d: d["factors"][0].update(transform="diff"))),
    ("experiment.yaml", "horizon", lambda c: c.set("experiment.yaml", "horizon", 0)),
    ("data.yaml", "jump_k", lambda c: c.set("data.yaml", "cleaning.jump_k", 0)),
    ("data.yaml", "ffill_max_days", lambda c: c.set("data.yaml", "panel.ffill_max_days", -1)),
    ("data.yaml", "rolling_windows", lambda c: c.set("data.yaml", "panel.rolling_windows", [20, 0])),
    ("data.yaml", "mode", lambda c: c.set("data.yaml", "holdout.mode", "prod")),
    ("data.yaml", "cutoff", lambda c: c.set("data.yaml", "holdout.cutoff", "not-a-date")),
]


@pytest.mark.parametrize("file,key,mutate", INVALID, ids=[f"{f}:{k}" for f, k, _ in INVALID])
def test_invalid_values_raise_config_error(tmp_config_dir, file, key, mutate):
    mutate(tmp_config_dir)
    with pytest.raises(ConfigError) as exc:
        load_config()
    assert file in str(exc.value)
    assert key in str(exc.value)


def test_missing_file_raises(tmp_config_dir):
    (tmp_config_dir.dir / "experiment.yaml").unlink()
    with pytest.raises(ConfigError, match="experiment.yaml"):
        load_config()
