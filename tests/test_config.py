from datetime import date
from pathlib import Path

import pytest

from src.config import load_config
from src.data.errors import ConfigError
from tests.conftest import ROOT


def test_real_configs_load():
    cfg = load_config(ROOT / "configs")
    assert len(cfg.assets) == 15                        # 5 coins in scope + the 10 non-crypto guideline assets hidden
    assert [a.ticker for a in cfg.assets if a.in_scope] == ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD",
                                                            "XRP-USD"]
    assert [f.key for f in cfg.factors] == ["dxy", "vix", "spx", "eth"]
    assert cfg.data.holdout.cutoff == date(2026, 6, 1)
    assert cfg.data.holdout.mode == "dev"
    assert cfg.experiment.seed == 42 and cfg.experiment.horizon == 1
    assert cfg.data.panel.rolling_windows == (20, 60)
    # relative paths resolve against the project root
    assert cfg.data.cache_dir == ROOT / "data" / "raw"
    assert cfg.data.holdout.access_log == ROOT / "data" / "holdout_access.log"


def test_real_validation_config_defaults():
    v = load_config(ROOT / "configs").validation
    assert v.scheme == "expanding"
    assert (v.min_train_size, v.train_window, v.test_size) == (365, 365, 30)
    assert v.step is None and v.purge_gap is None
    assert v.min_last_test_fraction == 0.5 and v.max_folds == 500
    # relative path resolves against the project root
    assert v.final_eval_log == ROOT / "data" / "final_eval_runs.log"


def test_validation_optional_ints_accept_values(tmp_config_dir):
    tmp_config_dir.set("validation.yaml", "step", 10)
    tmp_config_dir.set("validation.yaml", "purge_gap", 3)
    tmp_config_dir.set("validation.yaml", "min_last_test_fraction", 1)
    v = load_config().validation
    assert v.step == 10 and v.purge_gap == 3 and v.min_last_test_fraction == 1.0
    assert v.final_eval_log == tmp_config_dir.final_eval_log


def test_missing_validation_file_raises(tmp_config_dir):
    (tmp_config_dir.dir / "validation.yaml").unlink()
    with pytest.raises(ConfigError, match="validation.yaml"):
        load_config()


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
    ("assets.yaml", "assets", _mutate_assets(lambda d: d.update(assets=[]))),
    ("assets.yaml", "in_scope", _mutate_assets(lambda d: [a.update(in_scope=False) for a in d["assets"]])),
    ("assets.yaml", "in_scope", _mutate_assets(lambda d: d["assets"][0].update(in_scope="yes"))),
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
    ("validation.yaml", "scheme", lambda c: c.set("validation.yaml", "scheme", "anchored")),
    ("validation.yaml", "min_train_size", lambda c: c.set("validation.yaml", "min_train_size", 0)),
    ("validation.yaml", "train_window", lambda c: c.set("validation.yaml", "train_window", 0)),
    ("validation.yaml", "test_size", lambda c: c.set("validation.yaml", "test_size", 0)),
    ("validation.yaml", "max_folds", lambda c: c.set("validation.yaml", "max_folds", 0)),
    ("validation.yaml", "step", lambda c: c.set("validation.yaml", "step", 0)),
    ("validation.yaml", "purge_gap", lambda c: c.set("validation.yaml", "purge_gap", 0)),
    ("validation.yaml", "min_last_test_fraction",
     lambda c: c.set("validation.yaml", "min_last_test_fraction", 0)),
    ("validation.yaml", "min_last_test_fraction",
     lambda c: c.set("validation.yaml", "min_last_test_fraction", 1.5)),
    ("validation.yaml", "final_eval_log", lambda c: c.set("validation.yaml", "final_eval_log", "")),
]


@pytest.mark.parametrize("file,key,mutate", INVALID, ids=[f"{f}:{k}:{i}" for i, (f, k, _) in enumerate(INVALID)])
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
