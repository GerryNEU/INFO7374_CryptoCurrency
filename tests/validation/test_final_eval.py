import json
import warnings
from datetime import date

import pandas as pd
import pytest

from src.validation.errors import HoldoutModeError, HoldoutReuseWarning, WalkForwardError
from src.validation.final_eval import final_evaluation
from tests.conftest import ROOT, FakeFetcher, synthetic_ohlcv
from tests.validation._helpers import SigmaForecaster, SpyForecaster

CUTOFF = pd.Timestamp("2026-06-01")
START, END = "2025-01-01", "2026-08-31"


@pytest.fixture
def fetcher():
    return FakeFetcher({"BTC-USD": synthetic_ohlcv(calendar="7d", start="2024-06-01", end="2026-11-30")},
                       use_fixtures=False)


@pytest.fixture
def final_mode(tmp_config_dir):
    tmp_config_dir.set("data.yaml", "holdout.mode", "final_eval")
    return tmp_config_dir


@pytest.fixture(autouse=True)
def _reset_spy():
    SpyForecaster.reset()


def _log(cfg):
    return [json.loads(line) for line in cfg.final_eval_log.read_text().splitlines()]


def test_dev_mode_rejected_before_any_load_or_fit(tmp_config_dir, fetcher):
    """Leakage test (FR-019, SC-007): nothing is downloaded or fitted in dev mode."""
    with pytest.raises(HoldoutModeError, match="final_eval"):
        final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher)
    assert fetcher.calls == []
    assert SpyForecaster.calls == []
    assert not tmp_config_dir.final_eval_log.exists()


@pytest.mark.parametrize("gap", [None, 3])
def test_fit_once_before_cutoff_minus_gap(final_mode, fetcher, gap):
    res = final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher,
                           purge_gap=gap)
    g = gap or 1
    fits, preds = SpyForecaster.frames("fit"), SpyForecaster.frames("predict")
    assert len(fits) == 1 and len(preds) == 1
    dev_dates = pd.date_range(START, CUTOFF - pd.Timedelta(days=1), freq="D")
    assert fits[0].index[-1] == dev_dates[-1 - g]                     # ends g rows before the cutoff
    assert list(preds[0].index[:g]) == list(dev_dates[-g:])           # purge rows as history
    holdout = pd.date_range(CUTOFF, END, freq="D")
    assert preds[0].index[g:].equals(holdout)
    assert res.records.index.equals(pd.DatetimeIndex(holdout, name="date"))
    assert res.records.scored.all()
    assert res.plan.folds[0].purge == range(len(dev_dates) - g, len(dev_dates))


def test_result_is_labelled_final_holdout(final_mode, fetcher):
    res = final_evaluation(SigmaForecaster("price", 1), "BTC-USD", START, END, fetcher=fetcher)
    d = res.description
    assert d.evaluation == "final_holdout"
    assert (d.asset, d.model, d.target, d.horizon, d.n_folds) == ("BTC-USD", "sigma", "price", 1, 1)
    assert d.end == pd.Timestamp(END)
    assert "final_holdout" in str(d)
    assert "mape" in res.aggregate.index


def test_run_is_logged_and_reuse_warns(final_mode, fetcher):
    with warnings.catch_warnings():
        warnings.simplefilter("error", HoldoutReuseWarning)
        final_evaluation(SigmaForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher)
    entries = _log(final_mode)
    assert len(entries) == 1
    e = entries[0]
    assert set(e) == {"ts", "asset", "model", "target", "horizon", "settings", "metrics"}
    assert (e["asset"], e["model"], e["target"], e["horizon"]) == ("BTC-USD", "sigma", "log_return", 1)
    assert set(e["settings"]) == {"start", "end", "cutoff", "purge_gap", "seed", "hyperparams"}
    assert e["settings"]["cutoff"] == "2026-06-01"
    assert e["metrics"]["n_scored"] == len(pd.date_range(CUTOFF, END, freq="D"))

    with pytest.warns(HoldoutReuseWarning, match="already"):
        final_evaluation(SigmaForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher)
    assert len(_log(final_mode)) == 2

    with warnings.catch_warnings():
        warnings.simplefilter("error", HoldoutReuseWarning)   # a different model is a new key
        final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher)
    assert len(_log(final_mode)) == 3


def test_factors_use_panel(final_mode):
    fetcher = FakeFetcher(use_fixtures=False)   # synthetic history for every ticker
    res = final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", START, END, factors=["vix"],
                           fetcher=fetcher)
    assert "vix" in SpyForecaster.frames("fit")[0].columns
    assert {c[0] for c in fetcher.calls} == {"BTC-USD", "^VIX"}
    assert res.description.evaluation == "final_holdout"


def test_end_before_cutoff_rejected(final_mode, fetcher):
    with pytest.raises(WalkForwardError, match="holdout"):
        final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", START, "2026-05-31", fetcher=fetcher)
    assert SpyForecaster.frames("fit") == []


def test_too_few_development_rows(final_mode, fetcher):
    with pytest.raises(WalkForwardError, match="development rows"):
        final_evaluation(SpyForecaster("log_return", 1), "BTC-USD", "2026-05-30", END, fetcher=fetcher,
                         purge_gap=2)
    assert SpyForecaster.frames("fit") == []


def test_purge_gap_below_horizon_rejected(final_mode, fetcher):
    from src.validation.errors import FoldConfigError
    with pytest.raises(FoldConfigError):
        final_evaluation(SpyForecaster("log_return", 2), "BTC-USD", START, END, fetcher=fetcher, purge_gap=1)


def test_real_data_dir_untouched(final_mode, fetcher):
    real = ROOT / "data" / "final_eval_runs.log"
    before = real.read_bytes() if real.exists() else None
    final_evaluation(SigmaForecaster("log_return", 1), "BTC-USD", START, END, fetcher=fetcher)
    assert final_mode.final_eval_log.exists()
    assert (real.read_bytes() if real.exists() else None) == before


# ----------------------------------------------------------------------------- direction classifiers (spec 010)

from src.validation.final_eval import final_classification  # noqa: E402
from tests.validation._direction_stubs import MomentumStub  # noqa: E402


def test_classification_refused_in_dev_before_any_fetch(tmp_config_dir, fetcher):
    stub = MomentumStub(1)
    with pytest.raises(HoldoutModeError, match="final_eval"):
        final_classification(stub, "BTC-USD", START, END, fetcher=fetcher)
    assert fetcher.calls == []
    assert stub.fits == 0
    assert not tmp_config_dir.final_eval_log.exists()


def test_classification_scores_every_holdout_row_and_logs(final_mode, fetcher):
    with warnings.catch_warnings():
        warnings.simplefilter("error", HoldoutReuseWarning)
        res = final_classification(MomentumStub(1), "BTC-USD", START, END, fetcher=fetcher)
    holdout = pd.date_range(CUTOFF, END, freq="D")
    assert res.records.index.equals(pd.DatetimeIndex(holdout, name="date"))
    assert res.description.evaluation == "final_holdout"
    assert res.description.target == "direction"
    assert len(res.bands) == 1
    e = _log(final_mode)[-1]
    assert (e["model"], e["target"], e["horizon"]) == ("momentum_dir", "direction", 1)
    assert e["metrics"]["n_scored"] == len(holdout)
    assert "bal_acc" in e["metrics"]
    with pytest.warns(HoldoutReuseWarning, match="already"):
        final_classification(MomentumStub(1), "BTC-USD", START, END, fetcher=fetcher)
    assert len(_log(final_mode)) == 2
