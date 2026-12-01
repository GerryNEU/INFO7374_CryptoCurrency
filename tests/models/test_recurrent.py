"""Shared RecurrentForecaster behaviour (spec 005 US1-US4). Fast tests only: tiny overrides."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.errors import NotFittedError
from src.models.lstm import LSTMForecaster
from src.models.recurrent import TrainingDivergedError, TrainingWindowTooShortError
from src.models.rnn import RNNForecaster
from src.models.sequence import make_samples, split_samples
from src.validation import walk_forward
from tests.models.conftest import ar1_returns, price_frame

MODELS = [RNNForecaster, LSTMForecaster]


@pytest.fixture
def frames():
    df = price_frame(ar1_returns(240, seed=4))
    return df.iloc[:200], df.iloc[200:]


def _fit(M, target, h, train, **kw):
    return M(target, h, **kw).fit(train)


# --------------------------------------------------------------------------- US1


@pytest.mark.parametrize("M", MODELS)
def test_predict_before_fit_and_summary_before_fit(M, tiny_overrides, frames):
    m = M("log_return", 1, **tiny_overrides)
    with pytest.raises(NotFittedError):
        m.predict(frames[1])
    with pytest.raises(NotFittedError):
        m.summary


@pytest.mark.parametrize("M", MODELS)
@pytest.mark.parametrize("target", ["log_return", "price"])
def test_same_seed_identical_different_seed_differs(M, target, tiny_overrides, frames):
    train, test = frames
    a = _fit(M, target, 1, train, **tiny_overrides).predict(test)
    b = _fit(M, target, 1, train, **tiny_overrides).predict(test)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    c = _fit(M, target, 1, train, **{**tiny_overrides, "seed": 123}).predict(test)
    assert not np.array_equal(a["y_pred"].to_numpy(), c["y_pred"].to_numpy())


@pytest.mark.parametrize("M", MODELS)
def test_extra_columns_are_ignored(M, tiny_overrides, frames):
    train, test = frames
    rng = np.random.default_rng(0)

    def widen(df):
        return df.assign(dxy=rng.normal(size=len(df)), vix=rng.normal(size=len(df)),
                         close_raw=df["close"] * 1.5)

    base = _fit(M, "price", 1, train, **tiny_overrides).predict(test)
    wide = _fit(M, "price", 1, widen(train), **tiny_overrides).predict(widen(test))
    pd.testing.assert_frame_equal(base, wide, check_exact=True)


@pytest.mark.parametrize("M", MODELS)
def test_log_return_output_schema_and_constant_sigma(M, tiny_overrides, frames):
    train, test = frames
    m = _fit(M, "log_return", 1, train, **tiny_overrides)
    out = m.predict(test)
    assert list(out.columns) == ["y_pred", "sigma", "lower", "upper"]
    assert np.isfinite(out.to_numpy()).all()
    assert (out["lower"] <= out["y_pred"]).all() and (out["y_pred"] <= out["upper"]).all()
    np.testing.assert_array_equal(out["sigma"].to_numpy(), m.summary.sigma_r)
    z = 1.959963984540054
    np.testing.assert_allclose(out["upper"] - out["y_pred"], z * m.summary.sigma_r, rtol=1e-12)
    assert out.attrs == {"model": M.name, "target": "log_return", "horizon": 1}


@pytest.mark.parametrize("M", MODELS)
def test_scalers_ignore_validation_slice_and_test_rows(M, tiny_overrides, frames):
    train, test = frames
    m = _fit(M, "log_return", 1, train, **tiny_overrides)
    ref_x, ref_y = m._x_scaler.params_, m._y_scaler.params_

    s = make_samples(train["log_return"].to_numpy(), window=5, horizon=1, target="log_return")
    sp = split_samples(s, val_fraction=0.15, min_fit_samples=8)
    first_val_row = int(s.decision_rows[sp.val[0]]) + 1  # first row of any validation target
    perturbed = train.copy()
    perturbed.iloc[first_val_row:, perturbed.columns.get_loc("log_return")] *= 50.0
    m2 = _fit(M, "log_return", 1, perturbed, **tiny_overrides)
    for a, b in ((ref_x, m2._x_scaler.params_), (ref_y, m2._y_scaler.params_)):
        pd.testing.assert_series_equal(a["mean"], b["mean"], check_exact=True)
        pd.testing.assert_series_equal(a["std"], b["std"], check_exact=True)

    m.predict(test * 10.0)
    pd.testing.assert_series_equal(ref_x["mean"], m._x_scaler.params_["mean"], check_exact=True)


@pytest.mark.parametrize("M", MODELS)
def test_nan_input_still_gives_finite_forecast(M, tiny_overrides, frames):
    train, test = frames
    test = test.copy()
    test.iloc[3:6, test.columns.get_loc("log_return")] = np.nan
    out = _fit(M, "log_return", 1, train, **tiny_overrides).predict(test)
    assert np.isfinite(out.to_numpy()).all()


@pytest.mark.parametrize("M", MODELS)
def test_constant_series_fits(M, tiny_overrides):
    idx = pd.date_range("2020-01-01", periods=150, freq="D")
    df = pd.DataFrame({"close": np.full(150, 50.0), "log_return": np.zeros(150)}, index=idx)
    out = _fit(M, "price", 1, df.iloc[:120], **tiny_overrides).predict(df.iloc[120:])
    assert np.isfinite(out.to_numpy()).all()


@pytest.mark.parametrize("M", MODELS)
def test_too_short_window(M, tiny_overrides, frames):
    m = M("price", 1, **tiny_overrides)
    with pytest.raises(TrainingWindowTooShortError) as err:
        m.fit(frames[0].iloc[:15])
    assert err.value.given == 15 and err.value.needed > 15
    assert not m.is_fitted


def test_missing_columns(tiny_overrides, frames):
    train = frames[0]
    with pytest.raises(ValueError, match="close"):
        RNNForecaster("price", 1, **tiny_overrides).fit(train[["log_return"]])
    m = RNNForecaster("log_return", 1, **tiny_overrides).fit(train[["log_return"]])
    with pytest.raises(ValueError, match="log_return"):
        m.predict(frames[1][["close"]])


def test_fit_from_close_only_matches_log_return_column(tiny_overrides, frames):
    train, test = frames
    a = _fit(LSTMForecaster, "price", 1, train, **tiny_overrides).predict(test)
    b = _fit(LSTMForecaster, "price", 1, train[["close"]], **tiny_overrides).predict(test[["close"]])
    np.testing.assert_allclose(a["y_pred"], b["y_pred"], rtol=1e-10)


# --------------------------------------------------------------------------- US2 (price)


@pytest.mark.parametrize("M", MODELS)
@pytest.mark.parametrize("h", [1, 10])
def test_price_is_anchor_times_exp_return(M, h, tiny_overrides, frames, monkeypatch):
    train, test = frames
    m = _fit(M, "price", h, train, **tiny_overrides)
    captured = {}
    orig = m._forward

    def spy(X):
        captured["r_hat"] = orig(X)
        return captured["r_hat"]

    monkeypatch.setattr(m, "_forward", spy)
    out = m.predict(test)
    r_hat, sr, z = captured["r_hat"], m.summary.sigma_r, m._z
    close = np.concatenate([train["close"].to_numpy(), test["close"].to_numpy()])
    n_tr = len(train)
    anchor = np.array([close[n_tr + i - h] for i in range(len(test))])  # i < h -> training closes
    np.testing.assert_allclose(out["y_pred"], anchor * np.exp(r_hat), rtol=1e-12)
    np.testing.assert_allclose(out["lower"], anchor * np.exp(r_hat - z * sr), rtol=1e-12)
    np.testing.assert_allclose(out["upper"], anchor * np.exp(r_hat + z * sr), rtol=1e-12)
    np.testing.assert_allclose(out["sigma"], out["y_pred"] * sr, rtol=1e-12)
    assert (out[["y_pred", "lower", "upper", "sigma"]] > 0).all().all()
    assert (out["lower"] <= out["y_pred"]).all() and (out["y_pred"] <= out["upper"]).all()
    assert m.summary.anchor_fallbacks == 0


@pytest.mark.parametrize("bad", [np.nan, -5.0, 0.0])
def test_anchor_falls_back_to_last_positive_close(bad, tiny_overrides, frames):
    train, test = frames
    m = _fit(RNNForecaster, "price", 1, train, **tiny_overrides)
    ref = m.predict(test)
    broken = test.copy()
    broken.iloc[4, broken.columns.get_loc("close")] = bad  # anchor of position 5
    out = m.predict(broken)
    assert m.summary.anchor_fallbacks == 1
    # position 5 now uses close[3] as anchor; the return forecast is unchanged unless log_return moved
    expected = ref["y_pred"].iloc[5] / test["close"].iloc[4] * test["close"].iloc[3]
    assert out["y_pred"].iloc[5] == pytest.approx(expected, rel=1e-12)
    assert np.isfinite(out.to_numpy()).all() and (out["lower"] > 0).all()


# --------------------------------------------------------------------------- US3 (horizons)


@pytest.mark.parametrize("h", [5, 10])
def test_summary_purge_and_gap(h, tiny_overrides, frames):
    m = _fit(LSTMForecaster, "price", h, frames[0], **tiny_overrides)
    assert m.summary.n_purged == 2 * h - 1
    s = make_samples(frames[0]["log_return"].to_numpy(), window=5, horizon=h, target="price")
    sp = split_samples(s, val_fraction=0.15, min_fit_samples=8)
    _, fit_last = s.target_rows(sp.fit)
    val_first, _ = s.target_rows(sp.val)
    assert val_first.min() - fit_last.max() - 1 >= h


def test_log_return_targets_are_h_ahead():
    r = np.arange(30, dtype="float64")
    s = make_samples(r, window=3, horizon=5, target="log_return")
    assert np.all(s.y == s.decision_rows + 5)


@pytest.mark.parametrize("M", MODELS)
def test_walk_forward_with_purge_gap_h(M, tiny_overrides):
    df = price_frame(ar1_returns(330, seed=5))
    res = walk_forward(M("log_return", 5, **tiny_overrides), df, asset="BTC-USD",
                       train_size=200, test_size=40, purge_gap=5)
    rec = res.records
    assert rec.index.is_unique and rec["y_pred"].notna().all()
    expected = sum(f.test.stop - f.test.start for f in res.plan.folds)
    assert len(rec) == expected


# --------------------------------------------------------------------------- US4 (config, summary)


def test_yaml_edit_changes_network(tiny_overrides, tmp_config_dir, frames):
    tmp_config_dir.set("models/lstm.yaml", "architecture.hidden_size", 8)
    tiny = {k: v for k, v in tiny_overrides.items() if k != "hidden_size"}
    m = LSTMForecaster.from_config("log_return", **tiny).fit(frames[0])
    assert m._net.recurrent.hidden_size == 8
    assert m.horizon == tmp_config_dir.read("experiment.yaml")["horizon"]


@pytest.mark.parametrize("bad", [{"n_layers": 4}, {"hidden_size": 0}])
def test_invalid_hyperparameter_rejected_at_build(bad):
    field = next(iter(bad))
    with pytest.raises(ValueError, match=field):
        RNNForecaster("price", 1, **bad)


def test_summary_fields(tiny_overrides, frames):
    m = _fit(RNNForecaster, "log_return", 1, frames[0], **{**tiny_overrides, "patience": 10})
    s = m.summary
    assert s.epochs_run == 3 and 1 <= s.best_epoch <= 3 and not s.stopped_early
    assert math.isfinite(s.fit_loss) and math.isfinite(s.val_loss) and s.sigma_r > 0
    samples = make_samples(frames[0]["log_return"].to_numpy(), window=5, horizon=1, target="log_return")
    sp = split_samples(samples, val_fraction=0.15, min_fit_samples=8)
    assert (s.n_fit, s.n_val, s.n_purged, s.dropped_samples) == (sp.fit.size, sp.val.size,
                                                                 sp.purged.size, samples.dropped)
    assert s.collapsed == (s.spread_ratio < 0.10)


def test_early_stopping_restores_best_epoch(tiny_overrides, frames):
    m = _fit(RNNForecaster, "log_return", 1, frames[0],
             **{**tiny_overrides, "patience": 1, "max_epochs": 50, "learning_rate": 0.5})
    s = m.summary
    assert s.stopped_early and s.best_epoch < s.epochs_run
    samples = make_samples(frames[0]["log_return"].to_numpy(), window=5, horizon=1, target="log_return")
    sp = split_samples(samples, val_fraction=0.15, min_fit_samples=8)
    yv = (samples.y[sp.val] - m._y_mu) / m._y_sd
    with torch.no_grad():
        pred = m._net(m._scale_x(samples.X[sp.val])).numpy()
    assert float(np.mean((pred - yv) ** 2)) == pytest.approx(s.val_loss, rel=1e-12)


def test_collapse_flag_for_constant_forecasts(tiny_overrides, frames, monkeypatch):
    from src.models import recurrent

    class Const(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

        def forward(self, x):
            return self.b.expand(x.shape[0])

    monkeypatch.setattr(RNNForecaster, "_build_net", lambda self, cfg: Const())
    m = RNNForecaster("log_return", 1, **tiny_overrides).fit(frames[0])
    assert m.summary.collapsed and m.summary.spread_ratio < 1e-12
    assert recurrent.TrainingSummary is type(m.summary)


def test_nonfinite_loss_raises_and_leaves_model_unfitted(tiny_overrides, frames, monkeypatch):
    def nan_loss(self, a, b):
        return (a - b).sum() * float("nan")

    monkeypatch.setattr(torch.nn.MSELoss, "forward", nan_loss)
    m = LSTMForecaster("log_return", 1, **tiny_overrides)
    with pytest.raises(TrainingDivergedError) as err:
        m.fit(frames[0])
    assert err.value.epoch == 1 and not m.is_fitted
