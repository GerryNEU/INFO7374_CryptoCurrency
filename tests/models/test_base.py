"""Unified forecaster contract (US4; contracts/forecaster.md; FR-021..FR-026)."""

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentCfg
from src.models.base import (OPTIONAL_COLUMNS, TARGET_COLUMN, BaseForecaster, NotFittedError,
                             check_conformance)
from src.models.naive import NaiveForecaster


def _panel(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D", name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"close": close, "spx": rng.normal(0, 0.01, n)}, index=idx)
    df["log_return"] = np.log(df["close"]).diff().fillna(0.0)
    return df.iloc[:80], df.iloc[80:]


TRAIN, TEST = _panel()


def test_constants():
    assert TARGET_COLUMN == {"price": "close", "log_return": "log_return"}
    assert OPTIONAL_COLUMNS == ("sigma", "lower", "upper")


def test_base_is_abstract():
    with pytest.raises(TypeError):
        BaseForecaster("price", 1)


@pytest.mark.parametrize("target,horizon", [("returns", 1), ("price", 0), ("price", -2), ("price", 1.5)])
def test_invalid_target_or_horizon(target, horizon):
    with pytest.raises(ValueError):
        NaiveForecaster(target, horizon)


def test_from_config_reads_horizon(tmp_config_dir):
    assert NaiveForecaster.from_config("price", ExperimentCfg(seed=1, horizon=4)).horizon == 4
    tmp_config_dir.set("experiment.yaml", "horizon", 3)
    m = NaiveForecaster.from_config("log_return")
    assert m.horizon == 3 and m.target == "log_return"


# ---- deliberately broken models: check_conformance must catch each one -----------------------

class _Good(NaiveForecaster):
    name = "good"


class _WrongIndex(NaiveForecaster):
    name = "wrong_index"

    def predict(self, test_df):
        out = super().predict(test_df)
        return out.iloc[1:]


class _ExtraColumn(NaiveForecaster):
    name = "extra"

    def predict(self, test_df):
        out = super().predict(test_df)
        out["confidence"] = 1.0
        return out


class _NoAttrs(NaiveForecaster):
    name = "no_attrs"

    def predict(self, test_df):
        out = super().predict(test_df)
        out.attrs = {}
        return out


class _NoFitGuard(BaseForecaster):
    name = "no_fit_guard"

    def fit(self, train_df):
        self._fitted = True
        return self

    def predict(self, test_df):
        out = pd.DataFrame({"y_pred": np.zeros(len(test_df))}, index=test_df.index)
        return self._finalize_output(out, test_df)


class _Mutates(NaiveForecaster):
    name = "mutates"

    def predict(self, test_df):
        test_df["close"] = 0.0
        return super().predict(test_df)


class _Leaky(BaseForecaster):
    """Uses the actual value at t (look-ahead)."""
    name = "leaky"

    def fit(self, train_df):
        self._fitted = True
        return self

    def predict(self, test_df):
        self._check_fitted()
        out = pd.DataFrame({"y_pred": test_df[self.target_column].to_numpy()}, index=test_df.index)
        return self._finalize_output(out, test_df)


class _LeakyViaFactor(BaseForecaster):
    """Leaks through a non-target column at t."""
    name = "leaky_factor"

    def fit(self, train_df):
        self._fitted = True
        return self

    def predict(self, test_df):
        self._check_fitted()
        out = pd.DataFrame({"y_pred": test_df["spx"].to_numpy()}, index=test_df.index)
        return self._finalize_output(out, test_df)


def test_good_model_passes():
    check_conformance(_Good("price", 1), TRAIN, TEST)


@pytest.mark.parametrize("cls,match", [
    (_WrongIndex, "index"), (_ExtraColumn, "column"), (_NoAttrs, "attrs"),
    (_NoFitGuard, "NotFittedError"), (_Mutates, "mutate"), (_Leaky, "leak"), (_LeakyViaFactor, "leak"),
])
def test_conformance_catches_violations(cls, match):
    with pytest.raises(AssertionError, match=match):
        check_conformance(cls("price", 1), TRAIN, TEST)


def test_conformance_requires_unfitted_model():
    m = NaiveForecaster("price", 1).fit(TRAIN)
    with pytest.raises(AssertionError, match="unfitted"):
        check_conformance(m, TRAIN, TEST)


def test_conformance_requires_train_before_test():
    with pytest.raises(AssertionError, match="before"):
        check_conformance(NaiveForecaster("price", 1), TEST, TRAIN)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        NaiveForecaster("price", 1).predict(TEST)
