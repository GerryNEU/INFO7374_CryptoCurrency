"""Test doubles and synthetic data for the validation tests (offline only)."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from tests.conftest import synthetic_ohlcv


def series(n: int, calendar: str = "7d", seed: int = 0, start: str = "2015-01-01") -> pd.DataFrame:
    """Random-walk OHLCV frame with a ``log_return`` column, so both targets are available."""
    df = synthetic_ohlcv(n=n, calendar=calendar, seed=seed, start=start)
    df["log_return"] = np.log(df["close"]).diff()
    return df


class _NaiveRule(BaseForecaster):
    """Naive rule shared by the doubles: last observed value ``horizon`` rows back."""

    name = "naive_rule"

    def fit(self, train_df: pd.DataFrame) -> "_NaiveRule":
        y = train_df[self.target_column].dropna()
        if y.empty:
            raise ValueError("no training values")
        self._last = float(y.iloc[-1])
        self._fitted = True
        return self

    def _naive(self, test_df: pd.DataFrame) -> pd.Series:
        y = test_df[self.target_column].astype("float64").ffill()
        return y.shift(self.horizon).fillna(self._last)

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        out = pd.DataFrame({"y_pred": self._naive(test_df).to_numpy()}, index=test_df.index)
        return self._finalize_output(out, test_df)


class SpyForecaster(_NaiveRule):
    """Naive rule that records every frame it is given.

    The log is a class attribute, so it survives the runner's ``deepcopy``; call ``reset()`` first.
    Each entry is ``(method, frame copy, instance id)``. Recorded instances are kept alive in
    ``_seen`` so CPython cannot reuse a freed instance's id for a later fold's model.
    """

    name = "spy"
    calls: ClassVar[list[tuple[str, pd.DataFrame, int]]] = []
    _seen: ClassVar[list["SpyForecaster"]] = []

    @classmethod
    def reset(cls) -> None:
        cls.calls = []
        cls._seen = []

    @classmethod
    def frames(cls, method: str) -> list[pd.DataFrame]:
        return [f for m, f, _ in cls.calls if m == method]

    def fit(self, train_df: pd.DataFrame) -> "SpyForecaster":
        type(self)._seen.append(self)
        type(self).calls.append(("fit", train_df.copy(deep=True), id(self)))
        super().fit(train_df)
        train_df.iloc[:, 0] = -1.0  # mutate the frame we were given: the caller's df must not change
        return self

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        type(self)._seen.append(self)
        type(self).calls.append(("predict", test_df.copy(deep=True), id(self)))
        out = super().predict(test_df)
        test_df.iloc[:, 0] = -1.0
        return out


class SigmaForecaster(_NaiveRule):
    """Naive rule plus constant ``sigma`` and a symmetric interval."""

    name = "sigma"

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        y = self._naive(test_df).to_numpy()
        out = pd.DataFrame({"y_pred": y, "sigma": 0.5, "lower": y - 1.0, "upper": y + 1.0},
                           index=test_df.index)
        return self._finalize_output(out, test_df)


class NaNForecaster(_NaiveRule):
    """Naive rule with NaN forecasts at the given dates (hyperparam ``nan_dates``)."""

    name = "nan"

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        out = super().predict(test_df)
        dates = [pd.Timestamp(d) for d in self.hyperparams.get("nan_dates", ())]
        out.loc[out.index.isin(dates), "y_pred"] = np.nan
        return out


class FailingForecaster(_NaiveRule):
    """Raises in ``fit`` or ``predict`` (hyperparam ``where``) once training has ``fail_from`` rows."""

    name = "failing"

    def fit(self, train_df: pd.DataFrame) -> "FailingForecaster":
        if self.hyperparams.get("where", "fit") == "fit" and len(train_df) >= self.hyperparams["fail_from"]:
            raise RuntimeError("simulated fit failure")
        self._n_train = len(train_df)
        return super().fit(train_df)

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        if self.hyperparams.get("where") == "predict" and self._n_train >= self.hyperparams["fail_from"]:
            raise RuntimeError("simulated predict failure")
        return super().predict(test_df)


def leaky_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Whole-series feature step that looks one row ahead (the classic walk-forward leak)."""
    out = df.copy()
    out["future"] = out["close"].shift(-1)
    return out


class LeakyFeatureForecaster(_NaiveRule):
    """Forecasts the price from the ``future`` column built by ``leaky_prepare``."""

    name = "leaky_feature"

    def __init__(self, target: Any = "price", horizon: int = 1, **hyperparams: Any):
        super().__init__(target, horizon, **hyperparams)

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        y = test_df["future"].fillna(self._last).to_numpy()
        out = pd.DataFrame({"y_pred": y}, index=test_df.index)
        return self._finalize_output(out, test_df)
