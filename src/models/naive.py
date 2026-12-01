"""Reference model for the unified contract: the last observed value, ``horizon`` bars back."""

from __future__ import annotations

import pandas as pd

from src.models.base import BaseForecaster


class NaiveForecaster(BaseForecaster):
    """``y_pred[t]`` = last observed target value at or before position ``i - horizon``.

    For the first ``horizon`` test rows (and while every earlier test value is missing) it falls
    back to the last training value.
    """

    name = "naive"

    def fit(self, train_df: pd.DataFrame) -> "NaiveForecaster":
        y = train_df[self.target_column].dropna()
        if y.empty:
            raise ValueError(f"train_df has no non-missing {self.target_column!r} values")
        self._last_train = float(y.iloc[-1])
        self._fitted = True
        return self

    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        y = test_df[self.target_column].astype("float64").ffill()
        y_pred = y.shift(self.horizon).fillna(self._last_train)
        out = pd.DataFrame({"y_pred": y_pred.to_numpy()}, index=test_df.index)
        return self._finalize_output(out, test_df)
