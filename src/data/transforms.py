"""Fitted transforms whose state depends only on the frame passed to ``fit`` (FR-020; research R8)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from src.data.errors import NotFittedError


@runtime_checkable
class FittedTransform(Protocol):
    def fit(self, df: pd.DataFrame) -> "FittedTransform": ...
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame: ...


class StandardScaler:
    """Per-column z-score. Fit on the training window only, then apply to any window.

    ``params_ = {"mean": Series, "std": Series}`` (population std; a zero std becomes 1).
    Non-numeric columns (and columns not listed in ``columns``) pass through unchanged.
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = list(columns) if columns is not None else None
        self.params_: dict[str, pd.Series] | None = None

    def fit(self, df: pd.DataFrame) -> "StandardScaler":
        cols = self.columns or [c for c in df.columns
                                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        data = df[cols].astype("float64")
        std = data.std(ddof=0)
        self.params_ = {"mean": data.mean().copy(), "std": std.mask(std == 0, 1.0).fillna(1.0).copy()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.params_ is None:
            raise NotFittedError("StandardScaler.transform() called before fit()")
        mean, std = self.params_["mean"], self.params_["std"]
        out = df.copy()
        cols = list(mean.index)
        out[cols] = (df[cols].astype("float64") - mean) / std
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
