"""Fast direction-classifier doubles for the validation and strategy tests (spec 010)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.direction import DirectionClassifier, flat_band


class _Cfg:
    def __init__(self, band_k=0.25, collapse_share=0.95):
        self.band_k, self.collapse_share = band_k, collapse_share


class MomentumStub(DirectionClassifier):
    """Probabilities from the last observed h-step move (no leak). ``mode`` injects faults."""

    name = "momentum_dir"

    def __init__(self, horizon=1, mode="ok", band_k=0.25, collapse_share=0.95, fail_fold_after=None):
        super().__init__(horizon)
        self.config = _Cfg(band_k, collapse_share)
        self.mode = mode
        self.fits = 0

    def fit(self, train_df):
        r = train_df["log_return"].to_numpy(dtype="float64")
        if self.mode == "fail_fit":
            raise RuntimeError("boom")
        self._band = flat_band(r, k=self.config.band_k, horizon=self.horizon)
        self._tail = r[-self.horizon:].copy()
        self._fitted = True
        self.fits += 1
        return self

    def predict(self, test_df):
        self._check_fitted()
        r = np.concatenate([self._tail, test_df["log_return"].to_numpy(dtype="float64")])
        h, n = self.horizon, len(test_df)
        if self.mode == "leak":
            src = test_df["log_return"].fillna(0.0).to_numpy()   # the row itself: leaks
        else:
            src = np.array([np.nansum(r[i:i + h]) for i in range(n)])  # rows up to position i - h
        z = np.tanh(src * 100.0)
        if self.mode == "constant":
            z = np.ones(n)
        p = np.column_stack([np.maximum(-z, 0) * 0.8 + 0.1, 1 - np.abs(z) * 0.8,
                             np.maximum(z, 0) * 0.8 + 0.1])
        p = p / p.sum(axis=1, keepdims=True)
        return self._finalize_output(p, test_df)
