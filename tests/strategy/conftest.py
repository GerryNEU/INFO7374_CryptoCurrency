"""Helpers for backtest tests: small price frames, forecast series and minimal validation results."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.validation.results import ComparisonResult, RunDescription, WalkForwardResult


def price_frame(closes: Sequence[float], opens: Sequence[float] | None = None, *, calendar: str = "7d",
                start: str = "2024-01-01") -> pd.DataFrame:
    """A cleaned-series-like frame with ``close`` and ``open_raw`` on a 7-day or weekday index."""
    n = len(closes)
    idx = (pd.date_range(start, periods=n, freq="D") if calendar == "7d"
           else pd.bdate_range(start, periods=n))
    closes = np.asarray(closes, dtype="float64")
    if opens is None:
        opens = np.concatenate([[closes[0]], closes[:-1]])
    df = pd.DataFrame({"close": closes, "open_raw": np.asarray(opens, dtype="float64")},
                      index=pd.DatetimeIndex(idx, name="date"))
    with np.errstate(divide="ignore", invalid="ignore"):
        df["log_return"] = np.log(df["close"].where(df["close"] > 0)).diff()
    return df


def random_prices(n: int, *, seed: int = 0, calendar: str = "7d", vol: float = 0.02,
                  start: str = "2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    opens = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0.0, vol / 4, n))
    return price_frame(close, opens, calendar=calendar, start=start)


def forecast_series(prices: pd.DataFrame, values: Sequence[float], first_target: int) -> pd.Series:
    """``y_pred`` values placed on consecutive target rows starting at row ``first_target``."""
    idx = prices.index[first_target:first_target + len(values)]
    return pd.Series(np.asarray(values, dtype="float64"), index=idx, name="y_pred")


def make_wf_result(prices: pd.DataFrame, forecast: pd.Series, *, target: str, horizon: int,
                   model: str = "m", asset: str = "BTC-USD", evaluation: str = "walk_forward",
                   scheme: str = "expanding") -> WalkForwardResult:
    col = "close" if target == "price" else "log_return"
    records = pd.DataFrame({"fold": 1, "y_true": prices[col].reindex(forecast.index).to_numpy(),
                            "y_pred": forecast.to_numpy()}, index=forecast.index)
    records["scored"] = ~records["y_true"].isna()
    desc = RunDescription(asset=asset, model=model, start=prices.index[0], end=forecast.index[-1],
                          target=target, horizon=horizon,
                          fold_spec={"scheme": scheme, "train_size": 10, "test_size": len(forecast),
                                     "step": len(forecast), "purge_gap": horizon},
                          n_folds=1, seed=42, evaluation=evaluation)
    return WalkForwardResult(description=desc, plan=None, records=records, fold_metrics=pd.DataFrame(),
                             aggregate=pd.Series(dtype="float64"), mean_of_folds=pd.Series(dtype="float64"))


def make_comparison(results: dict[str, WalkForwardResult], baseline_label: str = "naive (baseline)"
                    ) -> ComparisonResult:
    return ComparisonResult(table=pd.DataFrame(), results=results, plan=None, baseline_label=baseline_label)


def random_proba(index: pd.Index, *, seed: int = 0, peaked: float = 2.0) -> pd.DataFrame:
    """Random class probabilities (p_down, p_flat, p_up) by target date (spec 010)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, peaked, (len(index), 3))
    p = np.exp(logits)
    p = p / p.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, index=index, columns=["p_down", "p_flat", "p_up"])
