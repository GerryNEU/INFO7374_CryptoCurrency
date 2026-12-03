"""The backtest engine (spec 007; formulas in research.md R3–R6, R10).

Timing, by row position *t* of the price frame:

- A forecast for target row ``d`` is decided at ``k = d − h`` and first trades at ``k + 1``
  (``close_next``: at the close; ``open_next``: at the open). Exposure comes from ``h`` staggered
  1/h sleeves (``signals.sleeve_exposure``).
- The span runs from the first fill row ``k_first + 1`` to the last forecast's target row ``T``.
  Exposure is 0 before the span and after the close of ``T``, so the first entry and the final exit
  are always charged.
- Gross return is exposure × simple return; ``cost = c · traded · (1 + gross)`` so that
  ``net = gross − cost`` holds exactly and equity compounds multiplicatively (R4, R5).
- A day whose previous close is not positive (CL=F, April 2020) has an undefined simple return: the
  strategy exits at that close (when it is observed), books 0 for the day and re-enters at the next
  fill point. Buy-and-hold keeps its position and books 0, with no extra cost (R6, R10).

The engine never loads data: it reads only the forecasts and prices it is given (FR-001).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.data.assets import resolve_asset
from src.strategy.errors import BacktestError
from src.strategy.performance import measures, summary_frame
from src.strategy.results import BacktestDescription, BacktestResult
from src.strategy.settings import BacktestSettings, annualization_factor, load_backtest_settings
from src.strategy.signals import (CLASS_COLUMNS, class_directions, decision_rows, directions, ewma_vol,
                                  forecast_vol, implied_move, sleeve_exposure, vol_scale)

__all__ = ["run_backtest", "run_class_backtest", "backtest", "LEDGER_COLUMNS"]

LEDGER_COLUMNS: tuple[str, ...] = (
    "close", "open", "forecast", "implied_move", "signal", "position", "trade", "traded",
    "gross_return", "cost", "net_return", "equity_gross", "equity_net",
    "bh_position", "bh_gross_return", "bh_cost", "bh_net_return", "bh_equity_gross", "bh_equity_net",
    "flag_missing_forecast", "flag_undefined_return", "flag_open_fallback",
)
OPEN_NOTE = "open prices are provider opens and are not spike-corrected by the data layer"


def _simulate(exposure: np.ndarray, *, fill: str, close: np.ndarray, prev_close: np.ndarray,
              open_: np.ndarray | None, undefined: np.ndarray, force_flat: bool, c: float
              ) -> dict[str, np.ndarray]:
    """Gross return, trades and costs for an exposure path over the span (R4–R6, R10).

    ``exposure`` is the desired exposure per row (``P_t`` for close fill, ``E_t`` for open fill).
    ``undefined[t]`` is True when ``prev_close[t] <= 0``. With ``force_flat`` the position is closed at
    the close before such a day and re-opened at the next fill point; without it the position is kept
    and the day books 0.
    """
    n = len(exposure)
    x = exposure.astype("float64").copy()
    if force_flat:
        x[undefined] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        r_cc = np.where(undefined, 0.0, close / prev_close - 1.0)

    if fill == "close_next":
        pos = x
        after_close = np.append(pos[1:], 0.0)
        gross = pos * r_cc
        trade = after_close - pos
        traded = np.abs(trade)
        held = pos
        fallback = np.zeros(n, dtype=bool)
    else:
        after_close = x.copy()
        if force_flat:
            nxt = np.append(undefined[1:], False)
            after_close[nxt] = 0.0
        after_close[-1] = 0.0
        x_on = np.concatenate([[0.0], after_close[:-1]])
        valid_open = np.isfinite(open_) & (open_ > 0)
        fallback = ~valid_open
        after_open = np.where(valid_open, x, x_on)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_on = np.where(undefined | ~valid_open, 0.0, open_ / prev_close - 1.0)
            r_id = np.where(valid_open, close / open_ - 1.0, 0.0)
        gross = np.where(valid_open, (1.0 + x_on * r_on) * (1.0 + after_open * r_id) - 1.0, x_on * r_cc)
        gross = np.where(undefined, 0.0, gross)
        trade = after_close - x_on
        traded = np.abs(after_open - x_on) + np.abs(after_close - after_open)
        held = after_open
    cost = c * traded * (1.0 + gross)
    net = gross - cost
    return {"position": held, "trade": trade, "traded": traded, "gross": gross, "cost": cost,
            "net": net, "fallback": fallback}


def _sizes(s: np.ndarray, sigma: pd.Series | None, prices: pd.DataFrame, close_all: np.ndarray, *,
           target: str, horizon: int, k_first: int, k_last: int, factor: int,
           settings: BacktestSettings) -> tuple[np.ndarray, int]:
    """Vol-target size per row (spec 012): 0 outside the decision rows and where no volatility is known.

    Returns the sizes and the number of decision rows with a non-zero direction but no volatility
    forecast (those decisions go flat).
    """
    if settings.vol_source == "forecast":
        if sigma is None:
            raise BacktestError("sizing 'vol_target' with vol_source 'forecast' needs the forecast's "
                                "sigma column; this model has none (use vol_source: ewma)")
        if target != "log_return":
            raise BacktestError("vol_source 'forecast' needs the log_return target (a price-target sigma "
                                "is in price units); use vol_source: ewma")
        vol = forecast_vol(sigma, prices, horizon)
    else:
        from src.models.volatility import load_volatility_config   # #17 baseline settings
        b = load_volatility_config().baselines
        vol = ewma_vol(close_all, lam=b.ewma_lambda, init_obs=b.ewma_init_obs, first=k_first)
    size = vol_scale(vol, target_vol=settings.target_vol, max_leverage=settings.max_leverage, factor=factor)
    size[:k_first] = 0.0
    decided = slice(k_first, k_last + 1)
    n_missing = int((np.isnan(size[decided]) & (s[decided] != 0)).sum())
    return np.nan_to_num(size, nan=0.0), n_missing


def _check_prices(prices: pd.DataFrame, fill: str) -> None:
    if not isinstance(prices, pd.DataFrame) or "close" not in prices.columns:
        raise BacktestError("prices must be a frame with a 'close' column (a cleaned load_series frame)")
    if not isinstance(prices.index, pd.DatetimeIndex) or not prices.index.is_monotonic_increasing \
            or prices.index.has_duplicates:
        raise BacktestError("prices must have a sorted DatetimeIndex without duplicates")
    if fill == "open_next" and "open_raw" not in prices.columns:
        raise BacktestError("fill 'open_next' needs an 'open_raw' column in prices")


def run_backtest(forecast: pd.Series, prices: pd.DataFrame, *, asset: str, target: str, horizon: int,
                 settings: BacktestSettings | None = None, meta: Mapping[str, Any] | None = None,
                 sigma: pd.Series | None = None) -> BacktestResult:
    """Backtest one forecast series (``y_pred`` by target date) against ``prices`` (contracts).

    ``sigma`` (the forecast's volatility by target date) is used only when ``settings.sizing`` is
    ``vol_target`` with ``vol_source: forecast`` (spec 012).
    """
    return _run(forecast, prices, asset=asset, target=target, horizon=horizon,
                settings=settings or load_backtest_settings(), meta=meta, sigma=sigma)


def run_class_backtest(proba: pd.DataFrame, prices: pd.DataFrame, *, asset: str, horizon: int,
                       settings: BacktestSettings | None = None, meta: Mapping[str, Any] | None = None
                       ) -> BacktestResult:
    """Backtest direction-classifier probabilities (spec 010, contracts/strategy_signals.md).

    The classes become long/flat/short decisions (``class_directions``: argmax, flat on a tie or
    below ``min_confidence``, long-only aware) and go through exactly the forecaster path as a
    log-return "forecast" of ±1/0 with the dead band switched off, so timing, sleeves, fills, costs,
    undefined returns, missing forecasts and buy-and-hold are shared code (SC-004).
    """
    settings = settings or load_backtest_settings()
    if not isinstance(proba, pd.DataFrame) or proba.empty:
        raise BacktestError("class probabilities must be a non-empty frame indexed by target date")
    decisions = class_directions(proba, settings)
    return _run(decisions, prices, asset=asset, target="log_return", horizon=horizon,
                settings=dataclasses.replace(settings, dead_band=0.0), meta=meta,
                class_run=(settings, proba))


def _run(forecast: pd.Series, prices: pd.DataFrame, *, asset: str, target: str, horizon: int,
         settings: BacktestSettings, meta: Mapping[str, Any] | None,
         class_run: tuple[BacktestSettings, pd.DataFrame] | None = None,
         sigma: pd.Series | None = None) -> BacktestResult:
    """The shared forecast/decision -> ledger path (``class_run`` carries the class-run extras)."""
    meta = dict(meta or {})
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise BacktestError(f"horizon must be an integer >= 1, got {horizon!r}")
    horizon = int(horizon)
    _check_prices(prices, settings.fill)
    if not isinstance(forecast, pd.Series) or forecast.empty:
        raise BacktestError("forecast must be a non-empty Series of y_pred indexed by target date")
    if forecast.index.has_duplicates:
        raise BacktestError("forecast has duplicate target dates")
    forecast = forecast.sort_index()

    ticker = resolve_asset(asset).ticker
    calendar = resolve_asset(asset).calendar
    factor = annualization_factor(ticker, settings)

    k = decision_rows(forecast, prices, horizon)
    k_first, k_last = int(k.min()), int(k.max())
    t0, t_end = k_first + 1, int(k_last + horizon)
    n_days = t_end - t0 + 1
    if n_days < settings.min_days:
        raise BacktestError(f"only {n_days} backtest days; the minimum is {settings.min_days} "
                            f"(backtest.yaml min_days)")

    close_all = prices["close"].to_numpy(dtype="float64")
    span = slice(t0, t_end + 1)
    close = close_all[span]
    prev_close = close_all[t0 - 1:t_end]
    if np.isnan(close).any() or np.isnan(prev_close).any():
        bad = prices.index[t0 - 1:t_end + 1][np.isnan(close_all[t0 - 1:t_end + 1])][0]
        raise BacktestError(f"missing close on {bad.date()} inside the backtest span")
    undefined = prev_close <= 0
    open_ = prices["open_raw"].to_numpy(dtype="float64")[span] if "open_raw" in prices.columns else None

    move = implied_move(forecast, prices, target, horizon)
    s = directions(move, settings, horizon=horizon, first=k_first)
    size, n_missing_vol = None, 0
    if settings.sizing == "vol_target":
        size, n_missing_vol = _sizes(s, sigma, prices, close_all, target=target, horizon=horizon,
                                     k_first=k_first, k_last=k_last, factor=factor, settings=settings)
        exposure = sleeve_exposure(s * size, horizon, settings.fill)[span]
    else:
        exposure = sleeve_exposure(s, horizon, settings.fill)[span]

    c = settings.cost_per_side
    strat = _simulate(exposure, fill=settings.fill, close=close, prev_close=prev_close, open_=open_,
                      undefined=undefined, force_flat=True, c=c)
    bh_exposure = np.ones(n_days)
    if settings.fill == "close_next":
        bh_exposure[0] = 0.0   # bought at the close of the first span row
    bh = _simulate(bh_exposure, fill=settings.fill, close=close, prev_close=prev_close, open_=open_,
                   undefined=undefined, force_flat=False, c=c)

    fc = np.full(len(prices), np.nan)
    fc[k] = forecast.to_numpy(dtype="float64")
    missing = np.isnan(move)
    missing_in_decisions = missing[k_first:k_last + 1]
    flag_missing = np.zeros(n_days, dtype=bool)
    # decision rows k_first+1 .. k_last fall inside the span (row k_first is the day before it)
    flag_missing[:k_last - k_first] = missing[k_first + 1:k_last + 1]

    ledger = pd.DataFrame({
        "close": close,
        "open": open_ if (open_ is not None and settings.fill == "open_next") else np.full(n_days, np.nan),
        "forecast": fc[span],
        "implied_move": move[span],
        "signal": s[span],
        "position": strat["position"],
        "trade": strat["trade"],
        "traded": strat["traded"],
        "gross_return": strat["gross"],
        "cost": strat["cost"],
        "net_return": strat["net"],
        "equity_gross": np.cumprod(1.0 + strat["gross"]),
        "equity_net": np.cumprod(1.0 + strat["net"]),
        "bh_position": bh["position"],
        "bh_gross_return": bh["gross"],
        "bh_cost": bh["cost"],
        "bh_net_return": bh["net"],
        "bh_equity_gross": np.cumprod(1.0 + bh["gross"]),
        "bh_equity_net": np.cumprod(1.0 + bh["net"]),
        "flag_missing_forecast": flag_missing,
        "flag_undefined_return": undefined,
        "flag_open_fallback": strat["fallback"],
    }, index=prices.index[span])
    ledger.index.name = "date"
    if size is not None:
        ledger["size"] = size[span]
    if class_run is not None:
        ledger["implied_move"] = np.nan
        proba = class_run[1].sort_index()
        p = np.full((len(prices), 3), np.nan)
        p[k] = proba[list(CLASS_COLUMNS)].reindex(forecast.index).to_numpy(dtype="float64")
        for j, col in enumerate(CLASS_COLUMNS):
            ledger[col] = p[span, j]

    rf = settings.risk_free_rate

    def stream(sim: dict[str, np.ndarray], key: str) -> dict[str, float]:
        return measures(sim[key], gross=sim["gross"], position=sim["position"], traded=sim["traded"],
                        cost=sim["cost"], factor=factor, risk_free_rate=rf)

    summary = summary_frame({
        "strategy_net": stream(strat, "net"),
        "strategy_gross": stream(strat, "gross"),
        "buy_hold_net": stream(bh, "net"),
        "buy_hold_gross": stream(bh, "gross"),
    })

    notes = (OPEN_NOTE,) if settings.fill == "open_next" else ()
    description = BacktestDescription(
        asset=ticker, model=str(meta.get("model", "unknown")), target=target, horizon=horizon,
        start=ledger.index[0], end=ledger.index[-1], n_days=n_days,
        validation_scheme=str(meta.get("validation_scheme", "unknown")),
        evaluation=str(meta.get("evaluation", "unknown")), fold_spec=dict(meta.get("fold_spec", {})),
        signal_mode=settings.signal_mode, dead_band=settings.dead_band, fill=settings.fill,
        missing_forecast=settings.missing_forecast, cost_per_side=c, risk_free_rate=rf,
        annualization_factor=factor, calendar=calendar,
        n_missing_forecast_days=int(missing_in_decisions.sum()),
        n_undefined_return_days=int(undefined.sum()),
        n_open_fallback_days=int(strat["fallback"].sum()),
        notes=notes,
    )
    if size is not None:
        description = dataclasses.replace(
            description, sizing="vol_target", target_vol=settings.target_vol,
            max_leverage=settings.max_leverage, vol_source=settings.vol_source,
            n_missing_vol_days=n_missing_vol)
    if class_run is not None:
        user = class_run[0]
        band_k = meta.get("band_k")
        description = dataclasses.replace(
            description, target="direction", dead_band=user.dead_band, signal_source="class",
            min_confidence=user.min_confidence, dead_band_used=False,
            band_k=None if band_k is None else float(band_k))
    return BacktestResult(description=description, ledger=ledger, summary=summary)


def backtest(result: Any, prices: pd.DataFrame, *, settings: BacktestSettings | None = None
             ) -> BacktestResult:
    """Backtest a ``WalkForwardResult`` or a ``ClassificationResult`` (walk-forward or final holdout)."""
    from src.validation.classification import ClassificationResult   # lazy: avoids an import cycle

    d = result.description
    meta = {"model": d.model, "validation_scheme": d.fold_spec.get("scheme", "unknown"),
            "evaluation": d.evaluation, "fold_spec": d.fold_spec}
    if isinstance(result, ClassificationResult):
        meta["band_k"] = result.band_k
        return run_class_backtest(result.records[list(CLASS_COLUMNS)], prices, asset=d.asset,
                                  horizon=d.horizon, settings=settings, meta=meta)
    sigma = result.records["sigma"] if "sigma" in result.records.columns else None
    return run_backtest(result.records["y_pred"], prices, asset=d.asset, target=d.target,
                        horizon=d.horizon, settings=settings, meta=meta, sigma=sigma)
