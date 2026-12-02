"""Public data-layer entry points (contracts/data_api.md).

The holdout access mode is read from ``configs/data.yaml`` on every call. No function here takes a
``mode`` argument (spec FR-019a).
"""

from __future__ import annotations

import warnings
from datetime import date, timedelta
from typing import Literal

import pandas as pd

from src.config import Config, load_config
from src.data import _cache
from src.data._cache import RawCache
from src.data.assets import resolve_asset
from src.data.cleaning import PRICE_SOURCES, QualityReport, clean_series
from src.data.errors import DataUnavailableError, InvalidDateRangeError
from src.data.factors import attach_factor, factor_series, log_volume, rolling_vol
from src.data.fetch import Fetcher, YFinanceFetcher
from src.data.holdout import HoldoutPolicy

PriceSource = Literal["corrected", "raw"]


def _parse_date(value: date | str, name: str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise InvalidDateRangeError(f"{name}={value!r} is not an ISO date (YYYY-MM-DD)") from None


def _parse_range(start: date | str, end: date | str) -> tuple[date, date]:
    s, e = _parse_date(start, "start"), _parse_date(end, "end")
    if s > e:
        raise InvalidDateRangeError(f"start {s} is after end {e}")
    return s, e


def _load_raw(ticker: str, start: date, end: date, *, cfg: Config, policy: HoldoutPolicy,
              refresh: bool, fetcher: Fetcher) -> tuple[pd.DataFrame, list[dict]]:
    """Raw bars for ``start..end`` through the cache; downloads stop at ``policy.fetch_end``
    and before today's (incomplete) bar. Returns ``(frame, failed_intervals)``."""
    fetch_end = min(policy.fetch_end(end), _cache._utc_today() - timedelta(days=1))
    if fetch_end < start:
        return pd.DataFrame(), []
    cache = RawCache(cfg.data.cache_dir)
    if refresh:
        cache.invalidate(ticker)
    cached = cache.read(ticker)
    failures: list[dict] = []
    for s_, e_ in RawCache.missing_intervals(cached[1] if cached else None, start, fetch_end):
        try:
            new = fetcher.fetch(ticker, s_, e_)
        except DataUnavailableError as exc:
            failures.append({"start": s_, "end": e_, "reason": str(exc)})
            continue
        cache.merge_and_write(ticker, new, s_, e_)   # coverage end = clamped fetch end
    cached = cache.read(ticker)
    if cached is None:
        detail = "; ".join(f["reason"] for f in failures) or "nothing to fetch"
        raise DataUnavailableError(f"{ticker} {start}..{fetch_end}: no data available ({detail})")
    if failures:
        warnings.warn(
            f"{ticker}: could not download {len(failures)} interval(s); serving cached data only: "
            + "; ".join(f["reason"] for f in failures),
            stacklevel=3,
        )
    df = cached[0]
    return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(fetch_end))], failures


def load_series(
    ticker: str,
    start: date | str,
    end: date | str,
    *,
    price_source: PriceSource = "corrected",
    refresh: bool = False,
    fetcher: Fetcher | None = None,
) -> tuple[pd.DataFrame, QualityReport]:
    """Clean daily series for one guideline asset, with its data-quality report."""
    if price_source not in PRICE_SOURCES:
        raise ValueError(f"price_source must be one of {PRICE_SOURCES}, got {price_source!r}")
    cfg = load_config()
    asset = resolve_asset(ticker, cfg)
    s, e = _parse_range(start, end)
    policy = HoldoutPolicy(cfg.data.holdout)
    policy.check_request(asset.ticker, s, e)

    raw, failures = _load_raw(asset.ticker, s, e, cfg=cfg, policy=policy, refresh=refresh,
                              fetcher=fetcher or YFinanceFetcher())
    raw, truncated = policy.apply(raw, asset.ticker, s, e)
    if raw.empty:
        raise DataUnavailableError(f"{asset.ticker} {s}..{e}: no data available")

    df, report = clean_series(raw, cfg.data.cleaning, price_source, ticker=asset.ticker)
    if not asset.has_volume and "volume" in df.columns:
        df = df.drop(columns="volume")
        report.unavailable["volume"] = "all"
    report.requested_start, report.requested_end = s, e
    report.truncated_by_holdout = truncated
    if failures:
        report.unavailable["download"] = failures
    return df, report


def _factor_lookback(lag: int, ffill_max_days: int) -> timedelta:
    """History needed before ``start`` so the first panel rows can see a lagged, transformed value."""
    return timedelta(days=ffill_max_days + 7 * (lag + 1) + 7)


def build_panel(
    ticker: str,
    start: date | str,
    end: date | str,
    *,
    factors: list[str] | None = None,
    price_source: PriceSource = "corrected",
    refresh: bool = False,
    fetcher: Fetcher | None = None,
) -> tuple[pd.DataFrame, QualityReport]:
    """Target clean series joined with lagged external factors on the target's calendar.

    Adds, per factor ``k``: ``k``, ``k__filled``, ``k__unavailable``; plus ``vol_{w}`` for every
    configured rolling window and ``log_volume`` when the asset has volume.
    """
    fetcher = fetcher or YFinanceFetcher()
    df, report = load_series(ticker, start, end, price_source=price_source, refresh=refresh,
                             fetcher=fetcher)
    cfg = load_config()
    asset = resolve_asset(ticker, cfg)
    s, e = _parse_range(start, end)
    policy = HoldoutPolicy(cfg.data.holdout)
    panel_cfg = cfg.data.panel

    by_key = {f.key: f for f in cfg.factors}
    if factors is None:   # default: every factor except one that is the target itself (ETH-USD)
        selected = [f for f in cfg.factors if f.ticker != asset.ticker]
    else:
        unknown = [k for k in factors if k not in by_key]
        if unknown:
            raise ValueError(f"unknown factor key(s) {unknown}; configured: {list(by_key)}")
        selected = [by_key[k] for k in factors]

    panel = df.copy()
    vol = rolling_vol(panel["log_return"], panel_cfg.rolling_windows)
    for col in vol.columns:
        if vol[col].isna().all():
            report.unavailable[col] = "all"
            warnings.warn(f"{asset.ticker}: {len(panel)} rows is shorter than the {col} window; "
                          f"{col} is all NaN", stacklevel=2)
    panel = panel.join(vol)
    if "volume" in panel.columns:
        panel["log_volume"] = log_volume(panel["volume"])

    for f in selected:
        f_start = s - _factor_lookback(f.lag, panel_cfg.ffill_max_days)
        reason_missing = "factor_not_started"
        try:
            raw, failures = _load_raw(f.ticker, f_start, e, cfg=cfg, policy=policy, refresh=refresh,
                                      fetcher=fetcher)
            raw, _ = policy.apply(raw, f.ticker, f_start, e)
            if failures and raw.empty:
                reason_missing = "factor_download_failed"
        except DataUnavailableError:
            raw, reason_missing = pd.DataFrame(), "factor_download_failed"
        fs = factor_series(raw, f.transform)
        values, filled, unavailable = attach_factor(panel.index, fs, f.lag, panel_cfg.ffill_max_days,
                                                    asset.calendar)
        panel[f.key] = values
        panel[f"{f.key}__filled"] = filled
        panel[f"{f.key}__unavailable"] = unavailable

        report.filled[f.key] = [ts.date() for ts in panel.index[filled.to_numpy()]]
        if unavailable.any():
            first_obs = fs.index.min() if len(fs) else None
            entries = []
            for ts in panel.index[unavailable.to_numpy()]:
                if first_obs is None:
                    reason = reason_missing
                elif ts <= first_obs:
                    reason = "factor_not_started"
                else:
                    reason = "gap_exceeds_ffill_limit"
                entries.append({"date": ts.date(), "reason": reason})
            report.unavailable[f.key] = entries
    return panel, report
