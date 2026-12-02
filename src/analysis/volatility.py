"""Development-period volatility-forecast evaluation (spec 011, issue #17).

Tests the report's claim that GARCH is useful "for volatility, not direction": GARCH's ``sigma^2``
is scored against the rolling and EWMA variance baselines with variance MAE and QLIKE, on the
walk-forward folds of ``configs/validation.yaml``, for every asset and horizon in
``configs/volatility.yaml -> evaluation``.

Development data only. The final holdout has already been read once (spec 009), so these results
are not reported on it; ``load_dev_frame`` refuses to run outside ``holdout.mode: dev``.

Run ``python -m src.analysis.volatility`` to write ``reports/tables/dev_volatility.{csv,md}`` and
``reports/figures/dev_volatility_btc_h1.png``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.analysis.artifacts import save_figure, save_table
from src.analysis.eda import load_dev_frame
from src.analysis.labels import RunLabel
from src.analysis.settings import AnalysisSettings, load_analysis_settings
from src.data.errors import ConfigError
from src.data.fetch import Fetcher
from src.models.volatility import EvaluationConfig, load_volatility_config
from src.validation.results import OnFold
from src.validation.volatility import VOLATILITY_COLUMNS, VolatilityComparison, compare_volatility

__all__ = ["VolatilityRun", "run_volatility_eval", "volatility_leaderboard", "volatility_summary",
           "volatility_label", "volatility_chart", "save_volatility_outputs", "TABLE_NAME"]

TABLE_NAME = "dev_volatility"


@dataclass(eq=False)
class VolatilityRun:
    """Every (asset, horizon) comparison, plus each asset's development date range."""

    cells: dict[tuple[str, int], VolatilityComparison]
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    evaluation: EvaluationConfig


def _check_models(keys: tuple[str, ...]) -> None:
    from src.models import registry   # lazy: pulls in torch

    for key in keys:
        spec = registry.REGISTRY.get(key)
        if spec is None or spec.kind != "forecaster" or "log_return" not in spec.targets:
            raise ConfigError(f"volatility.yaml: evaluation.models: {key!r} is not a registered "
                              f"log-return forecaster")


def run_volatility_eval(settings: AnalysisSettings, *, fetcher: Fetcher | None = None,
                        on_fold: OnFold | None = None, evaluation: EvaluationConfig | None = None
                        ) -> VolatilityRun:
    """Score every configured model against both baselines on development data.

    Each asset uses its development rows from ``settings.comparison_start`` (or its first listed
    day, if later) to the day before the holdout cutoff, with ``evaluation.price_source`` (default
    ``raw``) instead of the analysis profile's. The spike correction decides whether day ``t`` was a
    one-day spike from the close of ``t + 1``, so corrected returns would leak a day of future
    information into every forecast origin. ``evaluation`` (tests only) replaces the
    ``evaluation`` block of ``configs/volatility.yaml``.
    """
    from src.models.registry import build   # lazy: pulls in torch

    ev = evaluation or load_volatility_config().evaluation
    _check_models(ev.models)
    cells: dict[tuple[str, int], VolatilityComparison] = {}
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for asset in ev.assets:
        df, _ = load_dev_frame(dataclasses.replace(settings, asset=asset, price_source=ev.price_source),
                               settings.comparison_start, fetcher=fetcher)   # dev-mode guard inside
        spans[asset] = (df.index[0], df.index[-1])
        for h in ev.horizons:
            models = {key: build(key, "log_return", h) for key in ev.models}
            cells[(asset, h)] = compare_volatility(models, df, asset=asset, reference=ev.reference,
                                                   on_fold=on_fold)
    return VolatilityRun(cells=cells, spans=spans, evaluation=ev)


def volatility_leaderboard(run: VolatilityRun, asset: str | None = None) -> pd.DataFrame:
    """One row per (asset, horizon, model), with the fold count; ``asset`` keeps one asset."""
    frames = []
    for (a, h), comp in run.cells.items():
        if asset is not None and a != asset:
            continue
        t = comp.table.reset_index()
        t.insert(0, "horizon", h)
        t.insert(0, "asset", a)
        t.insert(3, "n_folds", len(comp.plan.folds))
        frames.append(t)
    if not frames:
        raise ValueError(f"no results for asset {asset!r}")
    return pd.concat(frames, ignore_index=True)[["asset", "horizon", "model", "n_folds", *VOLATILITY_COLUMNS]]


def volatility_summary(run: VolatilityRun) -> pd.DataFrame:
    """Per (asset, horizon): the best model under each loss and each scored model's distance to the reference.

    ``<model>_qlike_diff`` < 0 and ``<model>_mae_ratio`` < 1 mean better than the reference baseline.
    """
    rows = []
    for (a, h), comp in run.cells.items():
        t = comp.table
        row: dict[str, object] = {"asset": a, "horizon": h, "best_qlike": t["qlike"].idxmin(),
                                  "best_variance_mae": t["variance_mae"].idxmin()}
        for key in run.evaluation.models:
            row[f"{key}_qlike_diff"] = t.loc[key, "qlike_diff"]
            row[f"{key}_mae_ratio"] = t.loc[key, "variance_mae_ratio"]
        rows.append(row)
    return pd.DataFrame(rows)


def volatility_label(run: VolatilityRun, asset: str | None = None) -> RunLabel:
    spans = {a: s for a, s in run.spans.items() if asset is None or a == asset}
    start = min(s for s, _ in spans.values())
    end = max(e for _, e in spans.values())
    schemes = {c.plan.spec.scheme for (a, _), c in run.cells.items() if a in spans}
    return RunLabel(", ".join(spans), start, end, "walk-forward", target="log_return",
                    scheme="/".join(sorted(schemes)))


def volatility_chart(comp: VolatilityComparison, *, window: int = 30) -> Figure:
    """Forecast daily volatility of every model against a centred rolling realized volatility.

    The realized line is only a visual reference (it looks ahead by ``window / 2`` days); the
    scores use the squared return of each day.
    """
    first = next(iter(comp.results.values())).records
    realized = np.sqrt((first["y_true"] ** 2).rolling(window, center=True, min_periods=window // 2).mean())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(realized.index, realized * 100, color="0.6", lw=1.0, label=f"realized ({window}-day centred RMS)")
    for label, res in comp.results.items():
        ax.plot(res.records.index, res.records["sigma"] * 100, lw=0.9, label=f"{label} forecast")
    asset = next(iter(comp.results.values())).description.asset
    ax.set_title(f"{asset}: forecast daily volatility, walk-forward (h={comp.horizon})")
    ax.set_ylabel("daily volatility (%)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def save_volatility_outputs(run: VolatilityRun, settings: AnalysisSettings) -> list[Path]:
    """Write the full table, the summary and, for the focus asset if present, its table and h=1 chart."""
    paths = list(save_table(volatility_leaderboard(run), TABLE_NAME, volatility_label(run), settings))
    paths += save_table(volatility_summary(run), f"{TABLE_NAME}_summary", volatility_label(run), settings)
    asset = settings.asset
    if asset in run.spans:
        short = asset.split("-")[0].lower()
        paths += save_table(volatility_leaderboard(run, asset), f"{TABLE_NAME}_{short}",
                            volatility_label(run, asset), settings)
        focus = run.cells.get((asset, 1))
        if focus is not None:
            paths.append(save_figure(volatility_chart(focus), f"{TABLE_NAME}_{short}_h1", settings))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.analysis.volatility",
                                     description="Score GARCH volatility forecasts against rolling and "
                                                 "EWMA baselines on development data.")
    parser.add_argument("--profile", default="report", help="analysis.yaml profile (default: report)")
    args = parser.parse_args(argv)
    settings = load_analysis_settings(args.profile)
    run = run_volatility_eval(settings)
    for path in save_volatility_outputs(run, settings):
        print(f"wrote {path}")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(volatility_summary(run).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
