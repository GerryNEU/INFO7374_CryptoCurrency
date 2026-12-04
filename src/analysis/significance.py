"""Are the forecast gains real? Significance, interval calibration and cost sensitivity (spec 015).

From saved forecasts only (no model is refitted):

* Diebold–Mariano tests of every model against the naive baseline on the same rows, for the
  walk-forward development grid (``reports/dev``) and for the recorded holdout run;
* coverage of the models' central prediction intervals with Kupiec's test, on the same two sets;
* development data only: the walk-forward forecasts re-traded at a range of costs per side, the
  net Sharpe at each cost and the break-even cost at which it reaches zero.

The holdout statistics are computed after the holdout was read; they evaluate frozen forecasts and
inform no choice. Settings: ``configs/significance.yaml``.

Run ``python -m src.analysis.significance`` (development mode) to write ``reports/tables/
{dev,holdout}_dm``, ``{dev,holdout}_coverage``, ``dev_cost_sensitivity``, ``dev_break_even`` and
``reports/figures/dev_cost_sensitivity_h1.png``.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.analysis.artifacts import save_figure, save_table
from src.analysis.comparison import label_key, load_grid
from src.analysis.eda import load_dev_frame
from src.analysis.guard import require_dev_mode
from src.analysis.labels import RunLabel, costs_text
from src.analysis.settings import AnalysisSettings, load_analysis_settings
from src.config import resolve_config_dir
from src.data.errors import ConfigError
from src.data.fetch import Fetcher
from src.models import registry
from src.strategy.engine import backtest
from src.strategy.errors import BacktestError
from src.strategy.settings import load_backtest_settings
from src.validation.significance import diebold_mariano, interval_coverage

__all__ = ["SignificanceSettings", "load_significance_settings", "dm_table", "coverage_table",
           "cost_sensitivity_table", "break_even_table", "dev_results", "holdout_results", "main"]

CONFIG_FILE = "significance.yaml"
NAIVE = "naive"
Results = dict[tuple[str, str, int], Any]       # (model, target, horizon) -> WalkForwardResult


@dataclass(frozen=True)
class SignificanceSettings:
    alpha: float
    loss: str
    alternative: str
    costs_per_side: tuple[float, ...]
    figure_horizon: int


def _fail(key: str, reason: str) -> ConfigError:
    return ConfigError(f"{CONFIG_FILE}: {key}: {reason}")


def load_significance_settings(config_dir: str | Path | None = None) -> SignificanceSettings:
    path = resolve_config_dir(config_dir) / CONFIG_FILE
    if not path.is_file():
        raise ConfigError(f"{CONFIG_FILE}: file not found at {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    alpha = raw.get("alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise _fail("alpha", f"must be in (0, 1), got {alpha!r}")
    dm = raw.get("dm") or {}
    if dm.get("loss") not in ("squared", "absolute"):
        raise _fail("dm.loss", f"must be squared or absolute, got {dm.get('loss')!r}")
    if dm.get("alternative") not in ("less", "two-sided"):
        raise _fail("dm.alternative", f"must be less or two-sided, got {dm.get('alternative')!r}")
    cs = raw.get("cost_sensitivity") or {}
    costs = cs.get("costs_per_side")
    if (not isinstance(costs, list) or len(costs) < 2 or any(not isinstance(c, (int, float)) or c < 0 for c in costs)
            or sorted(costs) != costs):
        raise _fail("cost_sensitivity.costs_per_side", "must be an increasing list of >= 2 non-negative numbers")
    h = cs.get("figure_horizon")
    if not isinstance(h, int) or isinstance(h, bool) or h < 1:
        raise _fail("cost_sensitivity.figure_horizon", f"must be an integer >= 1, got {h!r}")
    return SignificanceSettings(float(alpha), dm["loss"], dm["alternative"], tuple(float(c) for c in costs), h)


# ----------------------------------------------------------------------------- saved forecasts

def _scored(records: pd.DataFrame) -> pd.DataFrame:
    return records[records["scored"].astype(bool)] if "scored" in records.columns else records


def dev_results(settings: AnalysisSettings, directory: Path | None = None):
    """The saved walk-forward grid as ``{(model, target, horizon): WalkForwardResult}`` and the grid."""
    grid = load_grid(directory if directory is not None else settings.outputs.dev)
    out: Results = {}
    for (target, horizon), group in grid.cells.items():
        for label, result in group.comparison.results.items():
            out[(label_key(label), target, int(horizon))] = result
    return out, grid


def holdout_results(settings: AnalysisSettings):
    """The latest completed holdout run of the active manifest, or ``(None, None)`` if there is none."""
    from src.analysis.holdout import holdout_runs, load_holdout
    from src.analysis.manifest import active_manifest
    try:
        manifest = active_manifest(settings.outputs.manifests)
    except Exception:  # noqa: BLE001 - no frozen manifest yet
        return None, None
    runs = [r for r in holdout_runs(settings.outputs.holdout)
            if r.status == "completed" and r.fingerprint == manifest.fingerprint]
    if not runs:
        return None, None
    outcome = load_holdout(runs[-1].run_id, settings.outputs.holdout, settings=settings)
    out: Results = {}
    for key, result in outcome.results.items():
        model, target, horizon = key.split("/")
        out[(label_key(model), target, int(horizon))] = result
    return out, runs[-1]


# ----------------------------------------------------------------------------- tables

BENCHMARKS = ("naive", "zero")


def _dm_row(model, target, horizon, benchmark, ea, eb, sig) -> dict[str, Any]:
    r = diebold_mariano(ea, eb, horizon=horizon, loss=sig.loss, alternative=sig.alternative)
    rmse_a = float(np.sqrt(np.nanmean(ea ** 2)))
    rmse_b = float(np.sqrt(np.nanmean(eb ** 2)))
    return {"model": model, "target": target, "horizon": horizon, "benchmark": benchmark, "n": r.n,
            "rmse_model": rmse_a, "rmse_benchmark": rmse_b, "rmse_ratio": rmse_a / rmse_b if rmse_b else math.nan,
            "mean_loss_diff": r.mean_diff, "dm_stat": r.statistic, "p_value": r.p_value,
            "significant": bool(r.p_value < sig.alpha) if math.isfinite(r.p_value) else False}


def dm_table(results: Results, sig: SignificanceSettings) -> pd.DataFrame:
    """Every model against two benchmarks on common rows.

    * ``naive``: the project's naive baseline (price: tomorrow = today; log return: repeat the last
      return), the benchmark of every leaderboard;
    * ``zero`` (log-return target only): forecast a zero return, i.e. the random walk. It needs no
      fitting (its error is the realised return) and is the stricter benchmark for returns: beating
      "repeat the last return" can come from shrinking towards zero alone.
    """
    rows = []
    for (model, target, horizon), res in sorted(results.items()):
        naive = results.get((NAIVE, target, horizon))
        if model == NAIVE or naive is None:
            continue
        a, b = _scored(res.records), _scored(naive.records)
        common = a.index.intersection(b.index)
        ea = (a.loc[common, "y_true"] - a.loc[common, "y_pred"]).to_numpy()
        eb = (b.loc[common, "y_true"] - b.loc[common, "y_pred"]).to_numpy()
        rows.append(_dm_row(model, target, horizon, "naive", ea, eb, sig))
        if target == "log_return":
            rows.append(_dm_row(model, target, horizon, "zero", ea, a.loc[common, "y_true"].to_numpy(), sig))
    return pd.DataFrame(rows)


def coverage_table(results: Results, sig: SignificanceSettings) -> pd.DataFrame:
    """Coverage of every model's central prediction interval, at its configured level."""
    rows = []
    for (model, target, horizon), res in sorted(results.items()):
        rec = _scored(res.records)
        if model == NAIVE or not {"lower", "upper"} <= set(rec.columns) or rec["upper"].isna().all():
            continue
        level = float(registry.model_config(model).get("interval_level", 0.95))
        c = interval_coverage(rec["y_true"], rec["lower"], rec["upper"], level=level)
        rows.append({"model": model, "target": target, "horizon": horizon, "level": level, "n": c.n,
                     "coverage": c.coverage, "n_below": c.n_below, "n_above": c.n_above,
                     "mean_width": c.mean_width, "kupiec_lr": c.lr_statistic, "p_value": c.p_value,
                     "calibrated": bool(c.p_value >= sig.alpha) if math.isfinite(c.p_value) else False})
    return pd.DataFrame(rows)


def cost_sensitivity_table(settings: AnalysisSettings, sig: SignificanceSettings, *,
                           fetcher: Fetcher | None = None, directory: Path | None = None) -> pd.DataFrame:
    """Net Sharpe, net return and costs of every saved walk-forward strategy at each cost per side."""
    require_dev_mode()
    results, grid = dev_results(settings, directory)
    prices, _ = load_dev_frame(dataclasses.replace(settings, asset=grid.asset, price_source=grid.price_source),
                               grid.start.date(), fetcher=fetcher)
    base = load_backtest_settings()
    rows = []
    for (model, target, horizon), res in sorted(results.items()):
        for c in sig.costs_per_side:
            try:
                bt = backtest(res, prices, settings=base.with_overrides(cost_per_side=c))
            except BacktestError:
                continue
            s = bt.summary
            rows.append({"model": model, "target": target, "horizon": horizon, "cost_per_side": c,
                         "sharpe_net": s.loc["sharpe", "strategy_net"], "total_return_net": s.loc["total_return", "strategy_net"],
                         "total_cost": s.loc["total_cost", "strategy_net"], "turnover": s.loc["turnover", "strategy_net"],
                         "buy_hold_sharpe_net": s.loc["sharpe", "buy_hold_net"]})
    return pd.DataFrame(rows)


def _break_even(costs: np.ndarray, sharpe: np.ndarray) -> tuple[float, str]:
    if not np.isfinite(sharpe).all():
        return math.nan, "undefined"
    if sharpe[0] <= 0:
        return 0.0, "loses before costs"
    if sharpe[-1] > 0:
        return math.nan, f"profitable at every cost up to {costs[-1] * 100:g}%"
    i = int(np.argmax(sharpe <= 0))
    c0, c1, s0, s1 = costs[i - 1], costs[i], sharpe[i - 1], sharpe[i]
    return float(c0 + (c1 - c0) * s0 / (s0 - s1)), "break-even"


def break_even_table(table: pd.DataFrame, default_cost: float) -> pd.DataFrame:
    """Per strategy: Sharpe before costs, at the default cost, and the cost at which it reaches zero."""
    rows = []
    for (model, target, horizon), g in table.groupby(["model", "target", "horizon"], sort=True):
        g = g.sort_values("cost_per_side")
        costs, sharpe = g["cost_per_side"].to_numpy(), g["sharpe_net"].to_numpy(dtype=float)
        be, status = _break_even(costs, sharpe)
        at_default = g.loc[np.isclose(g["cost_per_side"], default_cost), "sharpe_net"]
        bh = g.loc[np.isclose(g["cost_per_side"], default_cost), "buy_hold_sharpe_net"]
        bh_sharpe = float(bh.iloc[0]) if len(bh) else math.nan
        s_def = float(at_default.iloc[0]) if len(at_default) else math.nan
        rows.append({"model": model, "target": target, "horizon": horizon, "sharpe_no_cost": sharpe[0],
                     "sharpe_default_cost": s_def, "buy_hold_sharpe": bh_sharpe,
                     "beats_buy_hold": bool(s_def > bh_sharpe) if math.isfinite(s_def) and math.isfinite(bh_sharpe) else False,
                     "turnover": float(g["turnover"].iloc[0]), "break_even_cost": be, "status": status})
    return pd.DataFrame(rows)


def cost_figure(table: pd.DataFrame, sig: SignificanceSettings, default_cost: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"garch": "#0b62b0", "kalman": "#d4572a", "rnn": "#138a72", "lstm": "#c49300", NAIVE: "#57534c"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, target in zip(axes, ("log_return", "price")):
        sub = table[(table["target"] == target) & (table["horizon"] == sig.figure_horizon)]
        for model, g in sub.groupby("model"):
            ax.plot(g["cost_per_side"] * 100, g["sharpe_net"], marker="o", ms=3, lw=1.6,
                    color=colors.get(model, "#999999"), ls="--" if model == NAIVE else "-",
                    label="naive" if model == NAIVE else model)
        bh = sub.groupby("cost_per_side")["buy_hold_sharpe_net"].first()
        if len(bh):
            ax.plot(bh.index * 100, bh.values, color="#111111", lw=1.2, ls=":", label="buy-and-hold")
        ax.axhline(0, color="#8a857b", lw=0.8)
        ax.axvline(default_cost * 100, color="#8a857b", lw=0.8, ls="--")
        ax.set_title(f"{'Log-return' if target == 'log_return' else 'Price'} target, h = {sig.figure_horizon}")
        ax.set_xlabel("Cost per side (%)")
        ax.set_ylabel("Net Sharpe")
        ax.grid(axis="y", color="#ece9e2")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- CLI

def holdout_label(settings: AnalysisSettings, run) -> RunLabel:
    return RunLabel(settings.asset, run.holdout_start, run.holdout_end, "final holdout",
                    scheme="one fit on development data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.analysis.significance",
                                     description="DM tests, interval coverage and cost sensitivity from saved forecasts.")
    parser.add_argument("--profile", default="report", help="analysis.yaml profile (default: report)")
    args = parser.parse_args(argv)
    settings = load_analysis_settings(args.profile)
    sig = load_significance_settings()
    require_dev_mode()
    dev, grid = dev_results(settings)
    dev_label = RunLabel(grid.asset, grid.start, grid.end, "walk-forward", scheme="expanding")
    written = [*save_table(dm_table(dev, sig), "dev_dm", dev_label, settings),
               *save_table(coverage_table(dev, sig), "dev_coverage", dev_label, settings)]
    hold, run = holdout_results(settings)
    if hold is not None:
        label = holdout_label(settings, run)
        written += [*save_table(dm_table(hold, sig), "holdout_dm", label, settings),
                    *save_table(coverage_table(hold, sig), "holdout_coverage", label, settings)]
    base = load_backtest_settings()
    costs = cost_sensitivity_table(settings, sig)
    trade_label = dataclasses.replace(dev_label, costs=f"costs {', '.join(f'{c * 100:g}%' for c in sig.costs_per_side)} "
                                                       f"per side (default {costs_text(base)})")
    written += [*save_table(costs, "dev_cost_sensitivity", trade_label, settings),
                *save_table(break_even_table(costs, base.cost_per_side), "dev_break_even", trade_label, settings)]
    written.append(save_figure(cost_figure(costs, sig, base.cost_per_side), f"dev_cost_sensitivity_h{sig.figure_horizon}", settings))
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
