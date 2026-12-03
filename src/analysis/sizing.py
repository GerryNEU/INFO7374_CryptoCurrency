"""Sign-only vs volatility-targeted position sizing on development data (spec 012, issue #23).

Re-backtests the saved 009 walk-forward forecasts (``reports/dev``; no model is refitted) under
three sizings:

* ``sign``: the 007 behaviour, ±1/0 per sleeve;
* ``vol_target / ewma``: each decision scaled by ``min(target_vol / sigma_hat, max_leverage)`` with
  ``sigma_hat`` the EWMA of the closes (any model, either target);
* ``vol_target / forecast``: the same with the model's own ``sigma`` (log-return target only, so
  GARCH and Kalman).

Buy-and-hold is reported as is and as a vol-targeted long position (a constant +1 signal sized by
the EWMA), so a sized strategy can be compared with a sized benchmark. ``target_vol`` and
``max_leverage`` come from ``configs/backtest.yaml``. Development data only: the holdout was read
before this feature existed.

Run ``python -m src.analysis.sizing`` to write ``reports/tables/dev_sizing.{csv,md}`` and
``reports/tables/dev_sizing_btc_h1.{csv,md}``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import pandas as pd

from src.analysis.artifacts import save_table
from src.analysis.comparison import label_key, load_grid
from src.analysis.eda import load_dev_frame
from src.analysis.guard import require_dev_mode
from src.analysis.labels import RunLabel, costs_text
from src.analysis.settings import AnalysisSettings, load_analysis_settings
from src.data.fetch import Fetcher
from src.strategy.engine import backtest, run_backtest
from src.strategy.errors import BacktestError
from src.strategy.settings import BacktestSettings, load_backtest_settings

__all__ = ["SIZINGS", "MEASURES", "sizing_table", "sizing_label", "save_sizing_outputs", "TABLE_NAME"]

TABLE_NAME = "dev_sizing"
SIZINGS: tuple[tuple[str, str | None], ...] = (("sign", None), ("vol_target", "ewma"), ("vol_target", "forecast"))
MEASURES = ("total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown", "mean_abs_exposure",
            "turnover", "total_cost")
COLUMNS = ("model", "target", "horizon", "sizing", "vol_source", "basis", *MEASURES, "n_missing_vol_days")


def _settings(base: BacktestSettings, sizing: str, source: str | None) -> BacktestSettings:
    return base.with_overrides(sizing=sizing, vol_source=source or base.vol_source)


def _rows(model: str, target: str, horizon: int, sizing: str, source: str | None, summary: pd.DataFrame,
          stream: str, n_missing: int) -> list[dict]:
    out = []
    for basis in ("net", "gross"):
        col = summary[f"{stream}_{basis}"]
        out.append({"model": model, "target": target, "horizon": horizon, "sizing": sizing,
                    "vol_source": source or "", "basis": basis, **{m: col[m] for m in MEASURES},
                    "n_missing_vol_days": n_missing})
    return out


def sizing_table(settings: AnalysisSettings, *, fetcher: Fetcher | None = None,
                 directory: Path | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every saved grid model × sizing, net and gross, plus plain and vol-targeted buy-and-hold.

    Returns the table and the failures (``"model target hN sizing/source" -> message``), e.g. a
    vol-targeted run whose model has no ``sigma``.
    """
    require_dev_mode()
    grid = load_grid(directory if directory is not None else settings.outputs.dev)
    # the saved grid's own history (asset, price source and first day), not the current profile's,
    # so a replay sees exactly the prices the forecasts were made on
    prices, _ = load_dev_frame(dataclasses.replace(settings, asset=grid.asset, price_source=grid.price_source),
                               grid.start.date(), fetcher=fetcher)
    if len(prices) == 0 or prices.index[0] != grid.start:
        raise BacktestError(f"could not reload the saved grid's history from {grid.start.date()} "
                            f"(first row now {prices.index[0].date() if len(prices) else 'none'})")
    base = load_backtest_settings()
    rows: list[dict] = []
    failed: dict[str, str] = {}
    for (target, horizon), group in grid.cells.items():
        bh_done = False
        for label, result in group.comparison.results.items():
            model = label_key(label)
            for sizing, source in SIZINGS:
                if source == "forecast" and (target != "log_return" or "sigma" not in result.records.columns):
                    continue
                try:
                    bt = backtest(result, prices, settings=_settings(base, sizing, source))
                except BacktestError as exc:
                    failed[f"{model} {target} h{horizon} {sizing}/{source}"] = str(exc)
                    continue
                rows += _rows(model, target, horizon, sizing, source, bt.summary, "strategy",
                              bt.description.n_missing_vol_days)
                if not bh_done and sizing == "sign":
                    rows += _rows("buy_and_hold", target, horizon, "sign", None, bt.summary, "buy_hold", 0)
                    long = pd.Series(1.0, index=result.records.index)
                    sized = run_backtest(long, prices, asset=grid.asset, target="log_return", horizon=horizon,
                                         settings=_settings(base, "vol_target", "ewma"),
                                         meta={"model": "buy_and_hold (vol target)"})
                    rows += _rows("buy_and_hold", target, horizon, "vol_target", "ewma", sized.summary,
                                  "strategy", sized.description.n_missing_vol_days)
                    bh_done = True
    return pd.DataFrame(rows, columns=list(COLUMNS)), failed


def sizing_label(settings: AnalysisSettings, table: pd.DataFrame, directory: Path | None = None) -> RunLabel:
    grid = load_grid(directory if directory is not None else settings.outputs.dev)
    bt = load_backtest_settings()
    costs = f"{costs_text(bt)}; vol target {bt.target_vol:g}, cap {bt.max_leverage:g}"
    return RunLabel(grid.asset, grid.start, grid.end, "walk-forward", scheme="expanding", costs=costs)


def save_sizing_outputs(settings: AnalysisSettings, table: pd.DataFrame, directory: Path | None = None
                        ) -> list[Path]:
    """The full table and the focus view (log-return target, h = 1, models with a usable forecast)."""
    label = sizing_label(settings, table, directory)
    paths = list(save_table(table, TABLE_NAME, label, settings))
    focus = table[(table["target"] == "log_return") & (table["horizon"] == 1) & (table["model"] != "naive")]
    focus = focus.drop(columns=["target", "horizon"]).reset_index(drop=True)
    paths += save_table(focus, f"{TABLE_NAME}_btc_h1", label, settings)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.analysis.sizing",
                                     description="Compare sign-only and volatility-targeted sizing on the "
                                                 "saved development forecasts.")
    parser.add_argument("--profile", default="report", help="analysis.yaml profile (default: report)")
    args = parser.parse_args(argv)
    settings = load_analysis_settings(args.profile)
    table, failed = sizing_table(settings)
    for path in save_sizing_outputs(settings, table):
        print(f"wrote {path}")
    for key, msg in failed.items():
        print(f"failed: {key}: {msg}", file=sys.stderr)
    view = table[(table["target"] == "log_return") & (table["horizon"] == 1) & (table["basis"] == "net")]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(view.drop(columns=["target", "horizon", "basis"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
