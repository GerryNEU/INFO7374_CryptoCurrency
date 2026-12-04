"""Headline numbers for the presentation site (``docs/presentation/``), read from saved tables.

``python -m src.analysis.presentation`` writes ``docs/presentation/shared/results.js``. Every number
on the presentation pages is a ``<span data-r="key">`` filled from that file, so the slides cannot
drift from ``reports/``. ``tests/analysis/test_presentation.py`` checks the committed file is current.
Reads only saved outputs; loads no market data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.settings import load_analysis_settings

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "docs" / "presentation" / "shared" / "results.js"
NAIVE = ("naive", "naive (baseline)")


def _pct(x: float, digits: int = 1, signed: bool = False) -> str:
    return f"{x * 100:{'+' if signed else ''}.{digits}f}%"


def _csv(tables: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(tables / f"{name}.csv")
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower() == "true"


def numbers(outputs=None) -> dict[str, str]:
    """Display strings keyed by the names used in the presentation HTML."""
    out = outputs or load_analysis_settings().outputs
    t = out.tables
    r: dict[str, str] = {}

    summary = pd.read_csv(t / "eda_summary.csv", index_col=0)["value"]
    r["eda_obs"] = f"{int(float(summary['observations'])):,}"
    r["eda_first"] = str(summary["first date"])
    r["eda_last"] = str(summary["last date"])
    r["eda_vol"] = _pct(float(summary["annualized volatility (x sqrt 365, 7d calendar)"]), 0)
    r["eda_kurt"] = f"{float(summary['excess kurtosis']):.1f}"
    r["eda_min"] = _pct(float(summary["minimum"]), 1)
    r["eda_min_date"] = str(summary["minimum date"])

    st = _csv(t, "eda_stationarity").set_index(["test", "series"])
    r["adf_price_p"] = f"{st.loc[('adf', 'log_price'), 'p_value']:.2f}"
    r["adf_return_stat"] = f"{st.loc[('adf', 'log_return'), 'statistic']:.1f}"
    lb = _csv(t, "eda_ljung_box").set_index(["test", "lag"])
    r["lb_ret10_p"] = f"{lb.loc[('ljung_box', 10), 'p_value']:.3f}"
    r["lb_sq10_p"] = f"{lb.loc[('ljung_box_sq', 10), 'p_value']:.0e}"
    arch = _csv(t, "eda_arch_lm").iloc[0]
    r["arch_lm_p"] = f"{arch['p_value']:.0e}"

    gp = pd.read_csv(t / "dev_garch_params.csv", index_col=0).apply(pd.to_numeric, errors="coerce")
    r["garch_alpha"] = f"{gp.loc['alpha', 'unconditional']:.3f}"
    r["garch_beta"] = f"{gp.loc['beta', 'unconditional']:.3f}"
    r["garch_persistence"] = f"{gp.loc['persistence', 'unconditional']:.3f}"
    r["garch_init_unc"] = f"{gp.loc['init_variance', 'unconditional']:.6f}"
    r["garch_init_guide"] = f"{gp.loc['init_variance', 'guideline']:.6f}"
    r["garch_init_ratio"] = f"{gp.loc['init_variance', 'unconditional'] / gp.loc['init_variance', 'guideline']:.0f}"

    lead = _csv(t, "dev_forecast_leaderboard")
    r["dev_n_scored"] = f"{int(lead['n_scored'].max()):,}"
    lr1 = lead[(lead["target"] == "log_return") & (lead["horizon"] == 1) & ~lead["model"].isin(NAIVE)]
    best = lr1.loc[lr1["rmse_ratio"].idxmin()]
    r["dev_best_lr_ratio"] = f"{best['rmse_ratio']:.3f}"
    pr = lead[(lead["target"] == "price") & ~lead["model"].isin(NAIVE)]
    r["dev_price_ratio_min"] = f"{pr['rmse_ratio'].min():.3f}"
    r["dev_price_ratio_max"] = f"{pr['rmse_ratio'].max():.3f}"
    r["dev_dir_max"] = _pct(lr1["dir_acc"].max())
    folds_file = out.dev / "records" / "garch_log_return_h1_folds.csv"
    r["dev_folds"] = str(len(pd.read_csv(folds_file))) if folds_file.is_file() else "n/a"

    for split in ("dev", "holdout"):
        dm = _csv(t, f"{split}_dm")
        naive = dm[(dm["benchmark"] == "naive") & (dm["target"] == "log_return")]
        zero = dm[dm["benchmark"] == "zero"]
        price = dm[(dm["benchmark"] == "naive") & (dm["target"] == "price")]
        r[f"{split}_dm_naive_sig"] = f"{int(_true(naive['significant']).sum())} / {len(naive)}"
        r[f"{split}_dm_zero_sig"] = f"{int(_true(zero['significant']).sum())} / {len(zero)}"
        r[f"{split}_dm_price_sig"] = f"{int(_true(price['significant']).sum())} / {len(price)}"
        r[f"{split}_zero_ratio_min"] = f"{zero['rmse_ratio'].min():.3f}"
        r[f"{split}_naive_p_max"] = f"{naive['p_value'].max():.0e}"
        cov = _csv(t, f"{split}_coverage")
        g = cov[(cov["model"] == "garch") & (cov["target"] == "log_return")]
        r[f"{split}_garch_cov_h1"] = _pct(float(g.loc[g["horizon"] == 1, "coverage"].iloc[0]))
        r[f"{split}_garch_calibrated"] = f"{int(_true(g['calibrated']).sum())} / {len(g)}"
        nets = cov[cov["model"].isin(["rnn", "lstm"]) & (cov["target"] == "log_return")]
        r[f"{split}_nn_cov"] = _pct(float(nets["coverage"].mean()))

    be = _csv(t, "dev_break_even")
    nv = be[(be["model"] == "naive") & (be["target"] == "log_return") & (be["horizon"] == 1)].iloc[0]
    r["naive_sharpe_nocost"] = f"{nv['sharpe_no_cost']:.2f}"
    r["naive_break_even"] = _pct(float(nv["break_even_cost"]), 2)
    r["bh_sharpe_dev"] = f"{be['buy_hold_sharpe'].iloc[0]:.2f}"
    r["beats_bh_dev"] = f"{int(_true(be['beats_buy_hold']).sum())} / {len(be[~be['model'].isin(NAIVE)])}"
    garch_be = be[(be["model"] == "garch") & (be["target"] == "log_return") & (be["horizon"] == 1)].iloc[0]
    r["garch_sharpe_dev"] = f"{garch_be['sharpe_default_cost']:.2f}"
    r["garch_turnover"] = f"{garch_be['turnover']:.0f}"

    ha = _csv(t, "holdout_forecast_metrics")
    hb = _csv(t, "holdout_backtest")
    r["holdout_days"] = str(int(ha["n_scored"].max()))
    m = hb[~hb["model"].isin(NAIVE)]
    r["holdout_bh_return"] = _pct(float(hb.loc[(hb["target"] == "log_return") & (hb["horizon"] == 1), "buy_hold_total_return_net"].iloc[0]), 1, True)
    win = m.loc[m["total_return_net"].idxmax()]
    r["holdout_best_return"] = _pct(float(win["total_return_net"]), 1, True)
    r["holdout_best_name"] = f"{win['model']} · {win['target']} · h={int(win['horizon'])}"
    dev_net = _csv(t, "dev_backtest_net")
    wf = dev_net[(dev_net["model"] == win["model"]) & (dev_net["target"] == win["target"]) & (dev_net["horizon"] == win["horizon"])]
    r["holdout_best_wf_return"] = _pct(float(wf["total_return"].iloc[0]), 0, True) if len(wf) else "n/a"
    price_rows = ha[ha["target"] == "price"]
    beat = 0
    for h, grp in price_rows.groupby("horizon"):
        nrm = grp.loc[grp["model"].isin(NAIVE), "rmse"].iloc[0]
        beat += int((grp.loc[~grp["model"].isin(NAIVE), "rmse"] < nrm).sum())
    r["holdout_price_beat"] = f"{beat} / {len(price_rows[~price_rows['model'].isin(NAIVE)])}"
    lrh = ha[(ha["target"] == "log_return") & ~ha["model"].isin(NAIVE)]
    r["holdout_dir_max"] = _pct(lrh["dir_acc"].max())

    manifest = (out.manifests / "ACTIVE").read_text().strip()
    r["manifest"] = manifest
    runs = [json.loads(x) for x in (out.holdout / "runs.jsonl").read_text().splitlines() if x.strip()]
    done = [x for x in runs if x.get("status") == "completed"]
    r["holdout_start"] = done[-1]["holdout_start"]
    r["holdout_end"] = done[-1]["holdout_end"]
    r["holdout_runs"] = str(len(done))
    return r


def render(outputs=None) -> str:
    body = json.dumps(numbers(outputs), indent=2, ensure_ascii=False, sort_keys=True)
    return (
        "/* GENERATED by `python -m src.analysis.presentation` from reports/tables. Do not edit by hand.\n"
        " * Usage: <span data-r=\"key\">fallback</span>; the text is replaced on load. */\n"
        f"window.CFL_RESULTS = {body};\n"
        "(function () {\n"
        "  function fill() {\n"
        "    document.querySelectorAll('[data-r]').forEach(function (el) {\n"
        "      var v = window.CFL_RESULTS[el.getAttribute('data-r')];\n"
        "      if (v != null) el.textContent = v;\n"
        "    });\n"
        "  }\n"
        "  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', fill);\n"
        "  else fill();\n"
        "})();\n")


def main(argv: list[str] | None = None) -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(render())
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
