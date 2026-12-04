"""Findings: the frozen holdout conclusions and the development leaderboard (spec 014 FR-002–FR-004).

Built only from files the analysis layer already wrote under ``reports/`` (manifest, holdout runs
log, holdout and development tables, holdout backtest ledgers). It never reads ``data/`` and never
calls the data loader, so it shows recorded results without a new holdout access. Every verdict is
computed here from the saved tables; every displayed number is formatter text.
Framework-free: no Streamlit, no Plotly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.app import formatting as fmt
from src.app.views import cell, clean, model_label, series, table

NAIVE = "naive"
TARGET_LABELS = {"price": "Price", "log_return": "Log return"}
EQUITY_TARGETS = ("log_return", "price")          # holdout equity overlays shown, horizon 1
TABLES = {
    "holdout_accuracy": "holdout_forecast_metrics.csv",
    "holdout_backtest": "holdout_backtest.csv",
    "holdout_vs_wf": "holdout_vs_walk_forward.csv",
    "dev_accuracy": "dev_forecast_leaderboard.csv",
    "dev_backtest": "dev_backtest_net.csv",
}
SIG4 = (lambda v: fmt.num(v, 4))
COLUMN_FORMATS = {
    "rmse": ("RMSE", SIG4), "mae": ("MAE", SIG4), "mape": ("MAPE (%)", fmt.fixed(2)),
    "dir_acc": ("Directional accuracy", fmt.pct), "rmse_ratio": ("RMSE / naive", fmt.fixed(3)),
    "mae_ratio": ("MAE / naive", fmt.fixed(3)), "n_scored": ("Scored days", fmt.count),
    "total_return_net": ("Net return", fmt.signed_pct), "total_return_gross": ("Gross return", fmt.signed_pct),
    "sharpe_net": ("Net Sharpe", fmt.fixed(2)), "sharpe_gross": ("Gross Sharpe", fmt.fixed(2)),
    "max_drawdown_net": ("Max drawdown", fmt.pct), "total_cost": ("Costs", lambda v: fmt.pct(v, 2)),
    "buy_hold_total_return_net": ("B&H net return", fmt.signed_pct), "buy_hold_sharpe_net": ("B&H Sharpe", fmt.fixed(2)),
    "n_days": ("Days", fmt.count), "total_return": ("Net return", fmt.signed_pct),
    "annual_return": ("Annual return", fmt.signed_pct), "annual_vol": ("Annual volatility", fmt.pct),
    "sharpe": ("Net Sharpe", fmt.fixed(2)), "max_drawdown": ("Max drawdown", fmt.pct),
    "hit_rate": ("Hit rate", fmt.pct),
    "rmse_wf": ("RMSE walk-forward", SIG4), "rmse_holdout": ("RMSE holdout", SIG4),
    "mae_wf": ("MAE walk-forward", SIG4), "mae_holdout": ("MAE holdout", SIG4),
    "dir_acc_wf": ("Dir. acc. walk-forward", fmt.pct), "dir_acc_holdout": ("Dir. acc. holdout", fmt.pct),
}
SIGNED = {"Net return", "Gross return", "Net Sharpe", "Gross Sharpe", "Annual return", "B&H net return"}
TABLE_COLUMNS = {
    "holdout_accuracy": ("n_scored", "rmse", "mae", "mape", "dir_acc"),
    "holdout_backtest": ("total_return_net", "total_return_gross", "sharpe_net", "max_drawdown_net", "total_cost",
                         "buy_hold_total_return_net", "buy_hold_sharpe_net", "n_days"),
    "holdout_vs_wf": ("rmse_wf", "rmse_holdout", "mae_wf", "mae_holdout", "dir_acc_wf", "dir_acc_holdout"),
    "dev_accuracy": ("n_scored", "rmse", "mae", "dir_acc", "rmse_ratio"),
    "dev_backtest": ("total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown", "hit_rate", "n_days"),
}
TABLE_TITLES = {
    "holdout_accuracy": "Holdout forecast accuracy",
    "holdout_backtest": "Holdout backtest (0.1% per side, gross and net)",
    "holdout_vs_wf": "Holdout next to walk-forward",
    "dev_accuracy": "Walk-forward forecast leaderboard (development data)",
    "dev_backtest": "Walk-forward backtest, net of costs (development data)",
}


def output_paths():
    """``configs/analysis.yaml → outputs`` (the settings loader has no side effects)."""
    from src.analysis.settings import load_analysis_settings
    return load_analysis_settings().outputs


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    if "model" in df.columns:
        df["model"] = df["model"].astype(str).replace({"naive (baseline)": NAIVE})
    return df


def _split_key(df: pd.DataFrame) -> pd.DataFrame:
    """``holdout_vs_walk_forward`` keys rows as model/target/horizon; split them into columns."""
    if "model" in df.columns and "target" not in df.columns:
        parts = df["model"].astype(str).str.split("/", expand=True)
        df = df.assign(model=parts[0].replace({"naive (baseline)": NAIVE}), target=parts[1], horizon=parts[2].astype(int))
    return df


def _label(model: str) -> str:
    if model == NAIVE:
        return "Naive (baseline)"
    if model == "buy_and_hold":
        return "Buy-and-hold"
    return model_label(model)


def _rows(n: int) -> str:
    return f"{n} strategy" if n == 1 else f"{n} strategies"


def _table_view(name: str, df: pd.DataFrame) -> dict[str, Any]:
    df = df.sort_values(["target", "horizon", "model"], kind="stable")
    keys = [f"{m}/{t}/{h}" for m, t, h in zip(df["model"], df["target"], df["horizon"])]
    cols = [c for c in TABLE_COLUMNS[name] if c in df.columns]
    frame = pd.DataFrame({"Model": [_label(m) for m in df["model"]],
                          "Target": [TARGET_LABELS.get(t, t) for t in df["target"]],
                          "h": df["horizon"].astype(int).to_numpy()}, index=keys)
    formatters: dict[str, Any] = {"h": fmt.count}
    for c in cols:
        label, f_ = COLUMN_FORMATS[c]
        frame[label] = df[c].to_numpy()
        formatters[label] = f_
    frame.index.name = "Row"
    t = table(frame, cols=formatters, signed_cols=[c for c in frame.columns if c in SIGNED],
              muted=[k for k in keys if k.startswith((f"{NAIVE}/", "buy_and_hold/"))])
    for row, key in zip(t["rows"], keys):
        row["label"] = key.split("/")[0]
        model = key.split("/")[0]
        row["entity"] = "naive (baseline)" if model == NAIVE else model
    t["columns"] = [c for c in t["columns"] if c["key"] != "Model"]
    for row, m in zip(t["rows"], df["model"]):
        row["label"] = _label(m)
        row["cells"].pop("Model", None)
    t["index_label"] = "Model"
    return {"key": name, "title": TABLE_TITLES[name], "table": t}


# ----------------------------------------------------------------------------- verdicts

def _verdict(key: str, title: str, yes: bool | None, text: str, detail: str) -> dict[str, Any]:
    return {"key": key, "title": title, "answer": None if yes is None else ("Yes" if yes else "No"),
            "tone": None if yes is None else ("pos" if yes else "neg"), "text": text, "detail": detail}


def verdicts(acc: pd.DataFrame | None, bt: pd.DataFrame | None, dev: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """The four questions of the report's conclusion, answered from the saved holdout tables."""
    out: list[dict[str, Any]] = []
    if acc is not None:
        for target, title in (("price", "Beat naive on price error?"), ("log_return", "Beat naive on log-return error?")):
            rows, beaten, total = [], 0, 0
            for h, grp in acc[acc["target"] == target].groupby("horizon"):
                naive = grp.loc[grp["model"] == NAIVE, "rmse"]
                models = grp[grp["model"] != NAIVE].dropna(subset=["rmse"])
                if naive.empty or models.empty:
                    continue
                best = models.loc[models["rmse"].idxmin()]
                ratio = float(best["rmse"]) / float(naive.iloc[0])
                beaten += int((models["rmse"] < float(naive.iloc[0])).sum())
                total += len(models)
                rows.append(f"h = {int(h)}: best {_label(best['model'])} at {fmt.fixed(3)(ratio)} × naive RMSE")
            yes = beaten > 0
            text = (f"{beaten} of {total} model rows have a lower RMSE than the naive baseline."
                    if total else "No rows to compare.")
            out.append(_verdict(f"{target}_error", title, yes if total else None, text, "; ".join(rows)))
        lr = acc[(acc["target"] == "log_return") & (acc["model"] != NAIVE)].dropna(subset=["dir_acc"])
        if not lr.empty:
            best = lr.loc[lr["dir_acc"].idxmax()]
            yes = float(best["dir_acc"]) > 0.5
            out.append(_verdict("direction", "Call the direction better than a coin flip?", yes,
                                f"Best directional accuracy {fmt.pct(best['dir_acc'])} "
                                f"({_label(best['model'])}, h = {int(best['horizon'])}); 50% is a coin flip.",
                                f"{int((lr['dir_acc'] > 0.5).sum())} of {len(lr)} log-return rows are above 50%."))
    if bt is not None:
        m = bt[bt["model"] != NAIVE].dropna(subset=["total_return_net", "buy_hold_total_return_net"])
        if not m.empty:
            above = m[m["total_return_net"] > m["buy_hold_total_return_net"] + 1e-12]
            profit = above[above["total_return_net"] > 0]
            dev_net = {} if dev is None else {(r.model, r.target, int(r.horizon)): r.total_return
                                               for r in dev.itertuples() if r.model != "buy_and_hold"}
            consistent = [r for r in profit.itertuples()
                          if dev_net.get((r.model, r.target, int(r.horizon)), float("nan")) > 0]
            parts = [f"{_rows(len(above))} of {len(m)} lose less than (or beat) buy-and-hold net of costs",
                     f"{len(profit)} of those also end with a positive net return"]
            for r in profit.itertuples():
                wf = dev_net.get((r.model, r.target, int(r.horizon)))
                parts.append(f"{_label(r.model)} on {TARGET_LABELS.get(r.target, r.target).lower()}, h = {int(r.horizon)}: "
                             f"holdout net {fmt.signed_pct(r.total_return_net)} vs buy-and-hold "
                             f"{fmt.signed_pct(r.buy_hold_total_return_net)}; walk-forward net "
                             f"{fmt.signed_pct(wf) if wf is not None else 'n/a'}")
            out.append(_verdict(
                "trading", "Beat buy-and-hold after costs, consistently?", len(consistent) > 0,
                f"{_rows(len(consistent))} make money on the holdout, beat buy-and-hold after costs and also made money "
                "in walk-forward.",
                "; ".join(parts) + "."))
    return out


# ----------------------------------------------------------------------------- provenance and equity

def provenance(out) -> dict[str, Any] | None:
    active = out.manifests / "ACTIVE"
    if not active.is_file():
        return None
    fp12 = active.read_text().strip()
    manifest_path = out.manifests / f"manifest-{fp12}.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    runs_log = out.holdout / "runs.jsonl"
    entries = [json.loads(line) for line in runs_log.read_text().splitlines() if line.strip()] if runs_log.is_file() else []
    completed = [e for e in entries if e.get("status") == "completed"]
    mine = [e for e in completed if str(e.get("fingerprint", "")).startswith(fp12)]
    run = mine[-1] if mine else None
    return {"fingerprint": fp12, "fingerprint_full": manifest.get("fingerprint"),
            "created_at": manifest.get("created_at"), "code_version": manifest.get("code_version"),
            "run_id": run.get("run_id") if run else None,
            "holdout_start": run.get("holdout_start") if run else None,
            "holdout_end": run.get("holdout_end") if run else None,
            "forced": bool(run.get("forced")) if run else None,
            "completed_runs": len(completed), "runs_for_manifest": len(mine),
            "results_dir": run.get("results_dir") if run else None}


def equity_overlays(out, prov: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    """Net equity of every model at horizon 1 plus buy-and-hold, from the saved holdout ledgers."""
    if not prov or not prov.get("results_dir"):
        return {}
    folder = out.holdout / prov["results_dir"] / "backtest"
    overlays: dict[str, list[dict[str, Any]]] = {}
    for target in EQUITY_TARGETS:
        lines, bh = [], None
        for path in sorted(folder.glob(f"*_{target}_1.csv")):
            model = path.name[: -len(f"_{target}_1.csv")]
            led = pd.read_csv(path, parse_dates=["date"]).set_index("date")
            key = "naive (baseline)" if model == NAIVE else model
            lines.append(series(key, _label(model), led["equity_net"], color_key=key))
            if bh is None:
                bh = series("buy_and_hold", "Buy-and-hold", led["bh_equity_net"], color_key="buy_and_hold")
        if lines:
            order = {k: i for i, k in enumerate(("garch", "kalman", "rnn", "lstm", "naive (baseline)"))}
            lines.sort(key=lambda s: order.get(s["key"], 99))
            overlays[target] = lines + ([bh] if bh else [])
    return overlays


def findings_view(out=None) -> dict[str, Any]:
    """FindingsView: verdicts, holdout equity, tables and provenance (spec 014)."""
    out = out or output_paths()
    frames = {name: _read_csv(out.tables / file) for name, file in TABLES.items()}
    if frames["holdout_vs_wf"] is not None:
        frames["holdout_vs_wf"] = _split_key(frames["holdout_vs_wf"])
    missing = [TABLES[n] for n, f in frames.items() if f is None]
    prov = provenance(out)
    holdout_available = prov is not None and prov.get("run_id") is not None and frames["holdout_accuracy"] is not None
    tables = [_table_view(n, f) for n, f in frames.items() if f is not None and {"model", "target", "horizon"} <= set(f.columns)]
    kpis = []
    if prov and prov.get("run_id"):
        kpis = [
            {"key": "period", "label": "Holdout period", "value": cell(f"{prov['holdout_start']} → {prov['holdout_end']}", str),
             "delta": None, "help": "Never seen while choosing models or settings."},
            {"key": "manifest", "label": "Frozen manifest", "value": cell(prov["fingerprint"], str), "delta": None,
             "help": "SHA-256 of every setting, fixed before the holdout was read."},
            {"key": "runs", "label": "Holdout runs", "value": cell(prov["runs_for_manifest"], fmt.count), "delta": None,
             "help": "Completed holdout runs for this manifest (forced reruns are logged)."},
        ]
    return {
        "available": holdout_available,
        "asset": "BTC-USD",
        "provenance": None if prov is None else {k: clean(v) for k, v in prov.items()},
        "kpis": kpis,
        "verdicts": (verdicts(frames["holdout_accuracy"], frames["holdout_backtest"], frames["dev_backtest"])
                     if holdout_available else []),
        "equity": equity_overlays(out, prov) if holdout_available else {},
        "tables": tables,
        "missing": missing,
    }
