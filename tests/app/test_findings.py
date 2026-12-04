"""Findings view (spec 014 FR-002–FR-004): verdicts from saved tables only, server-formatted cells."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from src.app import findings
from src.app import formatting as f


@dataclass
class Out:
    tables: Path
    manifests: Path
    holdout: Path


FP = "abcdef123456" + "0" * 52


def write_outputs(root: Path, *, kalman_price_10_wf: float = -0.66) -> Out:
    out = Out(root / "tables", root / "manifests", root / "holdout")
    for p in (out.tables, out.manifests, out.holdout / "abcdef123456/run-001/backtest"):
        p.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame([
        ("garch", "price", 1, 183, 1516.0, 1051.0, 1.49, 0.475),
        ("kalman", "price", 1, 183, 1512.0, 1043.0, 1.47, 0.519),
        ("naive", "price", 1, 183, 1509.0, 1043.0, 1.47, None),
        ("garch", "log_return", 1, 183, 0.02117, 0.0148, None, 0.475),
        ("kalman", "log_return", 1, 183, 0.02112, 0.0147, None, 0.486),
        ("naive", "log_return", 1, 183, 0.02816, 0.0214, None, 0.464),
    ], columns=["model", "target", "horizon", "n_scored", "rmse", "mae", "mape", "dir_acc"])
    acc.to_csv(out.tables / "holdout_forecast_metrics.csv")
    bt = pd.DataFrame([
        ("garch", "log_return", 1, -0.167, -0.165, -0.71, -0.70, 0.32, 0.002, -0.167, -0.71, 183),
        ("kalman", "price", 10, 0.067, 0.089, 1.05, 1.37, 0.07, 0.02, -0.225, -1.03, 192),
        ("naive", "log_return", 5, 0.023, 0.063, 0.34, 0.80, 0.16, 0.04, -0.192, -0.84, 187),
    ], columns=["model", "target", "horizon", "total_return_net", "total_return_gross", "sharpe_net", "sharpe_gross",
                "max_drawdown_net", "total_cost", "buy_hold_total_return_net", "buy_hold_sharpe_net", "n_days"])
    bt.to_csv(out.tables / "holdout_backtest.csv")
    pd.DataFrame([("garch/log_return/1", 2700, 183, 0.0325, 0.0212, 0.0214, 0.0148, 0.505, 0.475)],
                 columns=["model", "n_scored_wf", "n_scored_holdout", "rmse_wf", "rmse_holdout", "mae_wf", "mae_holdout",
                          "dir_acc_wf", "dir_acc_holdout"]).to_csv(out.tables / "holdout_vs_walk_forward.csv", index=False)
    pd.DataFrame([("garch", "price", 1, 2700, 1422.1, 866.3, 2.15, 0.505, 1.0015, 1.002),
                  ("naive (baseline)", "price", 1, 2700, 1420.0, 864.4, 2.14, None, 1.0, 1.0)],
                 columns=["model", "target", "horizon", "n_scored", "rmse", "mae", "mape", "dir_acc", "rmse_ratio", "mae_ratio"]
                 ).to_csv(out.tables / "dev_forecast_leaderboard.csv")
    pd.DataFrame([("kalman", "price", 10, kalman_price_10_wf, -0.2, 0.6, -0.3, 0.9, 0.49, 2700),
                  ("buy_and_hold", "price", 1, 0.494, 0.05, 0.6, 0.4, 0.7, 0.52, 2700)],
                 columns=["model", "target", "horizon", "total_return", "annual_return", "annual_vol", "sharpe",
                          "max_drawdown", "hit_rate", "n_days"]).to_csv(out.tables / "dev_backtest_net.csv")
    (out.manifests / "ACTIVE").write_text("abcdef123456\n")
    (out.manifests / "manifest-abcdef123456.json").write_text(json.dumps(
        {"fingerprint": FP, "created_at": "2026-12-01T23:26:10+00:00", "code_version": "abc"}))
    (out.holdout / "runs.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"fingerprint": FP, "status": "started", "run_id": "abcdef123456/run-001"},
        {"fingerprint": FP, "status": "completed", "run_id": "abcdef123456/run-001", "forced": False,
         "holdout_start": "2026-06-01", "holdout_end": "2026-11-30", "results_dir": "abcdef123456/run-001"},
    ]) + "\n")
    days = pd.date_range("2026-06-01", periods=3)
    for model in ("garch", "kalman", "naive"):
        for target in ("log_return", "price"):
            pd.DataFrame({"date": days, "equity_net": [0.999, 0.98, 0.97], "bh_equity_net": [0.999, 0.95, 0.9]}).to_csv(
                out.holdout / f"abcdef123456/run-001/backtest/{model}_{target}_1.csv", index=False)
    return out


@pytest.fixture
def out(tmp_path) -> Out:
    return write_outputs(tmp_path)


def by_key(view):
    return {v["key"]: v for v in view["verdicts"]}


def test_verdicts_follow_from_the_tables(out):
    v = by_key(findings.findings_view(out))
    assert v["price_error"]["answer"] == "No" and v["price_error"]["text"].startswith("0 of 2 model rows")
    assert "best Kalman Filter at " + f.fixed(3)(1512.0 / 1509.0) in v["price_error"]["detail"]
    assert v["log_return_error"]["answer"] == "Yes" and v["log_return_error"]["text"].startswith("2 of 2")
    assert v["direction"]["answer"] == "No" and f.pct(0.486) in v["direction"]["text"]
    # Kalman price h=10 beat buy-and-hold on the holdout but lost in walk-forward: not consistent.
    assert v["trading"]["answer"] == "No"
    assert "walk-forward net " + f.signed_pct(-0.66) in v["trading"]["detail"]


def test_a_strategy_that_also_made_money_in_walk_forward_counts(tmp_path):
    out = write_outputs(tmp_path, kalman_price_10_wf=0.4)
    assert by_key(findings.findings_view(out))["trading"]["answer"] == "Yes"


def test_cells_are_formatted_csv_values(out):
    view = findings.findings_view(out)
    t = {x["key"]: x["table"] for x in view["tables"]}
    acc = {r["key"]: r for r in t["holdout_accuracy"]["rows"]}
    assert acc["kalman/price/1"]["cells"]["RMSE"]["text"] == f.num(1512.0, 4)
    assert acc["kalman/log_return/1"]["cells"]["Directional accuracy"]["text"] == f.pct(0.486)
    assert acc["naive/price/1"]["muted"] and acc["naive/price/1"]["label"] == "Naive (baseline)"
    bt = {r["key"]: r for r in t["holdout_backtest"]["rows"]}
    assert bt["kalman/price/10"]["cells"]["Net return"] == {"value": 0.067, "text": f.signed_pct(0.067), "tone": "pos"}
    dev = {r["key"]: r for r in t["dev_backtest"]["rows"]}
    assert dev["buy_and_hold/price/1"]["label"] == "Buy-and-hold" and dev["buy_and_hold/price/1"]["muted"]
    assert t["holdout_vs_wf"]["rows"][0]["key"] == "garch/log_return/1"
    json.dumps(view, allow_nan=False)


def test_provenance_and_equity(out):
    view = findings.findings_view(out)
    p = view["provenance"]
    assert (p["fingerprint"], p["run_id"], p["holdout_start"], p["holdout_end"]) == (
        "abcdef123456", "abcdef123456/run-001", "2026-06-01", "2026-11-30")
    assert p["runs_for_manifest"] == 1 and p["forced"] is False
    assert [k["value"]["text"] for k in view["kpis"]][:2] == ["2026-06-01 → 2026-11-30", "abcdef123456"]
    keys = [s["key"] for s in view["equity"]["log_return"]]
    assert keys == ["garch", "kalman", "naive (baseline)", "buy_and_hold"]


def test_missing_table_is_reported_not_fatal(out):
    (out.tables / "holdout_backtest.csv").unlink()
    view = findings.findings_view(out)
    assert view["missing"] == ["holdout_backtest.csv"]
    assert "trading" not in by_key(view) and view["available"]


def test_without_a_holdout_run_only_development_results_show(out):
    (out.holdout / "runs.jsonl").write_text("")
    view = findings.findings_view(out)
    assert view["available"] is False and view["verdicts"] == [] and view["equity"] == {}
    assert {t["key"] for t in view["tables"]} >= {"dev_accuracy", "dev_backtest"}


def test_never_loads_market_data(out, monkeypatch):
    import src.data.loader as loader

    def boom(*a, **k):
        raise AssertionError("findings must not load data")

    monkeypatch.setattr(loader, "load_series", boom)
    findings.findings_view(out)


def test_reads_the_committed_report_outputs():
    root = Path(__file__).resolve().parents[2] / "reports"
    view = findings.findings_view(Out(root / "tables", root / "manifests", root / "holdout"))
    json.dumps(view, allow_nan=False)
    assert view["missing"] == [] and view["available"]
    assert {v["key"] for v in view["verdicts"]} == {"price_error", "log_return_error", "direction", "trading",
                                                     "random_walk", "intervals"}


def write_significance(out: Out, *, zero_significant: bool = False, garch_calibrated: bool = True) -> None:
    rows = [("garch", "log_return", 1, "naive", 183, 0.0212, 0.0282, 0.752, -3.6, 0.0002, True),
            ("garch", "log_return", 1, "zero", 183, 0.0212, 0.0211, 1.004, 1.1, 0.87 if not zero_significant else 0.01,
             zero_significant),
            ("kalman", "log_return", 1, "zero", 183, 0.0211, 0.0211, 1.002, 0.9, 0.83, False)]
    pd.DataFrame(rows, columns=["model", "target", "horizon", "benchmark", "n", "rmse_model", "rmse_benchmark",
                                "rmse_ratio", "dm_stat", "p_value", "significant"]).to_csv(out.tables / "holdout_dm.csv")
    pd.DataFrame([("garch", "log_return", 1, 0.95, 183, 0.956, 4, 4, 0.10, 0.16, 0.69 if garch_calibrated else 0.001,
                   garch_calibrated)],
                 columns=["model", "target", "horizon", "level", "n", "coverage", "n_below", "n_above", "mean_width",
                          "kupiec_lr", "p_value", "calibrated"]).to_csv(out.tables / "holdout_coverage.csv")


def test_significance_verdicts(out):
    assert "random_walk" not in by_key(findings.findings_view(out))        # optional tables absent: no verdict
    assert findings.findings_view(out)["missing"] == []
    write_significance(out)
    view = findings.findings_view(out)
    v = by_key(view)
    assert v["random_walk"]["answer"] == "No" and v["random_walk"]["text"].startswith("0 of 2 log-return models")
    assert "Kalman Filter, h = 1, at 1.002" in v["random_walk"]["detail"]
    assert v["intervals"]["answer"] == "Yes" and f.pct(0.956) in v["intervals"]["detail"]
    t = {x["key"]: x["table"] for x in view["tables"]}
    rows = {r["key"]: r for r in t["holdout_dm"]["rows"]}
    assert rows["garch/log_return/1/zero"]["cells"]["Significant (5%)"]["text"] == "no"
    assert any(c["label"] == "RMSE / benchmark" for c in t["holdout_dm"]["columns"])
    write_significance(out, zero_significant=True, garch_calibrated=False)
    v = by_key(findings.findings_view(out))
    assert v["random_walk"]["answer"] == "Yes" and v["intervals"]["answer"] == "No"
