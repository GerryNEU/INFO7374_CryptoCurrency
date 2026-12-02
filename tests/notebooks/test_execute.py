"""Execute the three notebooks end to end, offline (spec 009 T047; FR-023; research R9).

Marked ``slow``. A temporary config uses the ``quick`` profile (outputs under ``tmp_path``), its
cache is pre-seeded through the public loader with synthetic data, and the kernel runs with an
unroutable proxy so an accidental download fails loudly. The cache files must be unchanged after
execution, proving the kernel never fetched.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import nbformat
import pytest

from tests.analysis._helpers import FIXED_TODAY, btc_fetcher, set_mode, synthetic_btc
from tests.conftest import CONFIG_ENV, TmpConfig

nbclient = pytest.importorskip("nbclient")

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.slow

MINI_TEMPLATE = """# Quick report

<!-- table:eda_summary -->

![price](../reports/figures/eda_price.png)

<!-- table:dev_forecast_leaderboard -->

<!-- holdout:meta -->

<!-- table:holdout_vs_walk_forward -->

![holdout](../reports/figures/holdout_vs_wf_rmse.png)
"""


def _snapshot(cache_dir: Path) -> dict[str, tuple[float, bytes]]:
    return {p.name: (p.stat().st_mtime, p.read_bytes()) for p in sorted(cache_dir.glob("*"))}


def _execute(name: str, params: str, tmp_path: Path) -> nbformat.NotebookNode:
    nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    first = next(c for c in nb.cells if c.cell_type == "code")
    first.source = params
    client = nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                     resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, tmp_path / name)            # kept for debugging a failure
    return nb


def _has_image(nb: nbformat.NotebookNode) -> bool:
    return any("image/png" in out.get("data", {})
               for c in nb.cells if c.cell_type == "code" for out in c.get("outputs", []))


def _repo_outputs() -> dict[str, float]:
    return {str(p): p.stat().st_mtime for p in (ROOT / "reports").rglob("*") if p.is_file()}


def test_notebooks_execute_offline(tmp_path, monkeypatch):
    repo_before = _repo_outputs()
    cfg = TmpConfig(tmp_path / "run")
    monkeypatch.setenv(CONFIG_ENV, str(cfg.dir))
    template = tmp_path / "mini_template.md"
    template.write_text(MINI_TEMPLATE)
    content = cfg.read("analysis.yaml")
    content["outputs"]["report_template"] = str(template)
    cfg.write("analysis.yaml", content)

    from src.data.loader import load_series

    fetcher = btc_fetcher(synthetic_btc(start="2022-06-01", end=FIXED_TODAY))
    load_series("BTC-USD", date(2023, 1, 1), date(2026, 5, 31), fetcher=fetcher)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    before = _snapshot(cfg.cache_dir)

    nb1 = _execute("01_btc_eda.ipynb", 'PROFILE = "quick"', tmp_path)
    nb2 = _execute("02_model_comparison.ipynb", 'PROFILE = "quick"\nRUN_GRID = True', tmp_path)
    assert _snapshot(cfg.cache_dir) == before
    assert _has_image(nb1) and _has_image(nb2)

    # holdout: switch mode, extend the cache to the injected "today" through the loader
    set_mode(cfg, "final_eval")
    monkeypatch.delenv("HTTP_PROXY")
    monkeypatch.delenv("HTTPS_PROXY")
    load_series("BTC-USD", date(2023, 1, 1), date(2026, 9, 30), fetcher=fetcher)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    before = _snapshot(cfg.cache_dir)
    params3 = 'PROFILE = "quick"\nFORCE = False\nTODAY = __import__("datetime").date(2026, 10, 1)'
    _execute("03_holdout_evaluation.ipynb", params3, tmp_path)
    assert _snapshot(cfg.cache_dir) == before

    out = cfg.root / "data" / "processed" / "quick"
    for rel in ("reports/tables/eda_summary.md", "reports/tables/dev_forecast_leaderboard.md",
                "reports/dev/grid.json", "reports/manifests/ACTIVE", "reports/holdout/runs.jsonl",
                "reports/tables/holdout_vs_walk_forward.md", "reports/figures/holdout_vs_wf_rmse.png",
                "docs/final_report.md"):
        assert (out / rel).is_file(), rel
    report = (out / "docs" / "final_report.md").read_text()
    assert "Frozen manifest" in report and "<!--" not in report
    # the repository's tracked outputs were neither created nor modified
    assert _repo_outputs() == repo_before
