"""Notebooks hold no logic (spec 009 T046; FR-006; constitution VI; contracts/notebooks.md).

Fast, offline: parses each notebook's code cells with ``ast`` — never executes them.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ["01_btc_eda.ipynb", "02_model_comparison.ipynb", "03_holdout_evaluation.ipynb"]
PARAMETERS = {
    "01_btc_eda.ipynb": {"PROFILE"},
    "02_model_comparison.ipynb": {"PROFILE", "RUN_GRID"},
    "03_holdout_evaluation.ipynb": {"PROFILE", "FORCE", "TODAY"},
}
ALLOWED_IMPORTS = ("src", "pandas", "matplotlib.pyplot", "IPython.display")
ALLOWED_TABLES = {
    "eda_summary", "eda_stationarity", "eda_ljung_box", "eda_arch_lm",
    "dev_forecast_leaderboard", "dev_backtest_net", "dev_backtest_gross", "dev_failures",
    "dev_garch_params", "dev_garch_diagnostics", "dev_kalman_diagnostics",
    "holdout_forecast_metrics", "holdout_vs_walk_forward", "holdout_backtest",
}
ALLOWED_FIGURES = re.compile(
    r"^(eda_(price|returns|hist_qq|acf_returns|acf_sq_returns|rolling_vol)"
    r"|dev_(forecast|equity)_\{[^}]+\}_\{[^}]+\}_h1"
    r"|holdout_(forecast|equity)_\{[^}]+\}_\{[^}]+\}_h1"
    r"|holdout_vs_wf_rmse)$")


def code_cells(name: str) -> list[str]:
    nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    return [c.source for c in nb.cells if c.cell_type == "code"]


def test_notebooks_exist_in_run_order():
    found = sorted(p.name for p in (ROOT / "notebooks").glob("*.ipynb"))
    assert found == NOTEBOOKS


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_first_cell_only_assigns_parameters(name):
    tree = ast.parse(code_cells(name)[0])
    targets = set()
    for node in tree.body:
        assert isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant), ast.dump(node)
        targets |= {t.id for t in node.targets}
    assert targets == PARAMETERS[name]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_logic_in_code_cells(name):
    for src in code_cells(name):
        for node in ast.walk(ast.parse(src)):
            assert not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                         ast.Lambda)), f"{name}: logic in notebook cell:\n{src}"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_imports_are_allowed(name):
    for src in code_cells(name):
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            else:
                continue
            for mod in mods:
                assert any(mod == ok or mod.startswith(ok + ".") for ok in ALLOWED_IMPORTS), (name, mod)


def _saved_names(name: str) -> list[tuple[str, str]]:
    out = []
    for src in code_cells(name):
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("save_table", "save_figure")):
                arg = node.args[1]
                if isinstance(arg, ast.Constant):
                    out.append((node.func.id, arg.value))
                elif isinstance(arg, ast.JoinedStr):
                    text = "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}"
                                   for v in arg.values)
                    out.append((node.func.id, text))
                else:
                    raise AssertionError(f"{name}: artifact name must be a literal or f-string")
    return out


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_artifact_names_are_in_the_contract(name):
    names = _saved_names(name)
    assert names
    for kind, n in names:
        if kind == "save_table":
            assert n in ALLOWED_TABLES, (name, n)
        else:
            assert ALLOWED_FIGURES.match(n), (name, n)
