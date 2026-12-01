"""CSV/JSON exports of a backtest (spec 007 FR-017, contracts/backtest_api.md)."""

from __future__ import annotations

import json
import math

import pandas as pd

from src.strategy.results import BacktestResult

__all__ = ["ledger_csv", "summary_json"]


def ledger_csv(result: BacktestResult) -> str:
    """The daily ledger with a leading ISO ``date`` column, at full float precision."""
    frame = result.ledger.reset_index()
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    return frame.to_csv(index=False, float_format="%.17g")


def _clean(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def summary_json(result: BacktestResult) -> str:
    """``{"description": {...}, "summary": {measure: {column: value}}}`` with NaN written as null."""
    summary: dict[str, dict[str, float | None]] = {
        str(measure): {str(col): _clean(result.summary.loc[measure, col]) for col in result.summary.columns}
        for measure in result.summary.index
    }
    return json.dumps({"description": result.description.to_dict(), "summary": summary}, indent=2,
                      allow_nan=False)


def summary_from_json(text: str) -> pd.DataFrame:
    """Rebuild the summary frame from :func:`summary_json` output (round-trip helper)."""
    data = json.loads(text)["summary"]
    frame = pd.DataFrame(data).T.astype("float64")
    frame.index.name = "measure"
    return frame
