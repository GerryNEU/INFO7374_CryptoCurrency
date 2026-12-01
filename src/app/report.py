"""Report block and exports for the forecast UI (spec 006, research R11-R12).

Minimal version for user story 1; the full report and the CSV/JSON exports follow in user story 2.
"""

from __future__ import annotations

from typing import Any


def build_report(req, quality, scored, forward, *, settings=None) -> dict[str, Any]:
    return {"asset": req.ticker, "model": req.model, "target": req.target, "horizon": req.horizon,
            "scheme": req.scheme, "evaluation_mode": "development"}
