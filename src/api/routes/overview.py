"""Spec 013 routes: /api/overview (contracts/http_api.md Overview, FR-000)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from src.api.main import core, require_dev
from src.app.overview import coin_overview

router = APIRouter(tags=["overview"])


@router.get("/overview", dependencies=[Depends(require_dev)])
def overview(state=Depends(core)) -> dict[str, Any]:
    """One card per in-scope coin; a coin that fails carries its own error (still 200)."""
    return coin_overview(state.settings, load=state.load_data)
