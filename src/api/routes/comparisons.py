"""Spec 013 routes: /api/comparisons (contracts/http_api.md Comparisons; FR-016, FR-017, FR-018)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, Response

from src.api.jobs import JobConflict
from src.api.main import ApiError, core, jobs, require_dev
from src.api.routes.runs import CONFLICT, attachment, conflict
from src.api.schemas import Accepted, ComparisonIn, knobs_dict, knobs_query, request_dict
from src.api.state import comparison_id
from src.app import backtesting, views
from src.app.backtesting import BacktestKnobs, validate_knobs
from src.app.errors import UserFacingError

router = APIRouter(tags=["comparisons"])


@router.post("/comparisons/estimate")
def estimate(body: ComparisonIn, state=Depends(core)) -> dict[str, Any]:
    """Fits, reused runs and slow models before running; offline (no download)."""
    return views.compare_estimate_view(body.to_request(), state.settings, state.runs_by_request())


@router.post("/comparisons", response_model=Accepted, status_code=202, dependencies=[Depends(require_dev)],
             responses={200: {"model": Accepted, "description": "The comparison already exists."}, **CONFLICT})
def start_comparison(body: ComparisonIn, state=Depends(core), manager=Depends(jobs)):
    creq = body.to_request()
    issues = backtesting.validate_comparison(creq, settings=state.settings)
    if issues:
        raise ApiError.from_issues(issues)
    cid = comparison_id(creq)
    if cid in state.comparisons:
        return JSONResponse({"result_id": cid, "job": None}, status_code=200)
    active = manager.active()
    if active is not None and active.result_id == cid:
        return JSONResponse({"result_id": cid, "job": active.snapshot()}, status_code=202)
    try:
        job = manager.submit_comparison(creq)
    except JobConflict as exc:
        raise conflict(exc) from None
    return JSONResponse({"result_id": cid, "job": job.snapshot()}, status_code=202)


def _leaderboard(state, cid: str, knobs: BacktestKnobs):
    run = state.comparisons.get(cid)
    if run is None:
        raise ApiError(404, "input", f"No finished comparison with id {cid} (the server may have restarted).")
    issues = validate_knobs(knobs, settings=state.settings)
    if issues:
        raise ApiError.from_issues(issues)
    key = (cid, knobs)
    cached = state.leaderboards.get(key)
    if cached is None:
        prices, _ = state.load_data(run.request.ticker, run.request.start, run.request.end)
        try:
            cached = (backtesting.leaderboard(run, prices, knobs), prices)
        except UserFacingError as err:
            cached = err
        state.leaderboards.put(key, cached)
    if isinstance(cached, UserFacingError):
        raise ApiError.from_user_error(cached, status=422)
    return run, cached[0], cached[1]


@router.get("/comparisons/{cid}/leaderboard", dependencies=[Depends(require_dev)])
def get_leaderboard(cid: str, basis: Literal["net", "gross"] = Query("net"),
                    knobs: BacktestKnobs = Depends(knobs_query), state=Depends(core)) -> dict[str, Any]:
    """``basis`` only selects the view of the cached leaderboard: switching never recomputes."""
    run, lb, prices = _leaderboard(state, cid, knobs)
    view = views.leaderboard_view(run, lb, prices, basis)
    q = knobs_dict(knobs)
    view["exports"] |= {"csv": f"/comparisons/{cid}/leaderboard.csv", "json": f"/comparisons/{cid}/comparison.json",
                        "query": q}
    return {"comparison_id": cid, "request": request_dict(run.request), "knobs": q, "view": view}


@router.get("/comparisons/{cid}/leaderboard.csv", dependencies=[Depends(require_dev)], response_class=Response)
def leaderboard_csv(cid: str, knobs: BacktestKnobs = Depends(knobs_query), state=Depends(core)):
    _, lb, _ = _leaderboard(state, cid, knobs)
    stem = f"{lb.request.ticker}_compare_{lb.request.target}_h{lb.request.horizon}_{lb.request.scheme}".replace("=", "")
    return attachment(backtesting.leaderboard_csv(lb), f"{stem}.csv", "text/csv")


@router.get("/comparisons/{cid}/comparison.json", dependencies=[Depends(require_dev)], response_class=Response)
def comparison_json(cid: str, knobs: BacktestKnobs = Depends(knobs_query), state=Depends(core)):
    _, lb, _ = _leaderboard(state, cid, knobs)
    stem = f"{lb.request.ticker}_compare_{lb.request.target}_h{lb.request.horizon}_{lb.request.scheme}".replace("=", "")
    return attachment(backtesting.comparison_json(lb), f"{stem}.json", "application/json")
