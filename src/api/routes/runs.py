"""Spec 013 routes: /api/runs and their exports (contracts/http_api.md Runs)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from src.api.jobs import JobConflict
from src.api.main import ApiError, core, jobs, require_dev
from src.api.schemas import Accepted, ErrorEnvelope, RunRequestIn, request_dict
from src.api.state import run_id
from src.app import report, service, views

router = APIRouter(tags=["runs"])

CONFLICT = {409: {"model": ErrorEnvelope, "description": "A run or comparison is already in progress."}}


def conflict(exc: JobConflict) -> ApiError:
    return ApiError(409, "input", "A run or comparison is already in progress: wait for it or stop it.",
                    extra={"active_job": exc.active.snapshot()})


def stored_run(state, rid: str):
    result = state.runs.get(rid)
    if result is None:
        raise ApiError(404, "input", f"No finished run with id {rid} (the server may have restarted).")
    return result


@router.post("/runs", response_model=Accepted, status_code=202, dependencies=[Depends(require_dev)],
             responses={200: {"model": Accepted, "description": "The result already exists: no refit."}, **CONFLICT})
def start_run(body: RunRequestIn, state=Depends(core), manager=Depends(jobs)):
    req = body.to_request()
    issues = service.validate_request(req, settings=state.settings)
    if issues:
        raise ApiError.from_issues(issues)
    rid = run_id(req)
    if rid in state.runs:                                     # FR-007: identical request, no refit
        return JSONResponse({"result_id": rid, "job": None}, status_code=200)
    active = manager.active()
    if active is not None and active.result_id == rid:       # the same run is already going
        return JSONResponse({"result_id": rid, "job": active.snapshot()}, status_code=202)
    try:
        job = manager.submit_run(req)
    except JobConflict as exc:
        raise conflict(exc) from None
    return JSONResponse({"result_id": rid, "job": job.snapshot()}, status_code=202)


def _exports(rid: str, view: dict[str, Any]) -> dict[str, Any]:
    view["exports"] = {**view["exports"], "csv": f"/runs/{rid}/forecasts.csv", "json": f"/runs/{rid}/report.json"}
    return view


@router.get("/runs/{rid}", dependencies=[Depends(require_dev)])
def get_run(rid: str, state=Depends(core)) -> dict[str, Any]:
    result = stored_run(state, rid)
    return {"run_id": rid, "request": request_dict(result.request), "kind": result.kind,
            "view": _exports(rid, views.run_view(result))}


def attachment(content: bytes | str, filename: str, media_type: str) -> Response:
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/runs/{rid}/forecasts.csv", dependencies=[Depends(require_dev)], response_class=Response)
def forecasts_csv(rid: str, state=Depends(core)):
    result = stored_run(state, rid)
    return attachment(report.forecasts_csv(result), f"{views.export_stem(result.request)}.csv", "text/csv")


@router.get("/runs/{rid}/report.json", dependencies=[Depends(require_dev)], response_class=Response)
def report_json(rid: str, state=Depends(core)):
    result = stored_run(state, rid)
    return attachment(report.report_json(result), f"{views.export_stem(result.request)}.json", "application/json")
