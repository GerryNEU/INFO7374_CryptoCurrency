"""FastAPI app factory (spec 013, contracts/http_api.md).

A thin adapter: each route validates the wire shape, calls one service / backtesting / views /
overview function and returns its result. Errors share one envelope
``{"error": {step, message, hint, issues}}``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.app import service
from src.app.errors import UserFacingError
from src.app.service import ValidationIssue
from src.app.settings import AppSettings, load_app_settings

log = logging.getLogger(__name__)
API_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATIC = ROOT / "web" / "dist"

# UserFacingError.step → HTTP status for errors raised inside a request.
STEP_STATUS = {"input": 422, "backtest": 422, "data": 502, "fit": 500, "forecast": 500, "config": 500}


class ApiError(Exception):
    """An error with an HTTP status and the envelope fields."""

    def __init__(self, status: int, step: str, message: str, *, hint: str | None = None,
                 issues: list[ValidationIssue] | None = None, extra: dict[str, Any] | None = None):
        super().__init__(message)
        self.status, self.step, self.message, self.hint = status, step, message, hint
        self.issues = issues or []
        self.extra = extra or {}

    @classmethod
    def from_user_error(cls, err: UserFacingError, status: int | None = None) -> "ApiError":
        return cls(status or STEP_STATUS.get(err.step, 500), err.step, err.message, hint=err.hint)

    @classmethod
    def from_issues(cls, issues: list[ValidationIssue]) -> "ApiError":
        return cls(422, "input", " ".join(i.message for i in issues), issues=issues)

    def body(self) -> dict[str, Any]:
        return {"error": {"step": self.step, "message": self.message, "hint": self.hint,
                          "issues": [{"field": i.field, "message": i.message} for i in self.issues]},
                **self.extra}


def require_dev() -> None:
    """FR-004: every data, fit, backtest and comparison endpoint refuses outside ``holdout.mode: dev``."""
    try:
        service.ensure_dev_mode()
    except UserFacingError as err:
        raise ApiError.from_user_error(err, status=423) from None


def core(request: Request):
    """The app's ``AppState`` (route dependency)."""
    return request.app.state.core


def jobs(request: Request):
    """The app's ``JobManager`` (route dependency)."""
    return request.app.state.jobs


def _install_errors(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(UserFacingError)
    async def _user_error(_: Request, exc: UserFacingError):
        e = ApiError.from_user_error(exc)
        return JSONResponse(e.body(), status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def _shape_error(_: Request, exc: RequestValidationError):
        issues = [ValidationIssue(str(err["loc"][-1]) if err.get("loc") else "body", err["msg"])
                  for err in exc.errors()]
        e = ApiError(400, "input", "The request is malformed: " + "; ".join(f"{i.field}: {i.message}"
                                                                           for i in issues), issues=issues)
        return JSONResponse(e.body(), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        e = ApiError(exc.status_code, "input", str(exc.detail))
        return JSONResponse(e.body(), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):  # noqa: BLE001
        log.exception("unexpected API error")
        e = ApiError(500, "config", f"Unexpected server error: {exc}")
        return JSONResponse(e.body(), status_code=500)


def _mount_static(app: FastAPI, static_dir: Path) -> None:
    """Serve the built web app with a client-side-routing fallback to index.html (FR-027)."""
    index = static_dir / "index.html"
    if not index.is_file():
        return
    root = static_dir.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    async def _spa(path: str):
        if path.startswith("api/") or path == "api":
            raise ApiError(404, "input", f"Unknown API path /{path}")
        target = (static_dir / path).resolve()
        if path and target.is_file() and root in target.parents:
            return FileResponse(target)
        return FileResponse(index)


def create_app(settings: AppSettings | None = None, *, static_dir: Path | None = DEFAULT_STATIC) -> FastAPI:
    """One app with its own stores and job manager (tests build a fresh one per test)."""
    from src.api.jobs import JobManager
    from src.api.routes import comparisons, jobs as jobs_routes, meta, overview, runs
    from src.api.state import AppState

    settings = settings or load_app_settings()

    @asynccontextmanager
    async def lifespan(app_: FastAPI):
        yield
        app_.state.jobs.shutdown()

    app = FastAPI(title="Crypto Forecast Lab API", version=API_VERSION,
                  description="HTTP adapter over src/app (spec 013).", lifespan=lifespan)
    app.state.core = AppState(settings)
    app.state.jobs = JobManager(app.state.core)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.api.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])
    _install_errors(app)
    for module in (meta, overview, runs, comparisons, jobs_routes):
        app.include_router(module.router, prefix="/api")

    if static_dir is not None:
        _mount_static(app, static_dir)
    return app
