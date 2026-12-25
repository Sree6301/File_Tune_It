"""Kaveri AI API.

Start it from the backend folder:

    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging

from app import config

config.prepare()  # must stay above the kaveri_core imports

import admin_crm_router  # noqa: E402
import billing  # noqa: E402
import db  # noqa: E402
import local_studio  # noqa: E402
import public_api_v1  # noqa: E402
import request_context  # noqa: E402
import server_store  # noqa: E402
import training  # noqa: E402
import v3_autopilot  # noqa: E402
import v3_router  # noqa: E402
import workspace_router  # noqa: E402
from fastapi import APIRouter, FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from app.middleware import (  # noqa: E402
    BodySizeMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    VaultCookieContextMiddleware,
)

VERSION = "4.1.0"
log = logging.getLogger("kaveri")

# v3_router still holds many routes of older products. Only these, which the website uses, are served.
V3_PATHS = {
    f"/api/v3{path}"
    for path in (
        "/auth/config", "/auth/register", "/auth/login", "/auth/google", "/auth/logout", "/auth/me",
        "/auth/profile", "/auth/account", "/auth/forgot-password", "/auth/reset-password",
        "/vault/status", "/vault/huggingface", "/vault/kaggle", "/vault/{provider}",
        "/datasets", "/datasets/upload", "/datasets/hf/search", "/datasets/hf/import",
        "/datasets/kaggle/search", "/datasets/kaggle/import", "/datasets/{dataset_id}/preview",
        "/datasets/{dataset_id}/validate-clean", "/datasets/{dataset_id}",
        "/models/{model_id}/download",
    )
}


def _used_v3_routes() -> APIRouter:
    used = APIRouter()
    used.routes.extend(r for r in v3_router.router.routes if getattr(r, "path", "") in V3_PATHS)
    return used


def create_app() -> FastAPI:
    db.init_db()
    v3_autopilot.ensure_tables()

    api = FastAPI(title="Kaveri AI API", version=VERSION, docs_url=None, redoc_url=None, openapi_url=None)

    # Starlette runs the last added middleware first.
    api.add_middleware(v3_autopilot.ActivityMiddleware)
    api.add_middleware(VaultCookieContextMiddleware)
    api.add_middleware(request_context.IdentityContextMiddleware)
    api.add_middleware(RateLimitMiddleware)
    api.add_middleware(BodySizeMiddleware)
    api.add_middleware(SecurityHeadersMiddleware)
    api.add_middleware(
        CORSMiddleware,
        allow_origin_regex=config.cors_origin_regex(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Admin-Token", "X-API-Key"],
    )

    api.include_router(_used_v3_routes())            # accounts, connections, datasets, training
    api.include_router(workspace_router.router)      # assistants, documents, questions, agents
    api.include_router(training.router)              # models of the user's own
    api.include_router(billing.router)               # plans and payments
    api.include_router(local_studio.router)          # models on the user's own computer
    api.include_router(public_api_v1.router)         # developer API, website widget, WhatsApp
    api.include_router(public_api_v1.public_router)  # contact form and home page demo
    api.include_router(admin_crm_router.router)      # owner console

    @api.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}"
        return JSONResponse(
            {"ok": False, "code": code, "detail": exc.detail},
            status_code=exc.status_code,
            headers=dict(exc.headers or {}),
        )

    @api.exception_handler(server_store.StoreError)
    async def database_error(_: Request, exc: server_store.StoreError) -> JSONResponse:
        log.error("database: %s", exc)
        return JSONResponse({"ok": False, "code": "DATABASE", "detail": "The database did not answer, so nothing was saved. Please try again."}, status_code=503)

    @api.get("/", include_in_schema=False)
    def root() -> dict[str, object]:
        return {"ok": True, "service": "Kaveri AI API", "version": VERSION, "website": config.frontend_url()}

    @api.api_route("/health", methods=["GET", "HEAD"], include_in_schema=False)
    @api.api_route("/api/health", methods=["GET", "HEAD"], include_in_schema=False)
    def health() -> dict[str, object]:
        return {"ok": True, "status": "ok", "version": VERSION, "storage": config.storage_summary()}

    return api


app = create_app()
