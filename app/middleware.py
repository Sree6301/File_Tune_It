"""HTTP middleware: rate limits, per-request vault context, and response headers."""
from __future__ import annotations

import connectors_vault
import rate_guard
import session_refresh
import visitor
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

_SESSION_COOKIE = connectors_vault.COOKIE_NAMES["supabase_session"]


def client_ip(request: Request) -> str:
    return visitor.address(request.headers, request.client.host if request.client else None)


MB = 1024 * 1024
_FILE_ROUTES = ("/upload", "/documents", "/quickstart")


def _largest_body(path: str) -> int:
    return 26 * MB if path.endswith(_FILE_ROUTES) else 2 * MB


class BodySizeMiddleware:
    """Refuses oversized requests while they arrive, before they fill the memory."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = _largest_body(scope["path"].rstrip("/"))
        announced = dict(scope["headers"]).get(b"content-length", b"0")
        if not announced.isdigit() or int(announced) > limit:
            reply = JSONResponse({"ok": False, "code": "HTTP_413", "detail": f"This is larger than {limit // MB} MB."}, status_code=413)
            return await reply(scope, receive, send)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body") or b"")
            if seen > limit:
                raise HTTPException(status_code=413, detail=f"This is larger than {limit // MB} MB.")
            return message

        await self.app(scope, counted, send)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-visitor limits on sign-in, contact and public chat routes."""

    async def dispatch(self, request: Request, call_next):
        if rate_guard.enabled():
            allowed, retry, limit = rate_guard.ip_allow(request.url.path, client_ip(request), request.method)
            if not allowed:
                return JSONResponse(
                    {"ok": False, "detail": "Too many requests. Please wait a moment and try again.", "retry_after": retry},
                    status_code=429,
                    headers={"Retry-After": str(retry), "X-RateLimit-Limit": str(limit)},
                )
        return await call_next(request)


class VaultCookieContextMiddleware(BaseHTTPMiddleware):
    """Makes the visitor's encrypted cookies available to the vault for this request only,
    and renews the storage session before it expires."""

    async def dispatch(self, request: Request, call_next):
        cookies = dict(request.cookies)
        renewed = None
        if cookies.get(_SESSION_COOKIE):
            renewed = await run_in_threadpool(session_refresh.renew_cookie, cookies[_SESSION_COOKIE])
            if renewed:
                cookies = {**cookies, _SESSION_COOKIE: renewed}
        token = connectors_vault.set_request_cookies(cookies)
        try:
            response = await call_next(request)
        finally:
            connectors_vault.reset_request_cookies(token)
        already_set = any(c.startswith(f"{_SESSION_COOKIE}=") for c in response.headers.getlist("set-cookie"))
        if renewed and not already_set:  # signing out must stay signed out
            response.set_cookie(
                key=_SESSION_COOKIE, value=renewed, httponly=True, samesite="lax", path="/api",
                secure=request.headers.get("x-forwarded-proto") == "https",
                max_age=session_refresh.COOKIE_MAX_AGE,
            )
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """This service returns data, not pages, so nothing may be framed or executed from it."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        headers = response.headers
        headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        headers.setdefault("Strict-Transport-Security", "max-age=63072000; includeSubDomains")
        headers.setdefault("X-Content-Type-Options", "nosniff")
        headers.setdefault("X-Frame-Options", "DENY")
        headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        headers.setdefault("X-Robots-Tag", "noindex, nofollow")
        headers.setdefault("Cache-Control", "no-store")
        return response
