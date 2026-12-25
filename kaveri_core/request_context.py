"""Per-request caller identity, visible to any code running on behalf of that request.

Why: server-wide tokens (HF_TOKEN, KAGGLE_*, OPENROUTER_API_KEY in .env) belong to the server
OWNER. Library code such as hf_client._token() used to fall back to them for ANY caller, so a
remote user could read the owner's private models or deploy on the owner's account. Now that
fallback is allowed only when the current request comes from the owner, or when there is no
request at all (CLI, startup, owner-started scripts).

A contextvar is used because FastAPI copies the context into worker threads and into
asyncio tasks created during the request (background pipelines included).
"""
import contextvars
import os
from typing import Any

_UNSET = object()
REQUEST_IDENT: "contextvars.ContextVar[Any]" = contextvars.ContextVar("kaveri_request_ident", default=_UNSET)

LOCAL_OWNER = {"email": "local-owner", "role": "admin"}


def current_ident() -> dict[str, str] | None:
    """The caller's identity, or None for anonymous / no request context."""
    v = REQUEST_IDENT.get()
    return None if v is _UNSET else v


def in_request() -> bool:
    return REQUEST_IDENT.get() is not _UNSET


def server_credentials_allowed() -> bool:
    """May code here use the server owner's .env / cached tokens?"""
    v = REQUEST_IDENT.get()
    if v is _UNSET:
        return True  # CLI / startup / background owned by the operator
    return bool(v) and v.get("role") == "admin"


def resolve_ident(headers: dict, scope: dict) -> dict[str, str] | None:
    """Same trust rules as AdminAuthMiddleware: a valid session/token, or the operator on loopback."""
    import auth
    ident = auth.identify(headers)
    if ident:
        return ident
    _, behind_proxy, loopback = auth._client_state(scope, headers)
    if loopback and not behind_proxy and not os.environ.get("KAVERI_TREAT_LOOPBACK_AS_ANONYMOUS"):
        return dict(LOCAL_OWNER)
    return None


class IdentityContextMiddleware:
    """Pure-ASGI: record who is calling before any handler runs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        try:
            ident = resolve_ident(dict(scope.get("headers") or []), scope)
        except Exception:
            ident = None
        tok = REQUEST_IDENT.set(ident)
        try:
            return await self.app(scope, receive, send)
        finally:
            REQUEST_IDENT.reset(tok)
