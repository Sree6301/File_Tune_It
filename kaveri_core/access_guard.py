"""
access_guard.py — Shared PC-Safety & Remote Exposure Guard Helpers
==================================================================
Single source of truth for distinguishing genuine direct local operator
requests (or authenticated admins) from remote visitors arriving through a
tunnel/reverse-proxy (e.g. Cloudflare Quick Tunnel) or LAN peers.
"""

from __future__ import annotations

import os

from fastapi import HTTPException, Request

PROXY_HEADERS = (
    "cf-connecting-ip",
    "x-forwarded-for",
    "x-real-ip",
    "true-client-ip",
    "forwarded",
)

LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}

SAFE_CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
}


def is_behind_proxy(request: Request | None) -> bool:
    """Return True if request carries reverse-proxy/tunnel forwarding headers."""
    if request is None:
        return False
    hdrs = request.headers
    return any(h in hdrs for h in PROXY_HEADERS)


def resolve_client_ip(request: Request | None) -> str:
    """Resolve true client IP while trusting forwarding headers only from loopback peers."""
    if request is None:
        return "127.0.0.1"
    peer = request.client.host if request.client else "127.0.0.1"
    if peer in LOOPBACK_HOSTS:
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip
        xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if xff:
            return xff
        x_real = (request.headers.get("x-real-ip") or "").strip()
        if x_real:
            return x_real
    return peer


def is_direct_local_operator(request: Request | None = None) -> bool:
    """True only for local loopback operator (not proxied) or authenticated admin."""
    if os.environ.get("KAVERI_SERVERLESS_TMP") == "1":
        return False  # a public server has no local operator

    try:
        from request_context import server_credentials_allowed

        if server_credentials_allowed():
            return True
    except Exception:
        pass

    if request is None:
        return False

    anon_flag = os.environ.get("KAVERI_TREAT_LOOPBACK_AS_ANONYMOUS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if anon_flag or is_behind_proxy(request):
        return False

    peer = request.client.host if request.client else ""
    # Starlette TestClient uses host "testclient" cleanly without forwarding headers.
    return peer in {"127.0.0.1", "::1", "localhost", "testclient"}


def is_authenticated_caller(request: Request | None = None) -> bool:
    """True for local operator, admin, or signed-in regular user."""
    if is_direct_local_operator(request):
        return True
    try:
        from request_context import current_ident

        ident = current_ident()
        if isinstance(ident, dict):
            email = (ident.get("email") or "").strip()
            role = (ident.get("role") or "").strip()
            method = (ident.get("auth_method") or "").strip()
            if email and email != "anonymous" and role in ("admin", "user") and method not in ("none", "anonymous"):
                return True
    except Exception:
        pass
    return False


def require_host_operator(request: Request | None = None) -> None:
    """Block unauthenticated remote/tunnel access to host-local or sensitive endpoints."""
    if not is_direct_local_operator(request):
        raise HTTPException(
            status_code=403,
            detail="Host-only endpoint: local operator or admin credentials required.",
        )


def require_operator_or_user(request: Request | None = None) -> None:
    """Require either direct local operator or signed-in user session."""
    if not is_authenticated_caller(request):
        raise HTTPException(
            status_code=401,
            detail="Authentication required for this operation.",
        )


def is_safe_code_filename(path_str: str) -> bool:
    """Reject dotfiles (.env), databases, keys, and non-source artifacts in diff/read endpoints."""
    name = os.path.basename((path_str or "").strip())
    if not name or name.startswith("."):
        return False
    _, ext = os.path.splitext(name.lower())
    return ext in SAFE_CODE_EXTENSIONS
