"""Keeps a visitor's Supabase storage session alive for as long as they are signed in.

Supabase access tokens last about an hour while a Kaveri sign-in lasts seven days. Work
is mirrored to the visitor's private storage with that access token, so without renewal
everything saved after the first hour would exist only on this server's temporary disk.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time

import connectors_vault as vault
import jwt
import requests

COOKIE_MAX_AGE = 7 * 24 * 3600
RENEW_BEFORE_SEC = 300
_CACHE_SEC = 120
_MAX_CACHED = 500

# A page load sends several requests at once. A refresh token works once, so the first
# request renews it and the others reuse that result.
_renewed: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()
_token_locks: dict[str, threading.Lock] = {}


def _seconds_left(access_token: str) -> float:
    try:
        claims = jwt.decode(access_token, options={"verify_signature": False})
        return float(claims.get("exp", 0)) - time.time()
    except (jwt.PyJWTError, TypeError, ValueError):
        return 0.0


def _request_new_session(refresh_token: str) -> dict | None:
    url = os.environ.get("KAVERI_SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("KAVERI_SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not (url and key):
        return None
    try:
        res = requests.post(
            f"{url}/auth/v1/token?grant_type=refresh_token",
            headers={"apikey": key, "Content-Type": "application/json"},
            json={"refresh_token": refresh_token},
            timeout=10,
        )
        return res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def renew_cookie(raw_cookie: str) -> str | None:
    """Return a new encrypted cookie when the session is about to expire, otherwise None."""
    record = vault.read_cookie_payload(raw_cookie)
    if not record or record.get("p") != "supabase_session":
        return None
    secret = record.get("s") or {}
    refresh_token = str(secret.get("rt") or "")
    if not refresh_token or _seconds_left(str(secret.get("sb_tok") or "")) > RENEW_BEFORE_SEC:
        return None

    cache_key = hashlib.sha256(refresh_token.encode()).hexdigest()
    with _lock:  # short: never held during a network call
        token_lock = _token_locks.setdefault(cache_key, threading.Lock())
    try:
        with token_lock:
            return _renew_once(cache_key, refresh_token, record, secret)
    finally:
        with _lock:
            _token_locks.pop(cache_key, None)


def _renew_once(cache_key: str, refresh_token: str, record: dict, secret: dict) -> str | None:
    now = time.time()
    with _lock:
        for stale in [k for k, (expires, _) in _renewed.items() if expires < now]:
            _renewed.pop(stale, None)
        if cache_key in _renewed:
            return _renewed[cache_key][1]
    session = _request_new_session(refresh_token)
    if not session or not session.get("access_token"):
        return None  # not remembered, so a brief network problem heals on the next request
    cookie = vault.encrypt_cookie_record(
        email=str(record.get("e") or ""),
        provider="supabase_session",
        secret={
            "sb_tok": str(session["access_token"]),
            "uid": str(secret.get("uid") or ""),
            "rt": str(session.get("refresh_token") or refresh_token),
        },
        meta=record.get("m") or {},
        hint="",
        status="verified",
    )
    with _lock:
        if len(_renewed) < _MAX_CACHED:
            _renewed[cache_key] = (now + _CACHE_SEC, cookie)
    return cookie
