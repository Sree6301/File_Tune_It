"""Account creation with the Supabase service role key.

The older edge function limits sign-ups by caller address. All calls now come from this one
server, so everybody would share that limit. Limits per visitor live in ``rate_guard``.
"""
from __future__ import annotations

import os
import secrets
from typing import Any

import requests

TIMEOUT_SEC = 12


class AccountExists(Exception):
    """An account with this email is already registered."""


class SupabaseError(Exception):
    """Supabase did not accept the request."""


def _config() -> tuple[str, str]:
    url = os.environ.get("KAVERI_SUPABASE_URL", "").strip().rstrip("/")
    return url, os.environ.get("KAVERI_SUPABASE_SERVICE_ROLE_KEY", "").strip()


def configured() -> bool:
    return all(_config())


def _send(method: str, path: str, body: dict[str, Any]) -> requests.Response:
    url, key = _config()
    try:
        return requests.request(
            method, f"{url}{path}", json=body, timeout=TIMEOUT_SEC,
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
    except requests.RequestException as exc:
        raise SupabaseError("Could not reach the sign-in service. Please try again.") from exc


def _json(res: requests.Response) -> dict[str, Any]:
    try:
        data = res.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def create_user(email: str, password: str, full_name: str = "") -> str:
    """Create a confirmed account and return its id."""
    res = _send("POST", "/auth/v1/admin/users", {
        "email": email, "password": password, "email_confirm": True,
        "user_metadata": {"full_name": full_name or email.split("@")[0]},
    })
    data = _json(res)
    message = str(data.get("msg") or data.get("message") or "")
    if data.get("error_code") == "email_exists" or "already" in message.lower():
        raise AccountExists
    if not res.ok or not data.get("id"):
        raise SupabaseError(message or f"The account could not be created (error {res.status_code}).")
    user_id = str(data["id"])
    if full_name:  # the profile row is made by a database trigger; only update it
        _send("PATCH", f"/rest/v1/profiles?id=eq.{user_id}", {"full_name": full_name})
    return user_id


def _magic_link(email: str) -> dict[str, Any]:
    data = _json(_send("POST", "/auth/v1/admin/generate_link", {"type": "magiclink", "email": email}))
    nested = data.get("properties") if isinstance(data.get("properties"), dict) else {}
    user = data.get("user") if isinstance(data.get("user"), dict) else data
    if not (data.get("hashed_token") or nested.get("hashed_token")):
        raise SupabaseError("Supabase did not return a sign-in ticket.")
    return {
        "ticket": str(data.get("hashed_token") or nested["hashed_token"]),
        "type": str(data.get("verification_type") or nested.get("verification_type") or "magiclink"),
        "user_id": str(user.get("id") or ""),
        "owner_proven": bool((user.get("app_metadata") or {}).get("owner_proven")),
    }


def sign_in_ticket(email: str, full_name: str = "") -> tuple[str, str, bool]:
    """One-time ticket for an address that Google already verified: ticket, its type, and if the password was replaced.

    Sign-up with a password does not prove who owns the address. The first Google sign-in does, so a password
    set before it stops working. Otherwise a stranger could register an address and share the account later.
    """
    try:
        create_user(email, secrets.token_urlsafe(32), full_name)
        is_new = True
    except AccountExists:
        is_new = False
    link = _magic_link(email)
    if link["owner_proven"]:
        return link["ticket"], link["type"], False
    if not link["user_id"]:
        raise SupabaseError("Supabase did not return the account.")
    res = _send("PUT", f"/auth/v1/admin/users/{link['user_id']}", {
        "password": secrets.token_urlsafe(32), "app_metadata": {"owner_proven": True},
    })
    if not res.ok:
        raise SupabaseError("The account could not be secured.")
    link = _magic_link(email)  # a new password can cancel older tickets
    return link["ticket"], link["type"], not is_new
