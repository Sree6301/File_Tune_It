"""Small records the server must remember across restarts, kept in Supabase.

A free Render server forgets its disk at every restart. Connected keys (already encrypted by the
vault) and the live progress of a training run are therefore also kept in the table
``server_state``, which only the service role key can read. Without that key nothing is stored
here and the local database is used alone, which is right for a developer's own computer.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any

import requests

TIMEOUT_SEC = 8


class StoreError(RuntimeError):
    """Supabase could not be reached or refused the request."""


def owner_id(email: str) -> str:
    """Accounts are stored by hash, so the table holds no email addresses."""
    return hashlib.sha256((email or "").strip().lower().encode("utf-8")).hexdigest()


class AlreadyThere(StoreError):
    pass


def _config() -> tuple[str, str]:
    url = os.environ.get("KAVERI_SUPABASE_URL", "").strip().rstrip("/")
    return url, os.environ.get("KAVERI_SUPABASE_SERVICE_ROLE_KEY", "").strip()


def durable() -> bool:
    return all(_config())


def request(method: str, path: str, *, params: dict[str, str] | None = None, body: Any = None, prefer: str = "") -> Any:
    """Call the database API as the server. Returns the parsed reply, or None when it is empty."""
    url, key = _config()
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if prefer:
        headers["Prefer"] = prefer
    try:
        res = requests.request(method, f"{url}/rest/v1/{path}", params=params, json=body, headers=headers, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise StoreError("The database could not be reached.") from exc
    if res.status_code == 409:
        raise AlreadyThere("This was stored before.")
    if not res.ok:
        raise StoreError(f"The database refused the request (error {res.status_code}).")
    return res.json() if res.content else None


def put(kind: str, item_id: str, owner: str, body: dict[str, Any]) -> None:
    request("POST", "server_state", params={"on_conflict": "kind,id"}, prefer="resolution=merge-duplicates,return=minimal",
            body={"kind": kind, "id": item_id, "owner_sha256": owner_id(owner), "body": body})


def insert(kind: str, item_id: str, owner: str, body: dict[str, Any]) -> bool:
    """Store a record that may exist only once. False if it was there already."""
    try:
        request("POST", "server_state", prefer="return=minimal", body={"kind": kind, "id": item_id, "owner_sha256": owner_id(owner), "body": body})
    except AlreadyThere:
        return False
    return True


def get(kind: str, item_id: str) -> dict[str, Any] | None:
    rows = request("GET", "server_state", params={"kind": f"eq.{kind}", "id": f"eq.{item_id}", "select": "body"})
    return rows[0]["body"] if rows else None


def list_owned(kind: str, owner: str) -> list[dict[str, Any]]:
    rows = request("GET", "server_state", params={"kind": f"eq.{kind}", "owner_sha256": f"eq.{owner_id(owner)}", "select": "id,body"})
    return [{"id": r["id"], **r["body"]} for r in rows or []]


def delete(kind: str, item_id: str) -> None:
    request("DELETE", "server_state", params={"kind": f"eq.{kind}", "id": f"eq.{item_id}"})


def delete_owned(owner: str) -> None:
    request("DELETE", "server_state", params={"owner_sha256": f"eq.{owner_id(owner)}"})
