"""Durable per-user state mirror backed by Supabase Private Storage (`datasets` bucket RLS).

Each authenticated user stores V4 state JSON blobs under `{uid}/v4_state/{bucket}/{item_id}.json`
using their own Supabase Auth JWT from an HttpOnly encrypted cookie (`kaveri_v4_sb`).
Supabase Storage's existing RLS policy (`datasets_own_rw`) restricts reads, writes,
lists, and deletes strictly to rows where the first path folder equals `auth.uid()`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import pathlib
import re
from typing import Any

import requests

try:
    import connectors_vault as _vault
except ImportError:  # pragma: no cover
    from backend import connectors_vault as _vault  # type: ignore

ALL_BUCKETS: tuple[str, ...] = (
    "projects",
    "datasets",
    "models",
    "runs",
    "evals",
    "autopilot",
    "approvals",
    "activity",
    "profile",
    "ws_kbs",
    "ws_kb_parts",
    "ws_overrides",
    "ws_assistants",
    "ws_deploys",
    "ws_agents",
    "ws_workflows",
    "ws_settings",
    "exports",
)

_UID_RE = re.compile(r"^[0-9a-fA-F-]{10,64}$")


def _safe_seg(val: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(val or "").strip()).strip("._")
    return cleaned[:120] or "item"


def _session(owner_email: str) -> tuple[str, str, str, str] | None:
    sb_url = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    sb_key = (os.environ.get("KAVERI_SUPABASE_PUBLISHABLE_KEY") or "").strip()
    if not (sb_url and sb_key):
        return None
    sec = _vault.get_cookie_secret(owner_email, "supabase_session")
    if not sec:
        return None
    sb_tok = str(sec.get("sb_tok") or "").strip()
    uid = str(sec.get("uid") or "").strip()
    if not sb_tok or not _UID_RE.match(uid):
        return None
    return sb_url, sb_key, sb_tok, uid


def is_active(owner_email: str) -> bool:
    return bool(_session(owner_email))


def _obj_path(uid: str, bucket: str, item_id: str) -> str:
    return f"{uid}/v4_state/{_safe_seg(bucket)}/{_safe_seg(item_id)}.json"


def _headers(sb_key: str, sb_tok: str) -> dict[str, str]:
    return {
        "apikey": sb_key,
        "Authorization": f"Bearer {sb_tok}",
    }


def put(owner_email: str, bucket: str, item_id: str, payload: dict[str, Any]) -> bool:
    sess = _session(owner_email)
    if not sess:
        return False
    sb_url, sb_key, sb_tok, uid = sess
    path = _obj_path(uid, bucket, item_id)
    hdrs = {
        **_headers(sb_key, sb_tok),
        "Content-Type": "application/json; charset=utf-8",
        "x-upsert": "true",
    }
    try:
        r = requests.post(
            f"{sb_url}/storage/v1/object/datasets/{path}",
            headers=hdrs,
            json=payload,
            timeout=12,
        )
        return r.status_code in (200, 201)
    except Exception:
        return False


def _fetch_object(sb_url: str, sb_key: str, sb_tok: str, path: str) -> dict[str, Any] | None:
    try:
        r = requests.get(
            f"{sb_url}/storage/v1/object/datasets/{path}",
            headers=_headers(sb_key, sb_tok),
            timeout=10,
        )
        if r.status_code != 200 or not r.content:
            return None
        data = r.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _names_only(owner_email: str, blob: Any) -> bool:
    """People can edit their own storage folder, so a record there must not speak for somebody else."""
    if not isinstance(blob, dict):
        return False
    me = owner_email.strip().lower()
    for part in (blob, blob.get("row"), blob.get("kb")):
        for key in ("owner_email", "owner"):
            named = part.get(key) if isinstance(part, dict) else None
            if named and str(named).strip().lower() != me:
                return False
    return True


def get(owner_email: str, bucket: str, item_id: str) -> dict[str, Any] | None:
    sess = _session(owner_email)
    if not sess:
        return None
    sb_url, sb_key, sb_tok, uid = sess
    blob = _fetch_object(sb_url, sb_key, sb_tok, _obj_path(uid, bucket, item_id))
    return blob if _names_only(owner_email, blob) else None


def _list_paths_for_session(sb_url: str, sb_key: str, sb_tok: str, uid: str, bucket: str, limit: int, offset: int = 0) -> list[str]:
    b_safe = _safe_seg(bucket)
    prefix = f"{uid}/v4_state/{b_safe}"
    try:
        r = requests.post(
            f"{sb_url}/storage/v1/object/list/datasets",
            headers={**_headers(sb_key, sb_tok), "Content-Type": "application/json"},
            json={
                "prefix": prefix,
                "limit": max(1, min(int(limit), 100)),
                "offset": max(0, int(offset)),
                "sortBy": {"column": "updated_at", "order": "desc"},
            },
            timeout=10,
        )
        if r.status_code != 200 or not r.content:
            return []
        entries = r.json()
        if not isinstance(entries, list):
            return []
    except Exception:
        return []

    paths: list[str] = []
    for it in entries:
        if not isinstance(it, dict):
            continue
        name = str(it.get("name") or "").strip()
        if not it.get("id") or not name.endswith(".json"):
            continue
        paths.append(f"{prefix}/{name}")
    return paths


def _all_paths(sb_url: str, sb_key: str, sb_tok: str, uid: str, bucket: str) -> list[str]:
    """Every object in a bucket folder, page by page (erasure must not stop at the first 100)."""
    out: list[str] = []
    while True:
        page = _list_paths_for_session(sb_url, sb_key, sb_tok, uid, bucket, 100, len(out))
        out.extend(page)
        if len(page) < 100:
            return out


def list_bucket(owner_email: str, bucket: str, limit: int = 30) -> list[dict[str, Any]]:
    sess = _session(owner_email)
    if not sess:
        return []
    sb_url, sb_key, sb_tok, uid = sess
    paths = _list_paths_for_session(sb_url, sb_key, sb_tok, uid, bucket, limit)
    if not paths:
        return []
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(6, len(paths))) as pool:
        results = pool.map(lambda p: _fetch_object(sb_url, sb_key, sb_tok, p), paths)
        for obj in results:
            if _names_only(owner_email, obj):
                out.append(obj)
    return out


def delete(owner_email: str, bucket: str = "", item_id: str = "") -> bool:
    sess = _session(owner_email)
    if not sess:
        return False
    sb_url, sb_key, sb_tok, uid = sess
    hdrs = {**_headers(sb_key, sb_tok), "Content-Type": "application/json"}

    if bucket and item_id:
        prefixes = [_obj_path(uid, bucket, item_id)]
    elif bucket:
        prefixes = _all_paths(sb_url, sb_key, sb_tok, uid, bucket)
    else:
        prefixes = []
        for b in ALL_BUCKETS:
            prefixes.extend(_all_paths(sb_url, sb_key, sb_tok, uid, b))

    if not prefixes:
        return True
    try:
        ok = True
        for idx in range(0, len(prefixes), 50):
            chunk = prefixes[idx:idx + 50]
            r = requests.delete(
                f"{sb_url}/storage/v1/object/datasets",
                headers=hdrs,
                json={"prefixes": chunk},
                timeout=12,
            )
            if r.status_code not in (200, 204):
                ok = False
        return ok
    except Exception:
        return False


def upload_and_sign_download(
    owner_email: str,
    bucket: str,
    filename: str,
    file_path: pathlib.Path,
    content_type: str = "application/zip",
    expires_in: int = 300,
) -> str | None:
    """Upload a large export archive to the user's private Storage folder and return a short-lived signed URL."""
    sess = _session(owner_email)
    if not sess or not file_path.is_file():
        return None
    sb_url, sb_key, sb_tok, uid = sess
    safe_name = _safe_seg(filename)
    path = f"{uid}/v4_state/{_safe_seg(bucket)}/{safe_name}"
    try:
        up = requests.post(
            f"{sb_url}/storage/v1/object/datasets/{path}",
            headers={**_headers(sb_key, sb_tok), "Content-Type": content_type, "x-upsert": "true"},
            data=file_path.read_bytes(),
            timeout=90,
        )
        if up.status_code not in (200, 201):
            return None
        sr = requests.post(
            f"{sb_url}/storage/v1/object/sign/datasets/{path}",
            headers={**_headers(sb_key, sb_tok), "Content-Type": "application/json"},
            json={"expiresIn": max(60, min(int(expires_in), 3600))},
            timeout=15,
        )
        if sr.status_code not in (200, 201) or not sr.content:
            return None
        signed = str((sr.json() or {}).get("signedURL") or "").strip()
        if not signed:
            return None
        if signed.startswith("/object/"):
            full = f"{sb_url}/storage/v1{signed}"
        elif signed.startswith("/storage/"):
            full = f"{sb_url}{signed}"
        elif signed.startswith("http"):
            full = signed
        else:
            full = f"{sb_url}/storage/v1/{signed.lstrip('/')}"
        return f"{full}{'&' if '?' in full else '?'}download={safe_name}"
    except Exception:
        return None
