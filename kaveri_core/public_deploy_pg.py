"""Durable Supabase Postgres mirror for public API, widget, and WhatsApp deployments.

Raw `kv_...` API keys are NEVER written to `public.public_deployments` — only their
SHA-256 hex digest (`api_key_sha256`) is stored. Cold serverless containers resolve
active deployments via the SECURITY DEFINER RPCs (`resolve_public_deployment_by_key`
and `resolve_public_deployment_by_id`) and hydrate the scrubbed runtime bundle locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any

import requests


def _http_session(base_url: str) -> requests.Session:
    s = requests.Session()
    if "127.0.0.1" in base_url or "localhost" in base_url:
        s.trust_env = False
    return s

try:
    import v4_cloud_store as _cloud
except ImportError:  # pragma: no cover
    try:
        from backend import v4_cloud_store as _cloud  # type: ignore
    except ImportError:
        _cloud = None  # type: ignore


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(str(api_key or "").encode("utf-8")).hexdigest()


def _service_key() -> str:
    """Server-only Supabase key. Never send it to a browser."""
    return (os.environ.get("KAVERI_SUPABASE_SERVICE_ROLE_KEY") or "").strip()


# A resolved deployment is reused for a few seconds so that a busy widget does not download and
# rewrite the customer's whole document bundle for every question. A key revoked on another server
# therefore stops working within this time; on the same server it stops at once.
_RESOLVE_TTL = 20.0
_RESOLVE_MAX = 500
_resolved: dict[tuple[str, str, str, str], tuple[float, dict[str, Any]]] = {}
_bundle_seen: dict[tuple[str, str, str], str] = {}
_resolve_lock = threading.Lock()


def _cache_key(kind: str, value: str, base_url: str, store_mod: Any) -> tuple[str, str, str, str]:
    return kind, _hash_key(value), base_url, store_mod.db_path()


def _cache_get(key: tuple[str, str, str, str]) -> dict[str, Any] | None:
    with _resolve_lock:
        hit = _resolved.get(key)
        return dict(hit[1]) if hit and hit[0] > time.monotonic() else None


def _cache_put(key: tuple[str, str, str, str], row: dict[str, Any] | None) -> None:
    if not row:
        return
    with _resolve_lock:
        if len(_resolved) >= _RESOLVE_MAX:
            _resolved.clear()
        _resolved[key] = (time.monotonic() + _RESOLVE_TTL, dict(row))


def clear_resolve_cache() -> None:
    with _resolve_lock:
        _resolved.clear()
        _bundle_seen.clear()


def _usage_rpc(name: str, payload: dict[str, Any]) -> Any:
    """Call a usage function. None means it is unavailable and the local count must be used."""
    base = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    key = _service_key()
    if not base or not key:
        return None
    try:
        r = _http_session(base).post(f"{base}/rest/v1/rpc/{name}", json=payload, timeout=5, headers={
            "apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def consume_query(owner: str, ym: str, cap: int) -> tuple[bool, int] | None:
    rows = _usage_rpc("consume_workspace_query",
                      {"p_owner_sha256": _hash_key(owner.strip().lower()), "p_ym": ym, "p_cap": cap})
    if not isinstance(rows, list) or not rows:
        return None
    return bool(rows[0].get("allowed")), int(rows[0].get("used") or 0)


def read_usage(owner: str, ym: str) -> int | None:
    n = _usage_rpc("read_workspace_usage", {"p_owner_sha256": _hash_key(owner.strip().lower()), "p_ym": ym})
    return n if isinstance(n, int) else None


def _questions_request(method: str, params: dict[str, str], body: dict[str, Any] | None = None) -> requests.Response | None:
    """Call the server-only visitor question table. None means it is unavailable."""
    base = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    key = _service_key()
    if not base or not key:
        return None
    try:
        r = _http_session(base).request(
            method, f"{base}/rest/v1/workspace_questions", params=params, json=body, timeout=5,
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return r if r.ok else None
    except requests.RequestException:
        return None


def save_question(owner: str, entry: dict[str, Any]) -> None:
    _questions_request("POST", {}, {**entry, "owner_sha256": _hash_key(owner.strip().lower())})


def list_questions(owner: str, limit: int) -> list[dict[str, Any]] | None:
    r = _questions_request("GET", {
        "select": "id,deploy_id,question,answer,ms,ok,created_at", "order": "created_at.desc",
        "owner_sha256": f"eq.{_hash_key(owner.strip().lower())}", "limit": str(limit)})
    return r.json() if r is not None else None


def delete_questions(owner: str, deploy_id: str = "") -> None:
    params = {"owner_sha256": f"eq.{_hash_key(owner.strip().lower())}"}
    if deploy_id:
        params["deploy_id"] = f"eq.{deploy_id}"
    _questions_request("DELETE", params)


def _public_rest_config() -> tuple[str, str] | None:
    """Return (base_url, apikey) for public PostgREST RPC lookups."""
    override = (os.environ.get("KAVERI_PUBLIC_PG_REST_URL") or "").strip().rstrip("/")
    if override:
        key = (os.environ.get("KAVERI_PUBLIC_PG_API_KEY") or "staging-anon").strip()
        return override, key
    sb_url = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    sb_key = (
        _service_key()  # required once 20261223_lock_public_deployments is applied
        or os.environ.get("KAVERI_SUPABASE_PUBLISHABLE_KEY")
        or os.environ.get("KAVERI_SUPABASE_ANON_KEY")
        or ""
    ).strip()
    if sb_url and sb_key:
        return sb_url, sb_key
    return None


def _owner_rest_session(owner_email: str) -> tuple[str, str, str, str] | None:
    """Return (base_url, apikey, bearer_jwt, owner_uid) for authenticated writes."""
    override = (os.environ.get("KAVERI_PUBLIC_PG_REST_URL") or "").strip().rstrip("/")
    if override:
        owner_uid = hashlib.sha256(owner_email.strip().lower().encode("utf-8")).hexdigest()
        uid_fmt = f"{owner_uid[:8]}-{owner_uid[8:12]}-4{owner_uid[13:16]}-a{owner_uid[17:20]}-{owner_uid[20:32]}"
        tok = (os.environ.get("KAVERI_PUBLIC_PG_OWNER_TOKEN") or f"owner:{owner_email.strip().lower()}").strip()
        key = (os.environ.get("KAVERI_PUBLIC_PG_API_KEY") or "staging-anon").strip()
        return override, key, tok, uid_fmt
    if _cloud is not None:
        return _cloud._session(owner_email)  # noqa: SLF001
    return None


def _build_runtime_bundle(store_mod: Any, owner: str, assistant_id: str) -> dict[str, Any]:
    """Snapshot assistant metadata, scrubbed KB docs/chunks, approved overrides, and default model."""
    asst = store_mod.get_assistant(owner, assistant_id)
    if not asst:
        return {}
    kb_id = str(asst.get("kb_id") or "").strip()
    bundle: dict[str, Any] = {
        "assistant": asst,
        "default_model": (store_mod.get_setting(owner).get("default_model") or "").strip(),
        "kb": None,
        "docs": [],
        "chunks": [],
        "overrides": [],
    }
    if kb_id:
        kb = store_mod.get_kb(owner, kb_id)
        if kb:
            bundle["kb"] = kb
            bundle["docs"] = store_mod.list_docs(owner, kb_id)
            bundle["chunks"] = store_mod.chunks_for_kb(owner, kb_id)
        bundle["overrides"] = store_mod.list_overrides(owner, kb_id=kb_id, status="approved")
    return bundle


def upsert_deployment(owner_email: str, deploy_row: dict[str, Any], runtime_bundle: dict[str, Any]) -> bool:
    sess = _owner_rest_session(owner_email)
    clear_resolve_cache()
    if not sess or not deploy_row.get("id") or not deploy_row.get("api_key"):
        return False
    base_url, apikey, jwt_tok, uid = sess
    bundle_out = dict(runtime_bundle or {})
    bundle_out["allowed_origins"] = str(deploy_row.get("allowed_origins") or "")
    payload = {
        "id": str(deploy_row["id"]),
        "owner_id": uid,
        "owner_email": owner_email.strip().lower(),
        "assistant_id": str(deploy_row.get("assistant_id") or ""),
        # NEVER store plaintext API keys in Postgres!
        "api_key_sha256": _hash_key(str(deploy_row["api_key"])),
        "status": str(deploy_row.get("status") or "live"),
        "runtime_bundle": bundle_out,
        "calls": int(deploy_row.get("calls") or 0),
        "last_error": str(deploy_row.get("last_error") or "")[:300],
    }
    try:
        r = _http_session(base_url).post(
            f"{base_url}/rest/v1/public_deployments?on_conflict=id",
            headers={
                "apikey": apikey,
                "Authorization": f"Bearer {jwt_tok}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            json=payload,
            timeout=10,
        )
        return r.status_code in (200, 201, 204)
    except Exception:
        return False


def sync_owner_deployments(owner_email: str, store_mod: Any, assistant_id: str | None = None, kb_id: str | None = None) -> int:
    """Re-snapshot runtime_bundle for matching live deployments owned by owner_email."""
    if not _owner_rest_session(owner_email):
        return 0
    rows = store_mod._rows("SELECT * FROM ws_deploy WHERE owner=? AND status='live'", (owner_email,))  # noqa: SLF001
    synced = 0
    for d in rows:
        if assistant_id and d.get("assistant_id") != assistant_id:
            continue
        bundle = _build_runtime_bundle(store_mod, owner_email, str(d.get("assistant_id") or ""))
        if kb_id and str((bundle.get("assistant") or {}).get("kb_id") or "") != kb_id:
            continue
        if upsert_deployment(owner_email, d, bundle):
            synced += 1
    return synced


def delete_deployment(owner_email: str, deploy_id: str) -> bool:
    clear_resolve_cache()
    sess = _owner_rest_session(owner_email)
    if not sess or not deploy_id:
        return False
    base_url, apikey, jwt_tok, _ = sess
    try:
        r = _http_session(base_url).delete(
            f"{base_url}/rest/v1/public_deployments?id=eq.{deploy_id}",
            headers={"apikey": apikey, "Authorization": f"Bearer {jwt_tok}"},
            timeout=10,
        )
        return r.status_code in (200, 204)
    except Exception:
        return False


def _hydrate_resolved(row: dict[str, Any], store_mod: Any, api_key: str = "") -> dict[str, Any] | None:
    if not isinstance(row, dict) or not row.get("id") or not row.get("owner_email"):
        return None
    owner = str(row["owner_email"]).strip().lower()
    did = str(row["id"])
    aid = str(row.get("assistant_id") or "")
    status = str(row.get("status") or "live")
    if status != "live":
        return None
    bundle = row.get("runtime_bundle") if isinstance(row.get("runtime_bundle"), dict) else {}

    # Hydrate assistant, KB, docs, chunks, approved overrides, and ws_deploy row into local SQLite cache
    asst = bundle.get("assistant")
    if isinstance(asst, dict) and asst.get("id"):
        store_mod._hydrate_assistant_blob(owner, {**asst, "owner": owner})  # noqa: SLF001

    kb = bundle.get("kb")
    seen_key = (store_mod.db_path(), owner, str(kb.get("id")) if isinstance(kb, dict) else "")
    digest = hashlib.sha256(json.dumps([kb, bundle.get("docs"), bundle.get("chunks")], sort_keys=True).encode()).hexdigest()
    unchanged = (_bundle_seen.get(seen_key) == digest
                 and store_mod.kb_signature(owner, seen_key[2])[1] == len(bundle.get("chunks") or []))
    if isinstance(kb, dict) and kb.get("id") and not unchanged:
        kb_blob = {
            "kb": {**kb, "owner": owner},
            "docs": [{**d, "owner": owner} for d in (bundle.get("docs") or []) if isinstance(d, dict)],
            "chunks": [{**c, "owner": owner} for c in (bundle.get("chunks") or []) if isinstance(c, dict)],
        }
        store_mod._hydrate_kb_blob(owner, kb_blob)  # noqa: SLF001
        if len(_bundle_seen) >= _RESOLVE_MAX:
            _bundle_seen.clear()
        _bundle_seen[seen_key] = digest

    con = store_mod.connect()
    try:
        for ov in bundle.get("overrides") or []:
            if not isinstance(ov, dict) or not ov.get("id"):
                continue
            con.execute(
                "INSERT OR REPLACE INTO ws_override(id,owner,kb_id,question,wrong_answer,proposed_answer,"
                "approved_answer,source_note,status,synced_to_rag,queued_for_finetune,created_at,approved_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(ov["id"]), owner, str(ov.get("kb_id") or ""), str(ov.get("question") or ""),
                    str(ov.get("wrong_answer") or ""), str(ov.get("proposed_answer") or ""),
                    str(ov.get("approved_answer") or ""), str(ov.get("source_note") or ""),
                    str(ov.get("status") or "approved"), int(ov.get("synced_to_rag") or 1),
                    int(ov.get("queued_for_finetune") or 0),
                    str(ov.get("created_at") or store_mod._now()),  # noqa: SLF001
                    str(ov.get("approved_at") or store_mod._now()),  # noqa: SLF001
                ),
            )
        def_model = str(bundle.get("default_model") or "").strip()
        if def_model:
            con.execute(
                "INSERT OR IGNORE INTO ws_setting(owner,default_model,mode,updated_at) VALUES(?,?,?,?)",
                (owner, def_model, "beginner", store_mod._now()),  # noqa: SLF001
            )
        key_val = _hash_key(api_key) if api_key else f"sha256_id:{did}"
        allowed_orig = str(bundle.get("allowed_origins") or "")
        con.execute(
            "INSERT OR REPLACE INTO ws_deploy(id,owner,assistant_id,api_key,status,calls,last_error,allowed_origins,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (did, owner, aid, key_val, status, int(row.get("calls") or 0), "", allowed_orig, store_mod._now()),  # noqa: SLF001
        )
        con.commit()
    finally:
        con.close()

    return {
        "id": did,
        "owner": owner,
        "assistant_id": aid,
        "status": status,
        "allowed_origins": allowed_orig,
        "calls": int(row.get("calls") or 0),
    }


def resolve_by_key_and_hydrate(api_key: str, store_mod: Any) -> dict[str, Any] | None | bool:
    cfg = _public_rest_config()
    if not cfg or not api_key:
        return None
    base_url, apikey = cfg
    ck = _cache_key("key", api_key, base_url, store_mod)
    if hit := _cache_get(ck):
        return hit
    try:
        r = _http_session(base_url).post(
            f"{base_url}/rest/v1/rpc/resolve_public_deployment_by_key",
            headers={"apikey": apikey, "Authorization": f"Bearer {apikey}", "Content-Type": "application/json"},
            json={"p_api_key": api_key},
            timeout=8,
        )
        if r.status_code != 200:
            return False  # transport/HTTP error: caller may fall back to local cache
        if not r.content:
            return None
        rows = r.json()
        if isinstance(rows, list) and rows:
            row = _hydrate_resolved(rows[0], store_mod, api_key=api_key)
            _cache_put(ck, row)
            return row
        return None
    except Exception:
        return False


def resolve_by_id_and_hydrate(app_id: str, store_mod: Any) -> dict[str, Any] | None | bool:
    cfg = _public_rest_config()
    if not cfg or not app_id:
        return None
    base_url, apikey = cfg
    ck = _cache_key("id", app_id, base_url, store_mod)
    if hit := _cache_get(ck):
        return hit
    try:
        r = _http_session(base_url).post(
            f"{base_url}/rest/v1/rpc/resolve_public_deployment_by_id",
            headers={"apikey": apikey, "Authorization": f"Bearer {apikey}", "Content-Type": "application/json"},
            json={"p_app_id": app_id},
            timeout=8,
        )
        if r.status_code != 200:
            return False  # transport/HTTP error: caller may fall back to local cache
        if not r.content:
            return None
        rows = r.json()
        if isinstance(rows, list) and rows:
            row = _hydrate_resolved(rows[0], store_mod)
            _cache_put(ck, row)
            return row
        return None
    except Exception:
        return False


def record_call(app_id: str, last_error: str = "") -> None:
    cfg = _public_rest_config()
    if not cfg or not app_id:
        return
    base_url, apikey = cfg
    try:
        _http_session(base_url).post(
            f"{base_url}/rest/v1/rpc/record_public_deployment_call",
            headers={"apikey": apikey, "Authorization": f"Bearer {apikey}", "Content-Type": "application/json"},
            json={"p_app_id": app_id, "p_last_error": str(last_error or "")[:300]},
            timeout=5,
        )
    except Exception:
        pass
