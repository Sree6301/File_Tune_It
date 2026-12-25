"""Owner CRM API — aggregate users, trained models, training runs, datasets, workspace, feedback and activity.

Read-only aggregation for the owner/admin console (`/admin`). Authentication mirrors
`/api/v3/admin`: a valid `X-Admin-Token`, an admin-role account, or an email listed in
`KAVERI_ADMIN_EMAILS`. Never returns passwords, tokens, prompts, dataset rows, API keys or raw logs.
"""
from __future__ import annotations

import base64
import csv
import datetime as _dt
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import time
import urllib.parse
import urllib.request
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import Response

router = APIRouter(prefix="/api/admin", tags=["owner-crm"])

# Tables aggregated for the owner console. Keys are the API names.
_V3_TABLES = {
    "projects": "v3_projects",
    "datasets": "v3_user_datasets",
    "training_runs": "v3_training_runs",
    "models": "v3_models",
    "evaluations": "v3_evaluations",
    "autopilot_runs": "v3_autopilot_runs",
    "activity": "v3_activity",
    "approvals": "v3_approvals",
    "notifications": "v3_notifications",
}
_WS_TABLES = {
    "knowledge_bases": "ws_kb",
    "documents": "ws_doc",
    "assistants": "ws_assistant",
    "agents": "ws_agent",
    "workflows": "ws_workflow",
    "deployments": "ws_deploy",
    "workspace_runs": "ws_run",
    "workspace_evals": "ws_eval",
    "feedback": "ws_feedback",
}
# v3_models.status values that mean "trained and downloadable".
_TRAINED_STATUSES = {"ready", "trained", "verified", "published", "completed"}


# ── auth ────────────────────────────────────────────────────────────────────
# Two layers:
#   1. The static KAVERI_ADMIN_TOKEN is only a *bootstrap* secret (sent to POST /api/admin/session,
#      never stored in the browser). It is also still accepted directly for CLI/API compatibility.
#   2. POST /api/admin/session exchanges a valid bootstrap credential (admin token or admin account)
#      for a fresh, signed, short-lived admin session token (default 8 h, one new jti per login).
#      The CRM UI keeps only this temporary token in sessionStorage; it expires on its own and is
#      invalidated immediately if KAVERI_ADMIN_TOKEN is rotated (the signing key derives from it).
_ADMIN_SESSION_PREFIX = "kavadm.v1."
_ADMIN_SESSION_DEFAULT_TTL = 8 * 3600


def _admin_session_secret() -> bytes:
    base = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
    return hashlib.sha256(("kaveri-admin-session:" + base).encode("utf-8")).digest()


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_dec(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def mint_admin_session(email: str = "", ttl_seconds: int | None = None) -> dict[str, Any]:
    """Issue a fresh signed admin session token. One new token (and jti) per call."""
    configured = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
    if not configured:
        raise HTTPException(status_code=503, detail="Admin sessions are not configured on this server (KAVERI_ADMIN_TOKEN missing).")
    if ttl_seconds is None:
        raw_ttl = (os.environ.get("KAVERI_ADMIN_SESSION_TTL_SEC") or "").strip()
        try:
            ttl = int(raw_ttl) if raw_ttl else _ADMIN_SESSION_DEFAULT_TTL
        except ValueError:
            ttl = _ADMIN_SESSION_DEFAULT_TTL
        ttl = max(300, min(ttl, 7 * 86400))
    else:
        ttl = int(ttl_seconds)
    now = int(time.time())
    payload = {"sub": (email or "admin-token").strip().lower() or "admin-token", "role": "admin", "typ": "admin_session",
               "iat": now, "exp": now + ttl, "jti": secrets.token_hex(8)}
    body = _b64u(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u(hmac.new(_admin_session_secret(), (_ADMIN_SESSION_PREFIX + body).encode("ascii"), hashlib.sha256).digest())
    return {
        "token": _ADMIN_SESSION_PREFIX + body + "." + sig,
        "token_type": "admin_session",
        "viewer": payload["sub"],
        "expires_at": _dt.datetime.fromtimestamp(payload["exp"], _dt.timezone.utc).isoformat(),
        "expires_in": ttl,
        "jti": payload["jti"],
    }


def verify_admin_session(token: str) -> dict[str, Any] | None:
    """Return the payload for a valid, unexpired admin session token, else None."""
    try:
        configured = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
        if not configured:
            return None
        tok = (token or "").strip()
        if not tok.startswith(_ADMIN_SESSION_PREFIX):
            return None
        body, sig = tok[len(_ADMIN_SESSION_PREFIX):].rsplit(".", 1)
        expected = _b64u(hmac.new(_admin_session_secret(), (_ADMIN_SESSION_PREFIX + body).encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(_b64u_dec(body).decode("utf-8"))
        if not isinstance(payload, dict) or payload.get("typ") != "admin_session" or payload.get("role") != "admin":
            return None
        if int(payload.get("exp") or 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def require_admin(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> dict[str, str]:
    configured = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
    # 1) bootstrap static token (CLI / API / one-time sign-in exchange)
    if x_admin_token and configured and hmac.compare_digest(x_admin_token.strip(), configured):
        return {"email": (os.environ.get("KAVERI_ADMIN_EMAIL") or "admin-token").strip().lower(), "role": "admin", "org": "KaveriAdmin", "via": "token"}
    # 2) per-login temporary admin session token (fails closed if KAVERI_ADMIN_TOKEN is unset)
    raw = ""
    if authorization and authorization.lower().startswith("bearer "):
        raw = authorization.split(" ", 1)[1].strip()
        if raw.startswith(_ADMIN_SESSION_PREFIX):
            if not configured:
                raise HTTPException(status_code=503, detail="Admin authentication is not configured on this server.", headers={"WWW-Authenticate": "Bearer"})
            payload = verify_admin_session(raw)
            if payload:
                return {"email": str(payload.get("sub") or "admin-session").lower(), "role": "admin", "org": "KaveriAdmin",
                        "via": "admin_session", "exp": str(payload.get("exp") or ""), "jti": str(payload.get("jti") or "")}
            raise HTTPException(status_code=401, detail="Admin session expired or invalid — sign in again.", headers={"WWW-Authenticate": "Bearer"})
    # 3) admin-role account / KAVERI_ADMIN_EMAILS (unchanged)
    from v3_router import _require_v3_admin
    return _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)


# ── small helpers ───────────────────────────────────────────────────────────
def _dbm():
    import db
    return db


def _ws():
    import workspace_store
    return workspace_store


def _ensure_tables() -> None:
    try:
        import v3_autopilot
        v3_autopilot.ensure_tables()
    except Exception:
        pass


def _q(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    try:
        db = _dbm()
        db.init_db()
        with db.get_db() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]
    except Exception:
        return []


def _ws_conn() -> sqlite3.Connection:
    ws = _ws()
    path = ws.db_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    con = sqlite3.connect(path, timeout=15)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(ws.SCHEMA)
        con.commit()
    except Exception:
        pass
    return con


def _ws_q(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    con = None
    try:
        con = _ws_conn()
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    except Exception:
        return []
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _to_epoch(v: Any) -> float:
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        pass
    try:
        return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _to_iso(v: Any) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        try:
            return _dt.datetime.fromtimestamp(float(v), _dt.timezone.utc).isoformat()
        except Exception:
            return ""
    s = str(v)
    ep = _to_epoch(s)
    if ep and ("T" not in s and "-" not in s):
        return _dt.datetime.fromtimestamp(ep, _dt.timezone.utc).isoformat()
    return s


def _parse_json(raw: Any, default: Any) -> Any:
    try:
        if isinstance(raw, (dict, list)):
            return raw
        out = json.loads(raw or "")
        return out if isinstance(out, type(default)) else default
    except Exception:
        return default


def _clean_email(v: Any) -> str:
    return str(v or "").strip().lower()


def _initials(email: str) -> str:
    name = email.split("@")[0] if "@" in email else email
    parts = [p for p in name.replace("_", ".").replace("-", ".").split(".") if p][:2]
    return "".join(p[0].upper() for p in parts) or "?"


def _model_public(m: dict[str, Any], org: str = "") -> dict[str, Any]:
    manifest = _parse_json(m.get("sha256_manifest_json"), {})
    files = list(manifest.keys()) if isinstance(manifest, dict) else []
    weights = [f for f in files if f.lower().endswith((".safetensors", ".bin", ".gguf", ".pt", ".pth"))]
    ad = str(m.get("artifact_dir") or "")
    return {
        "id": m.get("id"),
        "owner_email": _clean_email(m.get("owner_email")),
        "org": org,
        "name": m.get("name") or "",
        "base_model_id": m.get("base_model_id") or "",
        "hf_repo_id": m.get("hf_repo_id") or "",
        "status": str(m.get("status") or ""),
        "run_id": m.get("run_id") or "",
        "project_id": m.get("project_id") or "",
        "created_at": _to_iso(m.get("created_at")),
        "updated_at": _to_iso(m.get("updated_at")),
        "files": len(files),
        "weights": len(weights),
        "weight_names": weights[:8],
        "artifact_present": bool(ad and os.path.isdir(ad)),
        "published_url": m.get("published_url") or "",
    }


def _run_public(r: dict[str, Any], org: str = "") -> dict[str, Any]:
    arts = _parse_json(r.get("artifacts_json"), {})
    return {
        "id": r.get("id"),
        "owner_email": _clean_email(r.get("owner_email")),
        "org": org,
        "output_model_name": r.get("output_model_name") or "",
        "base_model_id": r.get("base_model_id") or "",
        "preset": r.get("preset") or "",
        "dataset_id": r.get("dataset_id") or "",
        "status": str(r.get("status") or ""),
        "progress": int(r.get("progress") or 0),
        "kaggle_kernel_ref": r.get("kaggle_kernel_ref") or "",
        "error_message": _redact_admin_text(r.get("error_message"), 200),
        "artifact_files": len(arts.get("files") or []) if isinstance(arts, dict) else 0,
        "weights": len(arts.get("weights") or []) if isinstance(arts, dict) else 0,
        "model_id": (arts.get("model_id") if isinstance(arts, dict) else "") or "",
        "created_at": _to_iso(r.get("created_at")),
        "updated_at": _to_iso(r.get("updated_at")),
    }


def _dataset_public(d: dict[str, Any], org: str = "") -> dict[str, Any]:
    return {
        "id": d.get("id"),
        "owner_email": _clean_email(d.get("owner_email")),
        "org": org,
        "name": d.get("name") or "",
        "source": d.get("source") or "",
        "source_ref": d.get("source_ref") or "",
        "row_count": int(d.get("row_count") or 0),
        "size_bytes": int(d.get("size_bytes") or 0),
        "status": str(d.get("status") or ""),
        "pii_redacted": int(d.get("pii_redacted") or 0),
        "duplicates_removed": int(d.get("duplicates_removed") or 0),
        "created_at": _to_iso(d.get("created_at")),
    }


def _feedback_public(f: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f.get("id"),
        "owner_email": _clean_email(f.get("owner")),
        "kind": f.get("kind") or "feedback",
        "message": f.get("message") or "",
        "page": f.get("page") or "",
        "created_at": _to_iso(f.get("created_at")),
    }


_ADMIN_SECRET_PATTERNS = re.compile(
    r"(?:hf_[A-Za-z0-9]{10,}|KGAT_[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{10,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|"
    r"Bearer\s+[A-Za-z0-9._-]{12,})",
    re.IGNORECASE,
)


def _redact_admin_text(raw: Any, max_len: int = 160) -> str:
    txt = str(raw or "")
    if not txt:
        return ""
    return _ADMIN_SECRET_PATTERNS.sub("[REDACTED]", txt)[:max_len]


def _user_public(u: dict[str, Any]) -> dict[str, Any]:
    email = _clean_email(u.get("email"))
    return {
        "email": email,
        "initials": _initials(email),
        "org": u.get("org") or "",
        "role": u.get("role") or "user",
        "source": u.get("source") or "",
        "created_at": _to_iso(u.get("created_at")),
        "created_epoch": _to_epoch(u.get("created_at")),
        "last_login": _to_iso(u.get("last_login")),
        "last_login_epoch": _to_epoch(u.get("last_login")),
        "email_verified": bool(u.get("email_verified")),
    }


# ── Supabase durable cloud aggregation (strict DPDP metadata-only projection) ─
_DPDP_COMPLIANCE_SUMMARY: dict[str, Any] = {
    "act": "DPDP Act 2023 (India)",
    "stored_categories": [
        "Account identity (email, optional org/name, role)",
        "Projects, model configurations & run status telemetry",
        "Dataset metadata & scrubbed private storage references",
        "Voluntary beta feedback, ratings & privacy-safe audit events",
    ],
    "excluded_categories": [
        "Plaintext passwords (salted auth hash only)",
        "Provider API keys / HF / Kaggle / LLM tokens",
        "Raw uploaded dataset rows or file contents",
        "Raw chat prompts, private model weights or ad-tracking IDs",
    ],
    "erasure_supported": True,
    "vault_encrypted": True,
    "cross_border_region": "ap-northeast-1 (Tokyo, Japan)",
}


def _sb_url() -> str:
    return (
        os.environ.get("KAVERI_SUPABASE_URL")
        or os.environ.get("SUPABASE_URL")
        or ""
    ).strip().rstrip("/")


def _sb_service_cfg() -> tuple[str, str]:
    url = _sb_url()
    key = (
        os.environ.get("KAVERI_SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or ""
    ).strip()
    return (url, key) if (url and key) else ("", "")


def _sb_get_rows(
    sb_url: str,
    service_key: str,
    table: str,
    select: str,
    order: str = "",
    limit: int = 500,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Read-only PostgREST fetch with strict timeout; returns (rows, ok, sanitized_error)."""
    if not (sb_url and service_key):
        return [], False, "missing_config"
    params: dict[str, str] = {"select": select, "limit": str(max(1, min(int(limit), 1000)))}
    if order:
        params["order"] = order
    req_url = f"{sb_url}/rest/v1/{urllib.parse.quote(table)}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        req_url,
        method="GET",
        headers={
            "apikey": service_key,
            "Authorization": f"Bearer {service_key}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
            if isinstance(data, list):
                return data, True, ""
            return [], False, f"{table}: invalid payload"
    except Exception as exc:
        code = getattr(exc, "code", None)
        return [], False, (f"{table}: HTTP {code}" if code else f"{table}: unreachable")


def _sb_beta_metrics(sb_url: str) -> dict[str, Any]:
    """Fetch non-PII live cohort counts from the Edge Function when Supabase URL is configured."""
    if not sb_url:
        return {}
    req = urllib.request.Request(
        f"{sb_url}/functions/v1/kaveri-v2-api/api/beta/metrics",
        method="GET",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _merge_supabase_cloud(
    users: list[dict[str, Any]],
    orgs: dict[str, str],
    v3: dict[str, list[dict[str, Any]]],
    ws: dict[str, list[dict[str, Any]]],
    sb_url: str,
    service_key: str,
) -> tuple[bool, str]:
    """Merge durable Supabase Postgres metadata (zero secrets / zero raw content) into CRM data."""
    profiles, ok_prof, err_prof = _sb_get_rows(
        sb_url,
        service_key,
        "profiles",
        "id,email,full_name,onboarding_done,created_at,updated_at",
        order="created_at.desc",
        limit=500,
    )
    if not ok_prof:
        return False, err_prof or "profiles query failed"
    projects, _ok1, _e1 = _sb_get_rows(
        sb_url,
        service_key,
        "projects",
        "id,owner_id,name,status,created_at",
        order="created_at.desc",
        limit=500,
    )
    datasets, _ok2, _e2 = _sb_get_rows(
        sb_url,
        service_key,
        "datasets",
        "id,owner_id,project_id,name,source,hf_dataset_id,row_count,size_bytes,created_at",
        order="created_at.desc",
        limit=500,
    )
    training_jobs, _ok3, _e3 = _sb_get_rows(
        sb_url,
        service_key,
        "training_jobs",
        "id,owner_id,project_id,config_id,dataset_id,status,error,gate_results,started_at,finished_at,created_at",
        order="created_at.desc",
        limit=500,
    )
    model_cfgs, _ok4, _e4 = _sb_get_rows(
        sb_url,
        service_key,
        "model_configurations",
        "id,owner_id,project_id,base_model_id,method,epochs,extra,created_at",
        order="created_at.desc",
        limit=500,
    )
    eval_rows, _ok5, _e5 = _sb_get_rows(
        sb_url,
        service_key,
        "evaluation_results",
        "id,owner_id,job_id,created_at",
        order="created_at.desc",
        limit=500,
    )
    # Strict non-secret projection: NEVER request hf_secret_id, kaggle_secret_id, llm_secret_id, or any token.
    creds, _ok6, _e6 = _sb_get_rows(
        sb_url,
        service_key,
        "user_credentials",
        "owner_id,hf_username,kaggle_username,updated_at",
        limit=500,
    )
    audits, _ok7, _e7 = _sb_get_rows(
        sb_url,
        service_key,
        "audit_records",
        "id,owner_id,action,entity,entity_id,meta,created_at",
        order="created_at.desc",
        limit=500,
    )

    uid_to_email: dict[str, str] = {}
    seen_users = {_clean_email(u.get("email")) for u in users}
    for p in profiles:
        uid = str(p.get("id") or "").strip()
        email = _clean_email(p.get("email"))
        if uid and email:
            uid_to_email[uid] = email
        if not email or email in seen_users:
            continue
        seen_users.add(email)
        org = str(p.get("full_name") or "").strip()
        orgs[email] = org
        users.append(_user_public({
            "email": email,
            "org": org,
            "role": "user",
            "source": "supabase_cloud",
            "created_at": p.get("created_at"),
            "last_login": p.get("updated_at") or p.get("created_at"),
            "email_verified": bool(p.get("onboarding_done")),
        }))

    def _owner_email(oid: Any) -> str:
        s = str(oid or "").strip()
        return uid_to_email.get(s, f"cloud:{s[:8]}@unknown" if s else "")

    seen_proj = {str(x.get("id") or "") for x in v3["projects"]}
    for r in projects:
        rid = str(r.get("id") or "")
        if rid and rid in seen_proj:
            continue
        seen_proj.add(rid)
        v3["projects"].append({
            "id": rid,
            "owner_email": _owner_email(r.get("owner_id")),
            "name": str(r.get("name") or ""),
            "status": str(r.get("status") or "active"),
            "created_at": r.get("created_at"),
        })

    seen_ds = {str(x.get("id") or "") for x in v3["datasets"]}
    for r in datasets:
        rid = str(r.get("id") or "")
        if rid and rid in seen_ds:
            continue
        seen_ds.add(rid)
        v3["datasets"].append({
            "id": rid,
            "owner_email": _owner_email(r.get("owner_id")),
            "project_id": str(r.get("project_id") or ""),
            "name": str(r.get("name") or ""),
            "source": str(r.get("source") or "upload"),
            "source_ref": str(r.get("hf_dataset_id") or ""),
            "row_count": int(r.get("row_count") or 0),
            "size_bytes": int(r.get("size_bytes") or 0),
            "status": "cleaned",
            "pii_redacted": 0,
            "duplicates_removed": 0,
            "created_at": r.get("created_at"),
        })

    cfg_map: dict[str, dict[str, Any]] = {}
    seen_models = {str(x.get("id") or "") for x in v3["models"]}
    for cfg in model_cfgs:
        cid = str(cfg.get("id") or "")
        extra = cfg.get("extra") if isinstance(cfg.get("extra"), dict) else {}
        if cid:
            cfg_map[cid] = cfg
        cname = str(extra.get("custom_model_name") or extra.get("hf_repo_id") or "").strip()
        if cname and cid not in seen_models:
            seen_models.add(cid)
            v3["models"].append({
                "id": cid,
                "owner_email": _owner_email(cfg.get("owner_id")),
                "project_id": str(cfg.get("project_id") or ""),
                "run_id": "",
                "name": cname,
                "base_model_id": str(cfg.get("base_model_id") or ""),
                "hf_repo_id": str(extra.get("hf_repo_id") or ""),
                "artifact_dir": "",
                "sha256_manifest_json": "{}",
                "published_url": str(extra.get("hf_url") or ""),
                "status": "configured",
                "created_at": cfg.get("created_at"),
                "updated_at": cfg.get("created_at"),
            })

    seen_runs = {str(x.get("id") or "") for x in v3["training_runs"]}
    for j in training_jobs:
        jid = str(j.get("id") or "")
        if jid and jid in seen_runs:
            continue
        seen_runs.add(jid)
        gr = j.get("gate_results") if isinstance(j.get("gate_results"), dict) else {}
        cfg = cfg_map.get(str(j.get("config_id") or ""), {})
        cfg_extra = cfg.get("extra") if isinstance(cfg.get("extra"), dict) else {}
        st = str(j.get("status") or "queued").lower()
        prog = 100 if st in ("succeeded", "completed") else (50 if st == "running" else 0)
        v3["training_runs"].append({
            "id": jid,
            "owner_email": _owner_email(j.get("owner_id")),
            "project_id": str(j.get("project_id") or ""),
            "dataset_id": str(j.get("dataset_id") or ""),
            "base_model_id": str(gr.get("base_model_id") or cfg.get("base_model_id") or ""),
            "output_model_name": str(cfg_extra.get("custom_model_name") or gr.get("hf_repo_id") or jid[:12]),
            "preset": str(gr.get("method") or cfg.get("method") or ""),
            "kaggle_kernel_ref": str(gr.get("kaggle_ref") or ""),
            "status": "completed" if st == "succeeded" else st,
            "progress": prog,
            "error_message": _redact_admin_text(j.get("error"), 160),
            "artifacts_json": "{}",
            "created_at": j.get("started_at") or j.get("created_at"),
            "updated_at": j.get("finished_at") or j.get("created_at"),
        })

    seen_evals = {str(x.get("id") or "") for x in v3["evaluations"]}
    for ev in eval_rows:
        eid = str(ev.get("id") or "")
        if eid and eid in seen_evals:
            continue
        seen_evals.add(eid)
        v3["evaluations"].append({
            "id": eid,
            "owner_email": _owner_email(ev.get("owner_id")),
            "created_at": ev.get("created_at"),
        })

    for c in creds:
        em = _owner_email(c.get("owner_id"))
        if not em:
            continue
        if str(c.get("hf_username") or "").strip():
            ws["providers"].append({
                "provider": "huggingface",
                "status": "connected",
                "model": "",
                "updated_at": c.get("updated_at"),
                "owner": em,
            })
        if str(c.get("kaggle_username") or "").strip():
            ws["providers"].append({
                "provider": "kaggle",
                "status": "connected",
                "model": "",
                "updated_at": c.get("updated_at"),
                "owner": em,
            })

    seen_fb = {str(x.get("id") or "") for x in ws["feedback"]}
    seen_act = {str(x.get("id") or "") for x in v3["activity"]}
    for a in audits:
        aid = str(a.get("id") or "")
        ent = str(a.get("entity") or "").lower()
        act = str(a.get("action") or "")
        meta = a.get("meta") if isinstance(a.get("meta"), dict) else {}
        ts = a.get("created_at")
        if ent == "beta_feedback":
            if aid in seen_fb:
                continue
            seen_fb.add(aid)
            rating = meta.get("rating")
            note = str(meta.get("bug_note") or meta.get("feature_request") or meta.get("quote") or "").strip()[:300]
            disp = str(meta.get("display_name") or "").strip()[:40]
            ehash = str(meta.get("email_hash") or "")[:10]
            owner_lbl = _owner_email(a.get("owner_id")) if a.get("owner_id") else (disp or (f"beta-{ehash}" if ehash else "beta-tester"))
            role = str(meta.get("role") or "beta").strip()[:32]
            msg = f"[{rating}/5 · {role}] {note}" if rating is not None else note
            ws["feedback"].append({
                "id": aid,
                "owner": owner_lbl,
                "kind": "beta_feedback",
                "page": "beta",
                "message": msg or f"Rating {rating}/5",
                "created_at": ts,
            })
        else:
            if aid in seen_act:
                continue
            seen_act.add(aid)
            owner_lbl = _owner_email(a.get("owner_id")) if a.get("owner_id") else ("beta_signup" if ent == "beta_signup" else "system")
            safe_detail = str(meta.get("role") or meta.get("provider") or ent or "")[:80]
            v3["activity"].append({
                "id": aid,
                "owner_email": owner_lbl,
                "ts": ts,
                "category": "security" if "BLOCK" in act or "VAULT" in act else ("beta" if ent == "beta_signup" else "cloud"),
                "action": act[:64],
                "target_type": ent[:32],
                "target_id": str(a.get("entity_id") or "")[:24],
                "status": "ok",
                "detail": safe_detail,
            })
    return True, ""


def _build_db_diagnostic(storage_mode: str, storage_detail: str = "") -> dict[str, Any]:
    checked_at = _now().isoformat()
    if storage_mode == "supabase_postgres_durable":
        return {
            "status": "connected",
            "engine": "supabase_postgres",
            "last_checked_at": checked_at,
            "rls_protection": "server-side only (no service key sent to browser)",
            "detail": "Connected to durable Supabase Postgres metadata endpoint.",
        }
    if storage_mode == "supabase_connection_error":
        return {
            "status": "disconnected",
            "engine": "supabase_postgres",
            "last_checked_at": checked_at,
            "rls_protection": "server-side only",
            "detail": _redact_admin_text(storage_detail or "Supabase query failed", 140),
        }
    engine = "ephemeral_sqlite_tmp" if storage_mode == "ephemeral_sqlite_tmp" else "sqlite_local"
    return {
        "status": "status_unavailable",
        "engine": engine,
        "last_checked_at": checked_at,
        "rls_protection": "per-owner SQLite scoping",
        "detail": "Cloud database status unavailable on this host; operating on local/ephemeral SQLite store.",
    }


def _probe_db_diagnostic() -> dict[str, Any]:
    sb_url, sb_svc_key = _sb_service_cfg()
    if sb_url and sb_svc_key:
        _rows_p, ok_p, err_p = _sb_get_rows(sb_url, sb_svc_key, "profiles", "id", limit=1)
        if ok_p:
            return _build_db_diagnostic("supabase_postgres_durable")
        return _build_db_diagnostic("supabase_connection_error", err_p or "Supabase query failed")
    mode = "ephemeral_sqlite_tmp" if (os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP")) else "sqlite_local"
    return _build_db_diagnostic(mode)


# ── dataset loader (all rows; small scale, read-only) ──────────────────────
def _load() -> dict[str, Any]:
    _ensure_tables()
    users = [_user_public(u) for u in _q("SELECT * FROM users ORDER BY rowid DESC")]
    orgs = {u["email"]: u["org"] for u in users}
    v3 = {k: _q(f"SELECT * FROM {tbl}") for k, tbl in _V3_TABLES.items()}
    ws = {k: _ws_q(f"SELECT * FROM {tbl}") for k, tbl in _WS_TABLES.items()}
    ws["providers"] = _ws_q("SELECT provider, status, model, updated_at, owner FROM ws_provider")
    ws["chunks"] = _ws_q("SELECT owner, COUNT(*) AS n FROM ws_chunk GROUP BY owner")
    ws["deploy_safe"] = [
        {"id": d.get("id"), "owner": d.get("owner"), "assistant_id": d.get("assistant_id"),
         "status": d.get("status"), "calls": int(d.get("calls") or 0), "created_at": d.get("created_at")}
        for d in ws["deployments"]
    ]
    ws["deployments"] = ws["deploy_safe"]

    storage_mode = "ephemeral_sqlite_tmp" if (os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP")) else "sqlite_local"
    storage_detail = ""
    sb_url, sb_svc_key = _sb_service_cfg()
    if sb_url and sb_svc_key:
        ok_sb, err_sb = _merge_supabase_cloud(users, orgs, v3, ws, sb_url, sb_svc_key)
        if ok_sb:
            storage_mode = "supabase_postgres_durable"
        else:
            storage_mode = "supabase_connection_error"
            storage_detail = err_sb or "Supabase query failed"
    cloud_beta = _sb_beta_metrics(_sb_url())

    return {
        "users": users,
        "orgs": orgs,
        "v3": v3,
        "ws": ws,
        "storage_mode": storage_mode,
        "storage_detail": storage_detail,
        "db_diagnostic": _build_db_diagnostic(storage_mode, storage_detail),
        "cloud_beta": cloud_beta,
        "dpdp_compliance": _DPDP_COMPLIANCE_SUMMARY,
    }


def _sum_by(rows: list[dict[str, Any]], key: str, val_key: str = "n") -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[_clean_email(r.get(key))] = int(r.get(val_key) or 0)
    return out


def _group_count(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        k = _clean_email(r.get(key))
        out[k] = out.get(k, 0) + 1
    return out


def _workspace_maps(ws: dict[str, Any]) -> dict[str, dict[str, int]]:
    maps = {name: _group_count(ws[name], "owner") for name in _WS_TABLES}
    maps["chunks"] = _sum_by(ws.get("chunks") or [], "owner")
    return maps


def _user_metrics(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-user aggregate used by both the CRM list and the user profile view."""
    v3 = data["v3"]
    ws = data["ws"]
    wsm = _workspace_maps(ws)
    maps = {
        "projects": _group_count(v3["projects"], "owner_email"),
        "datasets": _group_count(v3["datasets"], "owner_email"),
        "training_runs": _group_count(v3["training_runs"], "owner_email"),
        "models": _group_count(v3["models"], "owner_email"),
        "evaluations": _group_count(v3["evaluations"], "owner_email"),
        "autopilot_runs": _group_count(v3["autopilot_runs"], "owner_email"),
        "activity_events": _group_count(v3["activity"], "owner_email"),
        "approvals": _group_count(v3["approvals"], "owner_email"),
        "notifications": _group_count(v3["notifications"], "owner_email"),
    }
    trained = _group_count([m for m in v3["models"] if str(m.get("status") or "").lower() in _TRAINED_STATUSES], "owner_email")
    runs_completed = _group_count([r for r in v3["training_runs"] if str(r.get("status") or "").lower() in ("completed", "complete", "succeeded", "done")], "owner_email")
    runs_failed = _group_count([r for r in v3["training_runs"] if str(r.get("status") or "").lower() == "failed"], "owner_email")
    rows_total: dict[str, int] = {}
    for d in v3["datasets"]:
        e = _clean_email(d.get("owner_email"))
        rows_total[e] = rows_total.get(e, 0) + int(d.get("row_count") or 0)
    providers: dict[str, dict[str, int]] = {}
    for p in ws.get("providers") or []:
        e = _clean_email(p.get("owner"))
        prov = str(p.get("provider") or "")
        if not prov:
            continue
        cur = providers.setdefault(e, {})
        if str(p.get("status") or "").lower() == "connected":
            cur[prov] = 1
    last: dict[str, float] = {}

    def bump(e: str, ts: Any) -> None:
        ep = _to_epoch(ts)
        if ep > last.get(e, 0):
            last[e] = ep

    for u in data["users"]:
        bump(u["email"], u.get("last_login_epoch") or u.get("last_login"))
    for a in v3["activity"]:
        bump(_clean_email(a.get("owner_email")), a.get("ts"))
    for k in ws["knowledge_bases"]:
        bump(_clean_email(k.get("owner")), k.get("created_at"))
    for r in ws["workspace_runs"]:
        bump(_clean_email(r.get("owner")), r.get("created_at"))
    for f in ws["feedback"]:
        bump(_clean_email(f.get("owner")), f.get("created_at"))
    for m in v3["models"]:
        bump(_clean_email(m.get("owner_email")), m.get("created_at"))
        bump(_clean_email(m.get("owner_email")), m.get("updated_at"))
    for r in v3["training_runs"]:
        bump(_clean_email(r.get("owner_email")), r.get("updated_at") or r.get("created_at"))
    for d in v3["datasets"]:
        bump(_clean_email(d.get("owner_email")), d.get("created_at"))

    out: dict[str, dict[str, Any]] = {}
    for u in data["users"]:
        e = u["email"]
        counts = {k: maps[k].get(e, 0) for k in maps}
        counts.update({
            "knowledge_bases": wsm["knowledge_bases"].get(e, 0),
            "documents": wsm["documents"].get(e, 0),
            "chunks": wsm["chunks"].get(e, 0),
            "assistants": wsm["assistants"].get(e, 0),
            "agents": wsm["agents"].get(e, 0),
            "workflows": wsm["workflows"].get(e, 0),
            "deployments": wsm["deployments"].get(e, 0),
            "workspace_runs": wsm["workspace_runs"].get(e, 0),
            "workspace_evals": wsm["workspace_evals"].get(e, 0),
            "feedback": wsm["feedback"].get(e, 0),
        })
        counts["models_trained"] = trained.get(e, 0)
        counts["training_runs_completed"] = runs_completed.get(e, 0)
        counts["training_runs_failed"] = runs_failed.get(e, 0)
        counts["dataset_rows"] = rows_total.get(e, 0)
        counts["providers_connected"] = len(providers.get(e, {}))
        out[e] = {
            "counts": counts,
            "providers": sorted(providers.get(e, {}).keys()),
            "last_activity": _to_iso(last[e]) if last.get(e) else "",
            "last_activity_epoch": last.get(e, 0.0),
        }
    return out


def _status_for(joined_epoch: float, last_epoch: float, now_epoch: float) -> str:
    if joined_epoch and now_epoch - joined_epoch <= 7 * 86400:
        return "new"
    if last_epoch and now_epoch - last_epoch <= 7 * 86400:
        return "active"
    if last_epoch and now_epoch - last_epoch <= 30 * 86400:
        return "idle"
    if not last_epoch:
        return "never_active"
    return "dormant"


def _user_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = _user_metrics(data)
    now = _now().timestamp()
    rows = []
    for u in data["users"]:
        m = metrics.get(u["email"], {"counts": {}, "providers": [], "last_activity": "", "last_activity_epoch": 0.0})
        joined = u["created_epoch"]
        last = m["last_activity_epoch"] or u["last_login_epoch"] or 0.0
        rows.append({
            **u,
            "counts": m["counts"],
            "providers": m["providers"],
            "last_activity": m["last_activity"] or u["last_login"],
            "last_activity_epoch": last,
            "status": _status_for(joined, last, now),
            "days_since_active": round((now - last) / 86400, 1) if last else None,
        })
    rows.sort(key=lambda r: (r["last_activity_epoch"] or r["created_epoch"] or 0), reverse=True)
    return rows


def _timeline(data: dict[str, Any], email: str = "", category: str = "", limit: int = 120) -> list[dict[str, Any]]:
    v3 = data["v3"]
    ws = data["ws"]
    orgs = data["orgs"]
    ev: list[dict[str, Any]] = []

    def add(owner: Any, ts: Any, cat: str, action: str, target: str = "", target_id: str = "", status: str = "ok", detail: str = "") -> None:
        e = _clean_email(owner)
        if email and e != email:
            return
        if category and cat != category:
            return
        ev.append({
            "ts": _to_epoch(ts), "time": _to_iso(ts), "email": e, "initials": _initials(e),
            "org": orgs.get(e, ""), "category": cat, "action": action,
            "target": target, "target_id": str(target_id or ""), "status": status, "detail": detail,
        })

    for a in v3["activity"]:
        meta = _parse_json(a.get("meta_json"), {})
        detail = ""
        if isinstance(meta, dict) and meta:
            detail = ", ".join(f"{k}={v}" for k, v in list(meta.items())[:4])[:160]
        add(a.get("owner_email"), a.get("ts"), str(a.get("category") or "activity"), str(a.get("action") or ""),
            str(a.get("target_type") or ""), a.get("target_id") or "", str(a.get("status") or "ok"), detail)
    for m in v3["models"]:
        add(m.get("owner_email"), m.get("created_at"), "model", "Model saved", "model", m.get("id") or "",
            "ok", f"{m.get('name')} · {m.get('base_model_id')}")
    for r in v3["training_runs"]:
        add(r.get("owner_email"), r.get("created_at"), "training", "Training run started", "run", r.get("id") or "",
            str(r.get("status") or "queued"), f"{r.get('output_model_name')} · {r.get('base_model_id')}")
    for d in v3["datasets"]:
        add(d.get("owner_email"), d.get("created_at"), "data", "Dataset added", "dataset", d.get("id") or "",
            str(d.get("status") or "uploaded"), f"{d.get('name')} · {d.get('row_count')} rows")
    for f in v3["evaluations"]:
        add(f.get("owner_email"), f.get("created_at"), "evaluation", "Evaluation run", "evaluation", f.get("id") or "",
            str(f.get("status") or "queued"), f"{f.get('base_model_id')} vs {f.get('candidate_model_id')}")
    for k in ws["knowledge_bases"]:
        add(k.get("owner"), k.get("created_at"), "workspace", "Knowledge base created", "kb", k.get("id") or "", "ok", str(k.get("name") or ""))
    for r in ws["workspace_runs"]:
        add(r.get("owner"), r.get("created_at"), "workspace", f"Workspace {r.get('kind') or 'run'}", str(r.get("kind") or ""),
            r.get("id") or "", str(r.get("status") or "ok"), str(r.get("summary") or "")[:120])
    for f in ws["feedback"]:
        add(f.get("owner"), f.get("created_at"), "feedback", f"Feedback ({f.get('kind') or 'note'})", "feedback", f.get("id") or "", "ok", str(f.get("message") or "")[:160])
    for d in ws["deployments"]:
        add(d.get("owner"), d.get("created_at"), "deploy", "Assistant deployed", "app", d.get("id") or "", str(d.get("status") or "live"), f"{d.get('calls', 0)} calls")
    for p in v3["projects"]:
        add(p.get("owner_email"), p.get("created_at"), "project", "Project created", "project", p.get("id") or "", "ok", str(p.get("name") or ""))
    ev.sort(key=lambda x: x["ts"], reverse=True)
    return ev[: max(1, min(limit, 500))]


def _day_buckets(rows: list[dict[str, Any]], ts_getter, days: int = 14) -> list[dict[str, Any]]:
    today = _now().date()
    counts: dict[str, int] = {}
    for r in rows:
        ep = _to_epoch(ts_getter(r))
        if not ep:
            continue
        d = _dt.datetime.fromtimestamp(ep, _dt.timezone.utc).date().isoformat()
        counts[d] = counts.get(d, 0) + 1
    out = []
    for i in range(days - 1, -1, -1):
        d = (today - _dt.timedelta(days=i)).isoformat()
        out.append({"date": d, "label": d[5:], "count": counts.get(d, 0)})
    return out


def _overview(data: dict[str, Any]) -> dict[str, Any]:
    v3, ws, users = data["v3"], data["ws"], data["users"]
    now = _now().timestamp()
    user_rows = _user_rows(data)
    models = v3["models"]
    runs = v3["training_runs"]
    datasets = v3["datasets"]
    ws_runs = ws["workspace_runs"]
    activity_ts = [_to_epoch(a.get("ts")) for a in v3["activity"]]
    providers: dict[str, int] = {}
    for p in ws.get("providers") or []:
        if str(p.get("status") or "").lower() == "connected":
            k = str(p.get("provider") or "unknown")
            providers[k] = providers.get(k, 0) + 1
    kpis = {
        "users_total": len(users),
        "users_new_7d": sum(1 for u in users if u["created_epoch"] and now - u["created_epoch"] <= 7 * 86400),
        "users_active_7d": sum(1 for u in user_rows if u["last_activity_epoch"] and now - u["last_activity_epoch"] <= 7 * 86400),
        "admins": sum(1 for u in users if str(u.get("role") or "").lower() == "admin"),
        "models_total": len(models),
        "models_trained": sum(1 for m in models if str(m.get("status") or "").lower() in _TRAINED_STATUSES),
        "models_7d": sum(1 for m in models if now - _to_epoch(m.get("created_at")) <= 7 * 86400),
        "runs_total": len(runs),
        "runs_completed": sum(1 for r in runs if str(r.get("status") or "").lower() in ("completed", "complete", "succeeded", "done")),
        "runs_running": sum(1 for r in runs if str(r.get("status") or "").lower() in ("running", "queued", "pending", "starting")),
        "runs_failed": sum(1 for r in runs if str(r.get("status") or "").lower() == "failed"),
        "datasets_total": len(datasets),
        "datasets_cleaned": sum(1 for d in datasets if str(d.get("status") or "").lower() == "cleaned"),
        "dataset_rows": sum(int(d.get("row_count") or 0) for d in datasets),
        "projects_total": len(v3["projects"]),
        "evaluations_total": len(v3["evaluations"]),
        "autopilot_runs": len(v3["autopilot_runs"]),
        "knowledge_bases": len(ws["knowledge_bases"]),
        "documents": len(ws["documents"]),
        "chunks": sum(int(r.get("n") or 0) for r in ws.get("chunks") or []),
        "assistants": len(ws["assistants"]),
        "agents": len(ws["agents"]),
        "workflows": len(ws["workflows"]),
        "deployments": len(ws["deployments"]),
        "workspace_runs": len(ws_runs),
        "workspace_evals": len(ws["workspace_evals"]),
        "feedback_total": len(ws["feedback"]),
        "feedback_open_7d": sum(1 for f in ws["feedback"] if now - _to_epoch(f.get("created_at")) <= 7 * 86400),
        "activity_events": len(v3["activity"]),
        "activity_24h": sum(1 for t in activity_ts if t and now - t <= 86400),
    }
    return {
        "ok": True,
        "generated_at": _now().isoformat(),
        "storage_mode": data.get("storage_mode", "sqlite_local"),
        "storage_detail": data.get("storage_detail", ""),
        "db_diagnostic": data.get("db_diagnostic") or _build_db_diagnostic(data.get("storage_mode", "sqlite_local"), data.get("storage_detail", "")),
        "cloud_beta": data.get("cloud_beta") or {},
        "dpdp_compliance": data.get("dpdp_compliance") or _DPDP_COMPLIANCE_SUMMARY,
        "kpis": kpis,
        "traffic": _load_traffic(14),
        "providers_connected": providers,
        "signups_14d": _day_buckets(users, lambda u: u["created_epoch"], 14),
        "runs_14d": _day_buckets(runs, lambda r: r.get("created_at"), 14),
        "recent_users": user_rows[:6],
        "recent_models": [_model_public(m, data["orgs"].get(_clean_email(m.get("owner_email")), "")) for m in sorted(models, key=lambda m: _to_epoch(m.get("created_at")), reverse=True)[:6]],
        "recent_runs": [_run_public(r, data["orgs"].get(_clean_email(r.get("owner_email")), "")) for r in sorted(runs, key=lambda r: _to_epoch(r.get("updated_at") or r.get("created_at")), reverse=True)[:6]],
        "recent_feedback": [_feedback_public(f) for f in sorted(ws["feedback"], key=lambda f: _to_epoch(f.get("created_at")), reverse=True)[:5]],
    }


def _csv_safe(v: Any) -> str:
    s = str(v if v is not None else "")
    if s[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _csv_response(rows: list[dict[str, Any]], filename: str) -> Response:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_safe(v) for k, v in r.items()})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── endpoints ───────────────────────────────────────────────────────────────
@router.post("/session")
def admin_create_session(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
):
    """Exchange the bootstrap admin token (or an admin account) for a fresh, short-lived admin session token.

    Every call mints a new token with a new jti; the bootstrap token is never echoed back.
    """
    admin = require_admin(authorization=authorization, x_admin_token=x_admin_token)
    email = admin.get("email") or "admin-token"
    sess = mint_admin_session(email)
    return {"ok": True, "viewer": email, "issued_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), **sess}


@router.get("/session")
def admin_get_session(admin: dict[str, str] = Depends(require_admin)):
    """Describe the credential that authenticated this request (expiry for temporary sessions)."""
    exp = admin.get("exp") or ""
    expires_at = ""
    if exp:
        try:
            expires_at = _dt.datetime.fromtimestamp(int(exp), _dt.timezone.utc).isoformat()
        except Exception:
            expires_at = ""
    return {"ok": True, "viewer": admin.get("email", ""), "via": admin.get("via", "account"),
            "expires_at": expires_at, "bootstrap": admin.get("via") == "token"}


@router.get("/overview")
def admin_overview(admin: dict[str, str] = Depends(require_admin)) -> dict[str, Any]:
    data = _load()
    out = _overview(data)
    out["viewer"] = admin.get("email", "")
    return out


@router.get("/diagnostics")
def admin_diagnostics(admin: dict[str, str] = Depends(require_admin)) -> dict[str, Any]:
    """Secret-free database connectivity and protection diagnostic for verified admins."""
    return {
        "ok": True,
        "viewer": admin.get("email", ""),
        "db_diagnostic": _probe_db_diagnostic(),
    }


def _load_traffic(days: int = 14) -> dict[str, Any]:
    try:
        import workspace_store as _ws_store  # noqa: PLC0415

        return _ws_store.get_traffic_summary(days=days)
    except Exception:
        return {
            "live_visitors_5m": 0,
            "live_bots_5m": 0,
            "today_visitors": 0,
            "today_pageviews": 0,
            "today_bots": 0,
            "visitors_7d": 0,
            "pageviews_7d": 0,
            "pageviews_total": 0,
            "daily_14d": [],
            "top_pages": [],
            "top_referrers": [],
            "top_countries": [],
            "recent_visits": [],
        }


@router.get("/traffic")
def admin_traffic(
    days: int = Query(default=14, ge=1, le=60),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """DPDP-safe anonymous live visitor & daily activity telemetry (zero raw IPs)."""
    data = _load()
    v3, ws, users = data["v3"], data["ws"], data["users"]
    rag_runs = [r for r in ws["workspace_runs"] if str(r.get("kind") or "").lower() in ("answer", "chat", "rag", "eval", "query")]
    return {
        "ok": True,
        "generated_at": _now().isoformat(),
        "storage_mode": data.get("storage_mode", "sqlite_local"),
        "viewer": admin.get("email", ""),
        "traffic": _load_traffic(days=days),
        "daily_activity": {
            "signups_14d": _day_buckets(users, lambda u: u["created_epoch"], 14),
            "workspace_runs_14d": _day_buckets(ws["workspace_runs"], lambda r: r.get("created_at"), 14),
            "rag_queries_14d": _day_buckets(rag_runs, lambda r: r.get("created_at"), 14),
            "training_runs_14d": _day_buckets(v3["training_runs"], lambda r: r.get("created_at"), 14),
        },
    }


@router.get("/users")
def admin_users(
    q: str = "",
    status: str = "",
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = _user_rows(data)
    needle = q.strip().lower()
    if needle:
        rows = [r for r in rows if needle in r["email"] or needle in str(r.get("org") or "").lower() or needle in str(r.get("role") or "").lower()]
    if status:
        rows = [r for r in rows if r["status"] == status]
    total = len(rows)
    return {"ok": True, "total": total, "limit": limit, "offset": offset, "users": rows[offset: offset + limit]}


@router.get("/users/{email}")
def admin_user_profile(
    email: str,
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    target = _clean_email(email)
    data = _load()
    rows = _user_rows(data)
    u = next((r for r in rows if r["email"] == target), None)
    if u is None:
        raise HTTPException(status_code=404, detail="User not found.")
    v3, ws, org = data["v3"], data["ws"], data["orgs"].get(target, "")
    models = [_model_public(m, org) for m in v3["models"] if _clean_email(m.get("owner_email")) == target]
    models.sort(key=lambda m: _to_epoch(m.get("created_at")), reverse=True)
    runs = [_run_public(r, org) for r in v3["training_runs"] if _clean_email(r.get("owner_email")) == target]
    runs.sort(key=lambda r: _to_epoch(r.get("updated_at") or r.get("created_at")), reverse=True)
    datasets = [_dataset_public(d, org) for d in v3["datasets"] if _clean_email(d.get("owner_email")) == target]
    datasets.sort(key=lambda d: _to_epoch(d.get("created_at")), reverse=True)
    feedback = [_feedback_public(f) for f in ws["feedback"] if _clean_email(f.get("owner")) == target]
    feedback.sort(key=lambda f: _to_epoch(f.get("created_at")), reverse=True)
    kbs = [{"id": k.get("id"), "name": k.get("name") or "", "description": k.get("description") or "", "engine": k.get("embed_engine") or "", "created_at": _to_iso(k.get("created_at"))}
           for k in ws["knowledge_bases"] if _clean_email(k.get("owner")) == target]
    kbs.sort(key=lambda k: _to_epoch(k.get("created_at")), reverse=True)
    return {
        "ok": True,
        "user": u,
        "counts": u["counts"],
        "models": models,
        "training_runs": runs,
        "datasets": datasets,
        "knowledge_bases": kbs,
        "feedback": feedback,
        "activity": _timeline(data, email=target, limit=40),
        "providers": u["providers"],
    }


@router.get("/models")
def admin_models(
    q: str = "",
    status: str = "",
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = [_model_public(m, data["orgs"].get(_clean_email(m.get("owner_email")), "")) for m in data["v3"]["models"]]
    rows.sort(key=lambda m: _to_epoch(m.get("created_at")), reverse=True)
    needle = q.strip().lower()
    if needle:
        rows = [m for m in rows if needle in m["name"].lower() or needle in m["owner_email"] or needle in m["base_model_id"].lower() or needle in m["org"].lower()]
    if status:
        rows = [m for m in rows if m["status"].lower() == status.lower()]
    return {"ok": True, "total": len(rows), "limit": limit, "offset": offset, "models": rows[offset: offset + limit]}



@router.get("/models/{model_id}/download")
def admin_model_download(
    model_id: str,
    admin: dict[str, str] = Depends(require_admin),
):
    """Disabled to enforce DPDP Act 2023 data minimization (no admin download of private model weights)."""
    raise HTTPException(
        status_code=403,
        detail="Private user model weight downloads are disabled in Admin CRM per DPDP Act 2023 data minimization.",
    )


@router.get("/runs")
def admin_runs(
    q: str = "",
    status: str = "",
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = [_run_public(r, data["orgs"].get(_clean_email(r.get("owner_email")), "")) for r in data["v3"]["training_runs"]]
    rows.sort(key=lambda r: _to_epoch(r.get("updated_at") or r.get("created_at")), reverse=True)
    needle = q.strip().lower()
    if needle:
        rows = [r for r in rows if needle in r["output_model_name"].lower() or needle in r["owner_email"] or needle in r["base_model_id"].lower()]
    if status:
        rows = [r for r in rows if r["status"].lower() == status.lower()]
    return {"ok": True, "total": len(rows), "limit": limit, "offset": offset, "runs": rows[offset: offset + limit]}


@router.get("/datasets")
def admin_datasets(
    q: str = "",
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = [_dataset_public(d, data["orgs"].get(_clean_email(d.get("owner_email")), "")) for d in data["v3"]["datasets"]]
    rows.sort(key=lambda d: _to_epoch(d.get("created_at")), reverse=True)
    needle = q.strip().lower()
    if needle:
        rows = [d for d in rows if needle in d["name"].lower() or needle in d["owner_email"] or needle in d["status"].lower()]
    return {"ok": True, "total": len(rows), "limit": limit, "offset": offset, "datasets": rows[offset: offset + limit]}


@router.get("/feedback")
def admin_feedback(
    q: str = "",
    kind: str = "",
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = [_feedback_public(f) for f in data["ws"]["feedback"]]
    rows.sort(key=lambda f: _to_epoch(f.get("created_at")), reverse=True)
    needle = q.strip().lower()
    if needle:
        rows = [f for f in rows if needle in f["message"].lower() or needle in f["owner_email"] or needle in f["kind"].lower()]
    if kind:
        rows = [f for f in rows if f["kind"].lower() == kind.lower()]
    return {"ok": True, "total": len(rows), "limit": limit, "offset": offset, "feedback": rows[offset: offset + limit]}


@router.get("/activity")
def admin_activity(
    email: str = "",
    category: str = "",
    q: str = "",
    limit: int = Query(default=120, ge=1, le=500),
    admin: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    data = _load()
    rows = _timeline(data, email=_clean_email(email), category=category.strip().lower(), limit=500)
    needle = q.strip().lower()
    if needle:
        rows = [e for e in rows if needle in e["email"] or needle in e["action"].lower() or needle in e["detail"].lower() or needle in e["category"].lower()]
    return {"ok": True, "total": len(rows), "activity": rows[:limit]}


@router.get("/export")
def admin_export(
    type: str = Query(default="users"),
    admin: dict[str, str] = Depends(require_admin),
) -> Response:
    data = _load()
    stamp = _now().strftime("%Y%m%d")
    kind = type.strip().lower()
    if kind == "users":
        rows = []
        for u in _user_rows(data):
            c = u["counts"]
            rows.append({
                "email": u["email"], "org": u["org"], "role": u["role"], "status": u["status"],
                "joined": u["created_at"], "last_login": u["last_login"], "last_activity": u["last_activity"],
                "models_trained": c.get("models_trained", 0), "training_runs": c.get("training_runs", 0),
                "datasets": c.get("datasets", 0), "knowledge_bases": c.get("knowledge_bases", 0),
                "documents": c.get("documents", 0), "assistants": c.get("assistants", 0),
                "agents": c.get("agents", 0), "workflows": c.get("workflows", 0),
                "deployments": c.get("deployments", 0), "feedback": c.get("feedback", 0),
                "activity_events": c.get("activity_events", 0), "providers_connected": c.get("providers_connected", 0),
            })
        return _csv_response(rows, f"kaveri-users-{stamp}.csv")
    if kind == "models":
        rows = [_model_public(m, data["orgs"].get(_clean_email(m.get("owner_email")), "")) for m in data["v3"]["models"]]
        rows.sort(key=lambda m: _to_epoch(m.get("created_at")), reverse=True)
        return _csv_response(rows, f"kaveri-models-{stamp}.csv")
    if kind == "runs":
        rows = [_run_public(r, data["orgs"].get(_clean_email(r.get("owner_email")), "")) for r in data["v3"]["training_runs"]]
        rows.sort(key=lambda r: _to_epoch(r.get("updated_at") or r.get("created_at")), reverse=True)
        return _csv_response(rows, f"kaveri-runs-{stamp}.csv")
    if kind == "feedback":
        rows = [_feedback_public(f) for f in data["ws"]["feedback"]]
        rows.sort(key=lambda f: _to_epoch(f.get("created_at")), reverse=True)
        return _csv_response(rows, f"kaveri-feedback-{stamp}.csv")
    if kind == "datasets":
        rows = [_dataset_public(d, data["orgs"].get(_clean_email(d.get("owner_email")), "")) for d in data["v3"]["datasets"]]
        rows.sort(key=lambda d: _to_epoch(d.get("created_at")), reverse=True)
        return _csv_response(rows, f"kaveri-datasets-{stamp}.csv")
    raise HTTPException(status_code=422, detail="type must be one of: users, models, runs, feedback, datasets")
