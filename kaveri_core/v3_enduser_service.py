"""End-User Services for Kaveri AI V3 (BYOC Isolation, Validation, Projects, Datasets, Training, Eval & Models)."""
from __future__ import annotations

import ast
import base64
import csv
import datetime
import hashlib
import html as _html
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import uuid
import time
import zipfile
from typing import Any

import nbformat
import requests
from fastapi import HTTPException

try:
    import auth as _auth
    import connectors_vault as _vault
    import db as _db
    import dataset_reader
    import dataset_rows as _rows
    import dpdp_scrub as _dpdp
    import hf_account as _hf_account
    import kaggle_account as _kaggle_account
    import model_signing as _signing
    import rich_model_card_generator as _card_gen
    import session_version as _session_version
    import v3_evaluator as _evaluator
    import v3_notebooks as _notebooks
    import v3_vapae_engine as _vapae
    import v4_cloud_store as _cloud
except ImportError:
    from backend import auth as _auth  # type: ignore
    from backend import connectors_vault as _vault  # type: ignore
    from backend import db as _db  # type: ignore
    from backend import dataset_reader, dataset_rows as _rows  # type: ignore
    from backend import dpdp_scrub as _dpdp  # type: ignore
    from backend import hf_account as _hf_account  # type: ignore
    from backend import kaggle_account as _kaggle_account  # type: ignore
    from backend import model_signing as _signing  # type: ignore
    from backend import rich_model_card_generator as _card_gen  # type: ignore
    from backend import session_version as _session_version  # type: ignore
    from backend import v3_evaluator as _evaluator  # type: ignore
    from backend import v3_notebooks as _notebooks  # type: ignore
    from backend import v3_vapae_engine as _vapae  # type: ignore
    from backend import v4_cloud_store as _cloud  # type: ignore

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
USERS_WORKSPACE_ROOT = pathlib.Path(os.environ.get("KAVERI_USERS_WORKSPACE_ROOT") or (ROOT_DIR / "storage" / "v3_users"))

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$")
HF_REPO_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$")
MAX_DATASET_BYTES = 50 * 1024 * 1024  # 50 MB

STARTER_MODELS: list[dict[str, Any]] = [
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "title": "Fast Starter Assistant (0.5B)",
        "family": "Qwen 2.5",
        "size_label": "Compact (~0.5B parameters)",
        "recommended_gpu": "Free Kaggle T4 (16 GB)",
        "license": "apache-2.0",
        "summary": "Fastest to fine-tune and easy to test on everyday hardware.",
    },
    {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "title": "Balanced Business Assistant (1.5B)",
        "family": "Qwen 2.5",
        "size_label": "Balanced (~1.5B parameters)",
        "recommended_gpu": "Free Kaggle T4 (16 GB)",
        "license": "apache-2.0",
        "summary": "Strong instruction following and structured Q&A quality.",
    },
    {
        "id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "title": "Lightweight Chat Specialist (1.7B)",
        "family": "SmolLM2",
        "size_label": "Compact (~1.7B parameters)",
        "recommended_gpu": "Free Kaggle T4 (16 GB)",
        "license": "apache-2.0",
        "summary": "Open-weights conversational model with Apache 2.0 license.",
    },
    {
        "id": "Qwen/Qwen2.5-3B-Instruct",
        "title": "High-Accuracy Reasoning (3B)",
        "family": "Qwen 2.5",
        "size_label": "Medium (~3B parameters)",
        "recommended_gpu": "Free Kaggle T4 (16 GB · 4-bit)",
        "license": "qwen-research",
        "summary": "Richer domain comprehension for multi-step customer answers.",
    },
]

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "fast": {"epochs": 1, "learning_rate": 3e-4, "lora_rank": 8, "batch_size": 2, "max_seq_len": 512, "method": "qlora", "quantization": "4bit"},
    "balanced": {"epochs": 3, "learning_rate": 2e-4, "lora_rank": 16, "batch_size": 2, "max_seq_len": 1024, "method": "qlora", "quantization": "4bit"},
    "quality": {"epochs": 5, "learning_rate": 1.5e-4, "lora_rank": 32, "batch_size": 1, "max_seq_len": 1536, "method": "qlora", "quantization": "4bit"},
}


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def google_client_id() -> str:
    return (os.environ.get("KAVERI_GOOGLE_CLIENT_ID") or "").strip()


def clean_env() -> dict[str, str]:
    """Return environment copy stripped of founder HF/Kaggle keys."""
    env = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME"):
        env.pop(k, None)
    return env


def redact_secrets(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"hf_[A-Za-z0-9]{10,}", "[REDACTED_HF_TOKEN]", s)
    s = re.sub(r"KGAT_[A-Za-z0-9_-]{8,}", "[REDACTED_KAGGLE_TOKEN]", s)
    return s


def user_slug(email: str) -> str:
    return hashlib.sha256((email or "").strip().lower().encode("utf-8")).hexdigest()[:16]


def user_workspace_dir(email: str) -> pathlib.Path:
    USERS_WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    p = (USERS_WORKSPACE_ROOT / user_slug(email)).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_resolve_under(base_dir: pathlib.Path, *parts: str) -> pathlib.Path:
    base = base_dir.resolve()
    target = (base.joinpath(*parts)).resolve()
    if target != base and base not in target.parents:
        raise HTTPException(status_code=403, detail="Unsafe file path rejected.")
    return target


def safe_filename(name: str, fallback: str = "upload.csv") -> str:
    base = pathlib.Path(str(name or fallback)).name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("._")
    return cleaned or fallback


def add_notification(owner_email: str, level: str, title: str, message: str) -> None:
    _db.init_db()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_notifications (id, owner_email, level, title, message, created_at) VALUES (?,?,?,?,?,?)",
            (f"ntf-{uuid.uuid4().hex[:12]}", owner_email.lower(), level, title[:120], redact_secrets(message)[:500], now_iso()),
        )


def list_notifications(owner_email: str, limit: int = 30) -> list[dict[str, Any]]:
    _db.init_db()
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT id, level, title, message, created_at FROM v3_notifications WHERE owner_email=? ORDER BY created_at DESC LIMIT ?",
            (owner_email.lower(), limit),
        ).fetchall()
    return [dict(r) for r in rows]


def _assert_row_owner(row: Any, owner_email: str, resource_name: str = "Resource") -> dict[str, Any]:
    if row is None:
        raise HTTPException(status_code=404, detail=f"{resource_name} not found.")
    rec = dict(row)
    if str(rec.get("owner_email") or "").strip().lower() != owner_email.strip().lower():
        raise HTTPException(status_code=404, detail=f"{resource_name} not found.")
    return rec


# ---------------------------------------------------------------------------
# Auth Extensions (Google OAuth, Forgot Password, Profile, Delete Account)
# ---------------------------------------------------------------------------
def verify_google_token_and_login(token: str, token_type: str = "auto") -> dict[str, Any]:
    tok = (token or "").strip()
    if len(tok) < 20:
        raise HTTPException(status_code=401, detail="Google sign-in failed.")

    client_id = google_client_id()
    if not client_id:  # without it, a token made for any other app would be accepted
        raise HTTPException(status_code=503, detail="Google sign-in is not set up on this server.")
    info: dict[str, Any] = {}
    tt = (token_type or "auto").lower().strip()

    try:
        if tt in ("id_token", "auto"):
            r = requests.get("https://oauth2.googleapis.com/tokeninfo", params={"id_token": tok}, timeout=12)
            if r.status_code == 200:
                info = r.json()
        if not info and tt in ("access_token", "auto"):
            r_ti = requests.get("https://oauth2.googleapis.com/tokeninfo", params={"access_token": tok}, timeout=12)
            if r_ti.status_code == 200:
                ti = r_ti.json()
                r_ui = requests.get(
                    "https://www.googleapis.com/oauth2/v3/userinfo",
                    headers={"Authorization": f"Bearer {tok}"},
                    timeout=12,
                )
                if r_ui.status_code == 200:
                    info = {**ti, **r_ui.json()}
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach Google verification service. Try again shortly.")

    if not info:
        raise HTTPException(status_code=401, detail="Google sign-in failed.")

    aud = str(info.get("aud") or info.get("azp") or info.get("issued_to") or "").strip()
    if aud != client_id:
        raise HTTPException(status_code=401, detail="Google sign-in failed.")

    email = str(info.get("email") or "").strip().lower()
    verified = str(info.get("email_verified") or "").lower() in ("true", "1")
    if not EMAIL_RE.match(email) or not verified:
        raise HTTPException(status_code=401, detail="Email verification required.")

    full_name = str(info.get("name") or email.split("@")[0]).strip()[:80]
    _db.init_db()
    existing = _db.get_user(email)
    # Cross-instance idempotency: the local SQLite row may be missing on another
    # serverless instance even though this Google user already signed in before.
    # Resend's delivered-email ledger is the durable source of truth for welcome mail.
    already_welcomed = _welcome_already_sent(email) if existing is None else None
    is_new_user = existing is None and not already_welcomed
    if existing is None:
        random_pw = secrets.token_urlsafe(32)
        _db.create_user(email, _auth.hash_password(random_pw), org=full_name, source="v3-google", role="user")
        if already_welcomed:
            _db.touch_login(email)
    else:
        _db.touch_login(email)
        if full_name and not (existing.get("org") or "").strip():
            with _db.get_db() as conn:
                conn.execute("UPDATE users SET org=? WHERE email=?", (full_name, email))

    u = _db.get_user(email) or {"email": email, "role": "user", "org": full_name}
    _db.log_access(email=email, role=str(u.get("role") or "user"), method="POST", path="/api/v3/auth/google", status=200)
    if is_new_user:
        welcome_info = send_welcome_email(email, full_name)
    else:
        add_notification(email, "info", "Signed in with Google", f"Welcome back, {full_name}.")
        welcome_info = {
            "sent": False,
            "already_sent": True,
            "email_delivery_configured": False,
            "delivery_status": "ALREADY_SENT",
            "note": "Returning user — welcome email not duplicated.",
        }
    return {
        "email": email,
        "role": str(u.get("role") or "user"),
        "org": str(u.get("org") or full_name),
        "is_new_user": is_new_user,
        "welcome_email": welcome_info,
    }


def _welcome_already_sent(clean_email: str) -> bool | None:
    """Durable cross-instance check: has a Welcome email already been delivered to this address?

    Uses the Resend full-access key (RESEND_READ_KEY) as the source of truth. Returns
    True/False when the lookup succeeded, or None when unavailable (never blocks sending).
    """
    read_key = (os.environ.get("RESEND_READ_KEY") or "").strip()
    if not read_key:
        return None
    try:
        r = requests.get(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {read_key}"},
            params={"limit": 100},
            timeout=10,
        )
        if r.status_code != 200:
            return None
        payload = r.json() if r.content else {}
        data = payload.get("data") if isinstance(payload, dict) else None
        target = clean_email.strip().lower()
        for item in data or []:
            to = item.get("to") or []
            if isinstance(to, str):
                to = [to]
            recipients = {str(x).strip().lower() for x in to}
            if target in recipients and "welcome to kaveri ai studio" in str(item.get("subject") or "").lower():
                return True
        return False
    except Exception:
        return None


def send_welcome_email(email_raw: str, display_name: str = "") -> dict[str, Any]:
    """Record an in-app welcome notification and honestly dispatch or capture a welcome email.

    Delivery order:
      1) Always inserts a 'Welcome to Kaveri AI Studio' record into v3_notifications.
      2) If KAVERI_EMAIL_SINK_DIR is set (local/staging QA), writes JSON to disk without external egress.
      3) Else if RESEND_API_KEY, BREVO_API_KEY, or SMTP_* env vars are set, dispatches a real welcome email.
      4) Else reports email_delivery_configured=False honestly without pretending an email was sent.
    """
    clean_email = (email_raw or "").strip().lower()
    name = (display_name or "").strip() or (clean_email.split("@")[0] if "@" in clean_email else "Creator")
    subject = f"Welcome to Kaveri AI Studio, {name}!"
    if _welcome_already_sent(clean_email) is True:
        return {
            "sent": False,
            "already_sent": True,
            "email_delivery_configured": True,
            "delivery_status": "ALREADY_SENT",
            "subject": subject,
            "note": "Welcome email already delivered earlier — not duplicated (Resend ledger).",
        }
    text_body = (
        f"Hi {name},\n\n"
        "Welcome to Kaveri AI Studio. Your account is ready.\n"
        "Next steps:\n"
        "1. Connect your Hugging Face & Kaggle accounts in Connected Accounts.\n"
        "2. Upload or pick a dataset to validate and clean automatically.\n"
        "3. Generate a training notebook or launch a fine-tuning run.\n\n"
        "Need help? Reply to grievance@kaveriai.in.\n"
        "Unsubscribe from optional updates: https://kaveriai.in/unsubscribe\n"
    )
    html_body = (
        f"<div style='font-family:Segoe UI,Arial,sans-serif;color:#0f172a;line-height:1.55'>"
        f"<h2 style='margin:0 0 10px;color:#4f46e5'>Welcome to Kaveri AI Studio, {_html.escape(name)}!</h2>"
        f"<p>Your account is ready. Connect your Hugging Face &amp; Kaggle accounts to validate datasets, "
        f"generate verified training notebooks, and export your private AI models.</p>"
        f"<p style='font-size:12px;color:#64748b'>Need help? Contact grievance@kaveriai.in · "
        f"<a href='https://kaveriai.in/unsubscribe' style='color:#64748b'>Unsubscribe</a></p></div>"
    )

    add_notification(clean_email, "success", "Welcome to Kaveri AI Studio", f"Welcome, {name}! Your workspace is ready.")

    sink_dir = (os.environ.get("KAVERI_EMAIL_SINK_DIR") or "").strip()
    if sink_dir:
        out_dir = pathlib.Path(sink_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"welcome_{uuid.uuid4().hex[:10]}.json"
        (out_dir / fname).write_text(
            json.dumps(
                {
                    "to": clean_email,
                    "subject": subject,
                    "text": text_body,
                    "html": html_body,
                    "created_at": now_iso(),
                    "provider": "staging_sink",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "sent": False,
            "email_delivery_configured": False,
            "delivery_status": "CAPTURED_STAGING_SINK",
            "subject": subject,
            "sink_file": fname,
            "note": "Captured in local staging email sink (no external email sent).",
        }

    resend_key = (os.environ.get("RESEND_API_KEY") or "").strip()
    brevo_key = (os.environ.get("BREVO_API_KEY") or "").strip()
    from_addr = (os.environ.get("EMAIL_FROM") or "Kaveri AI Studio <onboarding@resend.dev>").strip()
    if resend_key:
        try:
            r = requests.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_key}",
                    "Content-Type": "application/json",
                    # Deterministic key: Resend dedupes retries/repeat sign-ins (24h window)
                    "Idempotency-Key": f"welcome-{clean_email}",
                },
                json={
                    "from": from_addr,
                    "to": [clean_email],
                    "subject": subject,
                    "text": text_body,
                    "html": html_body,
                    "headers": {"List-Unsubscribe": "<https://kaveriai.in/unsubscribe>, <mailto:privacy@kaveriai.in?subject=Unsubscribe>"},
                },
                timeout=10,
            )
            if 200 <= r.status_code < 300:
                if str(r.headers.get("idempotent-replayed") or "").strip().lower() == "true":
                    return {"sent": False, "already_sent": True, "email_delivery_configured": True, "delivery_status": "ALREADY_SENT", "subject": subject, "note": "Welcome email already delivered earlier — not duplicated (Resend idempotency replay)."}
                return {"sent": True, "email_delivery_configured": True, "delivery_status": "SENT_RESEND", "subject": subject, "note": "Delivered via Resend HTTPS API."}
            return {"sent": False, "email_delivery_configured": True, "delivery_status": f"RESEND_HTTP_{r.status_code}", "subject": subject, "note": f"Resend returned HTTP {r.status_code}."}
        except requests.RequestException as exc:
            return {"sent": False, "email_delivery_configured": True, "delivery_status": "RESEND_ERROR", "subject": subject, "note": str(exc)[:180]}

    if brevo_key:
        try:
            r = requests.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={"api-key": brevo_key, "Content-Type": "application/json"},
                json={"sender": {"name": "Kaveri AI Studio", "email": from_addr.split("<")[-1].rstrip(">").strip()}, "to": [{"email": clean_email}], "subject": subject, "textContent": text_body, "htmlContent": html_body},
                timeout=10,
            )
            if 200 <= r.status_code < 300:
                return {"sent": True, "email_delivery_configured": True, "delivery_status": "SENT_BREVO", "subject": subject, "note": "Delivered via Brevo HTTPS API."}
            return {"sent": False, "email_delivery_configured": True, "delivery_status": f"BREVO_HTTP_{r.status_code}", "subject": subject, "note": f"Brevo returned HTTP {r.status_code}."}
        except requests.RequestException as exc:
            return {"sent": False, "email_delivery_configured": True, "delivery_status": "BREVO_ERROR", "subject": subject, "note": str(exc)[:180]}

    smtp_host = (os.environ.get("SMTP_HOST") or "").strip()
    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_PASS") or os.environ.get("SMTP_PASSWORD") or "").strip()
    if smtp_host and smtp_user and smtp_pass:
        import smtplib
        from email.message import EmailMessage
        try:
            port = int(os.environ.get("SMTP_PORT") or "587")
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = clean_email
            msg.set_content(text_body)
            msg.add_alternative(html_body, subtype="html")
            with smtplib.SMTP(smtp_host, port, timeout=10) as s:
                s.starttls()
                s.login(smtp_user, smtp_pass)
                s.send_message(msg)
            return {"sent": True, "email_delivery_configured": True, "delivery_status": "SENT_SMTP", "subject": subject, "note": "Delivered via SMTP."}
        except Exception as exc:
            return {"sent": False, "email_delivery_configured": True, "delivery_status": "SMTP_ERROR", "subject": subject, "note": str(exc)[:180]}

    return {
        "sent": False,
        "email_delivery_configured": False,
        "delivery_status": "QUEUED_OUTBOX",
        "subject": subject,
        "note": "Recorded in your studio notifications. Configure RESEND_API_KEY, BREVO_API_KEY, or SMTP credentials to send external welcome emails.",
    }


def request_password_reset(email_raw: str) -> dict[str, Any]:
    """Local accounts only. Hosted accounts are reset by Supabase, which sends the email."""
    if not EMAIL_RE.match((email_raw or "").strip().lower()):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    return {
        "ok": True,
        "email_delivery_configured": False,
        "message": "This server cannot send emails yet, so no reset link was sent. Ask the site owner to connect Supabase.",
    }


def get_synced_org(email: str, fallback: str = "") -> str:
    """Return user's display name / org synced across serverless instances via cloud mirror."""
    em = (email or "").strip().lower()
    _db.init_db()
    u = _db.get_user(em) or {}
    local_org = str(u.get("org") or "").strip()
    if _cloud.is_active(em):
        try:
            blob = _cloud.get(em, "profile", "me")
            if isinstance(blob, dict) and str(blob.get("email") or "").strip().lower() == em:
                cloud_org = str(blob.get("org") or "").strip()
                if cloud_org and cloud_org != local_org:
                    if u:
                        with _db.get_db() as conn:
                            conn.execute("UPDATE users SET org=? WHERE email=?", (cloud_org, em))
                    return cloud_org
        except Exception:
            pass
    return local_org or fallback


def update_user_profile(email: str, display_name: str) -> dict[str, Any]:
    name = (display_name or "").strip()
    if len(name) < 2 or len(name) > 80:
        raise HTTPException(status_code=422, detail="Display name must be between 2 and 80 characters.")
    if "<" in name or ">" in name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise HTTPException(status_code=422, detail="Display name cannot contain HTML tags or control characters.")
    em = email.lower()
    _db.init_db()
    with _db.get_db() as conn:
        conn.execute("UPDATE users SET org=? WHERE email=?", (name, em))
    if _cloud.is_active(em):
        try:
            _cloud.put(em, "profile", "me", {"email": em, "org": name, "updated_at": now_iso()})
        except Exception:
            pass
    u = _db.get_user(em) or {}
    return {"ok": True, "user": {"email": em, "org": u.get("org") or name, "role": u.get("role") or "user"}}


def _ensure_deleted_table() -> None:
    _db.init_db()
    with _db.get_db() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS v3_deleted_email_hashes ("
            "email_sha256 TEXT PRIMARY KEY, deleted_at TEXT NOT NULL)"
        )


def _email_hash(email: str) -> str:
    return hashlib.sha256(str(email or "").strip().lower().encode("utf-8")).hexdigest()


def mark_account_deleted(email: str) -> None:
    _ensure_deleted_table()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_deleted_email_hashes (email_sha256, deleted_at) VALUES (?, ?)",
            (_email_hash(email), now_iso()),
        )


def is_account_deleted(email: str) -> bool:
    if not (email or "").strip():
        return False
    _ensure_deleted_table()
    with _db.get_db() as conn:
        row = conn.execute(
            "SELECT 1 FROM v3_deleted_email_hashes WHERE email_sha256=?",
            (_email_hash(email),),
        ).fetchone()
    return row is not None


def clear_account_deleted(email: str) -> None:
    _ensure_deleted_table()
    with _db.get_db() as conn:
        conn.execute("DELETE FROM v3_deleted_email_hashes WHERE email_sha256=?", (_email_hash(email),))


def _try_delete_supabase_auth_user(email: str) -> bool:
    """Delete Supabase Auth user via service-role key, or via the user's own session through kaveri-v2-api."""
    sb_url = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    sr_key = (os.environ.get("KAVERI_SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if sb_url and sr_key:
        try:
            hdr = {"apikey": sr_key, "Authorization": f"Bearer {sr_key}"}
            r = requests.get(f"{sb_url}/auth/v1/admin/users?page=1&per_page=1000", headers=hdr, timeout=10)
            if r.status_code == 200:
                users = (r.json() or {}).get("users") or []
                target = next((u for u in users if str(u.get("email") or "").strip().lower() == email), None)
                if target and target.get("id"):
                    rd = requests.delete(f"{sb_url}/auth/v1/admin/users/{target['id']}", headers=hdr, timeout=10)
                    if rd.status_code in (200, 204):
                        return True
        except Exception:
            pass
    try:
        sess = _cloud._session(email)  # noqa: SLF001
        if sess:
            s_url, s_key, s_tok, _uid = sess
            re_del = requests.delete(
                f"{s_url}/functions/v1/kaveri-v2-api/api/vault/account",
                headers={"apikey": s_key, "Authorization": f"Bearer {s_tok}"},
                timeout=12,
            )
            if re_del.status_code == 200:
                return bool((re_del.json() or {}).get("user_deleted"))
    except Exception:
        pass
    return False


def delete_user_account_full(email: str, raw_token: str = "") -> dict[str, Any]:
    em = email.strip().lower()
    _db.init_db()
    # Delete remote Supabase Storage blobs BEFORE clearing request cookies / local vault state
    _cloud.delete(em)
    # Purge all Workspace documents, KBs, overrides, and live deployed API keys/widgets/bots
    ws_purged = 0
    try:
        import workspace_store as _ws_store
        ws_purged = _ws_store.purge_owner(em)
    except Exception:
        pass
    # Delete Supabase Auth user while the user's session cookie is still valid (when service-role key is absent)
    sb_deleted = _try_delete_supabase_auth_user(em)
    _vault.delete_all_for(em)
    ws = user_workspace_dir(em)
    if ws.is_dir():
        shutil.rmtree(ws, ignore_errors=True)
    with _db.get_db() as conn:
        for tbl in ("v3_models", "v3_evaluations", "v3_training_runs", "v3_user_datasets", "v3_projects", "v3_notifications"):
            conn.execute(f"DELETE FROM {tbl} WHERE owner_email=?", (em,))
        conn.execute("DELETE FROM v3_datasets WHERE owner_email=?", (em,))
        conn.execute("DELETE FROM v3_password_resets WHERE email=?", (em,))
    _db.delete_user(em)
    # Record hashed tombstone so stale JWTs / Supabase logins cannot silently recreate the deleted account
    mark_account_deleted(em)
    _session_version.end_sessions_before(_db.get_db, em, int(time.time()) + 1)
    if raw_token:
        try:
            _db.revoke_token(hashlib.sha256(raw_token.encode("utf-8")).hexdigest())
        except Exception:
            pass
    try:
        _session_version.bump(_db.get_db, em)
    except Exception:
        pass
    try:
        try:
            import v3_autopilot as _v3_ap
        except ImportError:
            from backend import v3_autopilot as _v3_ap  # type: ignore
        _v3_ap.purge_user(em)
    except Exception:
        pass
    return {
        "ok": True,
        "deleted": True,
        "email": em,
        "workspace_rows_purged": ws_purged,
        "supabase_auth_deleted": sb_deleted,
        "relogin_blocked": True,
    }


# ---------------------------------------------------------------------------
# Per-User Encrypted Vault (Zero Founder / Host Fallback)
# ---------------------------------------------------------------------------
def _mask_hint(val: str) -> str:
    s = (val or "").strip()
    if len(s) <= 8:
        return "••••"
    return f"{s[:4]}...{s[-4:]}"


def vault_status_for(owner_email: str) -> dict[str, Any]:
    rows = _vault.list_for(owner_email)
    by_prov = {r["provider"]: r for r in rows}
    hf = by_prov.get("huggingface")
    kg = by_prov.get("kaggle")
    return {
        "ok": True,
        "huggingface": {
            "connected": bool(hf and hf.get("status") == "verified"),
            "username": (hf or {}).get("meta", {}).get("username", ""),
            "can_chat": bool(hf) and (_vault.get_secret(owner_email, "huggingface") or {}).get("can_chat") != "0",
            "hint": (hf or {}).get("hint", ""),
            "status": (hf or {}).get("status", "disconnected"),
        },
        "kaggle": {
            "connected": bool(kg and kg.get("status") == "verified"),
            "username": (kg or {}).get("meta", {}).get("username", ""),
            "hint": (kg or {}).get("hint", ""),
            "status": (kg or {}).get("status", "disconnected"),
        },
    }


def connect_huggingface_vault(owner_email: str, token_raw: str) -> dict[str, Any]:
    """Save a token, or check the saved one again when none is given (its rights can change on Hugging Face)."""
    tok = (token_raw or "").strip() or str((_vault.get_secret(owner_email, "huggingface") or {}).get("token") or "")
    username, can_chat = _hf_account.check_token(tok)
    _vault.save(
        email=owner_email,
        provider="huggingface",
        secret={"token": tok, "can_chat": "1" if can_chat else "0"},
        meta={"username": username},
        hint=_mask_hint(tok),
        status="verified",
        detail=f"Connected as @{username}",
    )
    add_notification(owner_email, "success", "Hugging Face Connected", f"Connected Hugging Face account @{username}.")
    return vault_status_for(owner_email)


_kaggle_auth = _kaggle_account.auth


def _norm_kernel_ref(kref: str) -> str:
    """Normalise Kaggle kernel refs: '/code/user/slug' or 'code/user/slug' -> 'user/slug'.

    Kaggle's push API returns '/code/<owner>/<slug>' while status/output APIs require
    userName + kernelSlug; splitting the raw ref produced userName='' and a broken
    kernelSlug ('code/...'), leaving training runs stuck at 'queued'.
    """
    k = str(kref or "").strip()
    for prefix in ("/code/", "code/"):
        if k.startswith(prefix):
            k = k[len(prefix):]
            break
    return k.strip("/")


def connect_kaggle_vault(owner_email: str, username_raw: str, key_raw: str) -> dict[str, Any]:
    """The username is optional: a Kaggle API token already says whose it is."""
    username, key = _kaggle_account.identify(key_raw, username_raw)
    _vault.save(
        email=owner_email,
        provider="kaggle",
        secret={"username": username, "key": key},
        meta={"username": username},
        hint=_mask_hint(key),
        status="verified",
        detail=f"Connected as @{username}",
    )
    add_notification(owner_email, "success", "Kaggle Connected", f"Connected Kaggle account @{username}.")
    return vault_status_for(owner_email)


def kaggle_usage(owner_email: str) -> dict[str, Any]:
    username, key = _user_kaggle_creds(owner_email)
    if not key:
        return {"connected": False, "available": False}
    return {"connected": True, "username": username, **_kaggle_account.gpu_quota(username, key)}


def disconnect_vault_provider(owner_email: str, provider: str) -> dict[str, Any]:
    prov = (provider or "").strip().lower()
    if prov not in ("huggingface", "kaggle"):
        raise HTTPException(status_code=422, detail="Provider must be 'huggingface' or 'kaggle'.")
    _vault.delete(owner_email, prov)
    add_notification(owner_email, "info", f"Disconnected {prov.title()}", f"Removed stored {prov.title()} credentials.")
    return vault_status_for(owner_email)


def _user_hf_token(owner_email: str) -> str:
    sec = _vault.get_secret(owner_email, "huggingface") or {}
    return str(sec.get("token") or "").strip()


def _user_kaggle_creds(owner_email: str) -> tuple[str, str]:
    sec = _vault.get_secret(owner_email, "kaggle") or {}
    return str(sec.get("username") or "").strip(), str(sec.get("key") or "").strip()


# ---------------------------------------------------------------------------
# Projects CRUD (Strictly Owner-Scoped + Supabase Storage Hydration)
# ---------------------------------------------------------------------------
def _upsert_project_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_projects "
            "(id, owner_email, name, description, task_type, base_model_id, dataset_id, status, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), rec.get("name") or "Project",
                rec.get("description") or "", rec.get("task_type") or "qa_assistant",
                rec.get("base_model_id") or "", rec.get("dataset_id") or "",
                rec.get("status") or "active", rec.get("created_at") or now_iso(),
                rec.get("updated_at") or now_iso(),
            ),
        )


def list_projects(owner_email: str) -> list[dict[str, Any]]:
    _db.init_db()
    if _cloud.is_active(owner_email):
        for blob in _cloud.list_bucket(owner_email, "projects", limit=50):
            if isinstance(blob, dict):
                _upsert_project_row(blob)
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM v3_projects WHERE owner_email=? ORDER BY updated_at DESC",
            (owner_email.lower(),),
        ).fetchall()
    return [dict(r) for r in rows]


def create_project(owner_email: str, name_raw: str, description_raw: str = "", task_type_raw: str = "qa_assistant") -> dict[str, Any]:
    name = (name_raw or "").strip()
    desc = (description_raw or "").strip()[:1000]
    task = (task_type_raw or "qa_assistant").strip()[:40]
    if len(name) < 2 or len(name) > 120:
        raise HTTPException(status_code=422, detail="Project name must be between 2 and 120 characters.")
    if task not in ("qa_assistant", "customer_support", "summarization", "domain_expert", "custom"):
        raise HTTPException(status_code=422, detail="Choose a valid project goal type.")
    _db.init_db()
    pid = f"prj-{uuid.uuid4().hex[:12]}"
    ts = now_iso()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_projects (id, owner_email, name, description, task_type, base_model_id, dataset_id, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (pid, owner_email.lower(), name, desc, task, "", "", "active", ts, ts),
        )
    proj = get_project(owner_email, pid)
    _cloud.put(owner_email, "projects", pid, proj)
    add_notification(owner_email, "success", "Project Created", f"Created project '{name}'.")
    return proj


def get_project(owner_email: str, project_id: str) -> dict[str, Any]:
    _db.init_db()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_projects WHERE id=?", (project_id,)).fetchone()
    if row is None and _cloud.is_active(owner_email):
        blob = _cloud.get(owner_email, "projects", project_id)
        if isinstance(blob, dict):
            _upsert_project_row(blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_projects WHERE id=?", (project_id,)).fetchone()
    return _assert_row_owner(row, owner_email, "Project")


def update_project(owner_email: str, project_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    existing = get_project(owner_email, project_id)
    name = str(updates.get("name") if updates.get("name") is not None else existing["name"]).strip()
    if len(name) < 2 or len(name) > 120:
        raise HTTPException(status_code=422, detail="Project name must be between 2 and 120 characters.")
    desc = str(updates.get("description") if updates.get("description") is not None else existing["description"]).strip()[:1000]
    base_model = str(updates.get("base_model_id") if updates.get("base_model_id") is not None else existing["base_model_id"]).strip()[:160]
    dataset_id = str(updates.get("dataset_id") if updates.get("dataset_id") is not None else existing["dataset_id"]).strip()[:80]
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_projects SET name=?, description=?, base_model_id=?, dataset_id=?, updated_at=? WHERE id=? AND owner_email=?",
            (name, desc, base_model, dataset_id, now_iso(), project_id, owner_email.lower()),
        )
    proj = get_project(owner_email, project_id)
    _cloud.put(owner_email, "projects", project_id, proj)
    return proj


def delete_project(owner_email: str, project_id: str) -> dict[str, Any]:
    get_project(owner_email, project_id)
    with _db.get_db() as conn:
        conn.execute("DELETE FROM v3_projects WHERE id=? AND owner_email=?", (project_id, owner_email.lower()))
    _cloud.delete(owner_email, "projects", project_id)
    return {"ok": True, "deleted_id": project_id}


# ---------------------------------------------------------------------------
# Model Discovery (Starter + Live HF Hub using User's Token Only)
# ---------------------------------------------------------------------------
def discover_models(owner_email: str, query: str = "", limit: int = 12) -> dict[str, Any]:
    q = (query or "").strip()
    hf_tok = _user_hf_token(owner_email)
    if not q:
        return {"ok": True, "source": "curated_starter_catalog", "hf_connected": bool(hf_tok), "models": STARTER_MODELS}

    headers = {"Authorization": f"Bearer {hf_tok}"} if hf_tok else {}
    try:
        r = requests.get(
            "https://huggingface.co/api/models",
            params={"search": q, "filter": "text-generation", "sort": "downloads", "direction": "-1", "limit": max(1, min(limit, 24))},
            headers=headers,
            timeout=12,
        )
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Hugging Face model search returned HTTP {r.status_code}.")
        items = r.json() if r.content else []
    except HTTPException:
        raise
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach Hugging Face model catalog. Try again shortly.")

    out = []
    for m in items:
        mid = str(m.get("id") or m.get("modelId") or "").strip()
        if not mid:
            continue
        tags = m.get("tags") or []
        lic = next((t.replace("license:", "") for t in tags if isinstance(t, str) and t.startswith("license:")), "check-card")
        out.append({
            "id": mid,
            "title": mid.split("/")[-1],
            "family": mid.split("/")[0],
            "size_label": f"{int(m.get('downloads') or 0):,} downloads",
            "recommended_gpu": "Kaggle T4 / Colab",
            "license": lic,
            "summary": f"Likes: {int(m.get('likes') or 0)} · Pipeline: {m.get('pipeline_tag') or 'text-generation'}",
        })
    return {"ok": True, "source": "huggingface_hub", "hf_connected": bool(hf_tok), "models": out}


# ---------------------------------------------------------------------------
# Datasets (Upload, Preview, Validate/Clean, HF/Kaggle Search & Import)
# ---------------------------------------------------------------------------
def _parse_dataset(filename: str, raw_bytes: bytes) -> _rows.Parsed:
    if len(raw_bytes) > MAX_DATASET_BYTES:
        raise HTTPException(status_code=413, detail="This file is larger than 50 MB. Use a smaller part of it.")
    try:
        return dataset_reader.parse(filename, raw_bytes)
    except _rows.UnreadableFile as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _plain(value: Any) -> Any:
    """Dates and other values from Excel or Parquet, as text."""
    return _rows.text_of(value)


def _add_dataset(owner_email: str, project_id: str, name: str, source: str, source_ref: str, parsed: _rows.Parsed, size: int) -> dict[str, Any]:
    ds_id = f"ds-{uuid.uuid4().hex[:12]}"
    ds_dir = safe_resolve_under(user_workspace_dir(owner_email), "datasets", ds_id)
    ds_dir.mkdir(parents=True, exist_ok=True)
    parsed_path = safe_resolve_under(ds_dir, "parsed.jsonl")
    parsed_path.write_text("\n".join(json.dumps(r, ensure_ascii=False, default=_plain) for r in parsed.rows) + "\n", encoding="utf-8")
    report = {"columns": parsed.columns, "layout": parsed.layout.as_dict()}
    ts = now_iso()
    _db.init_db()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_user_datasets (id, owner_email, project_id, name, source, source_ref, file_path, cleaned_path, row_count, size_bytes, duplicates_removed, status, report_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ds_id, owner_email.lower(), project_id, name, source, source_ref, str(parsed_path), "", len(parsed.rows), size, 0, "uploaded", json.dumps(report, ensure_ascii=False), ts, ts),
        )
    _sync_dataset_to_cloud(owner_email, ds_id)
    add_notification(owner_email, "success", "Data added", f"{name}: {len(parsed.rows)} rows.")
    return preview_dataset(owner_email, ds_id)


def _read_jsonl(path: pathlib.Path, limit: int = _rows.MAX_ROWS) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if len(out) >= limit:
                break
            try:
                row = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def _report_of(rec: dict[str, Any]) -> dict[str, Any]:
    try:
        report = json.loads(rec.get("report_json") or "{}")
    except ValueError:
        return {}
    return report if isinstance(report, dict) else {}


def _layout_of(rec: dict[str, Any], raw_rows: list[dict[str, Any]]) -> _rows.Layout:
    saved = _report_of(rec).get("layout")
    if isinstance(saved, dict) and saved.get("kind"):
        return _rows.Layout(**{k: str(saved.get(k) or "") for k in ("kind", "question", "answer", "extra")})
    return _rows.find_layout(raw_rows)


_MAX_CLOUD_TEXT = 2_000_000


def _whole_lines(path: pathlib.Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text if len(text) <= _MAX_CLOUD_TEXT else text[: text.rfind("\n", 0, _MAX_CLOUD_TEXT) + 1]


def _sync_dataset_to_cloud(owner_email: str, dataset_id: str) -> None:
    if not _cloud.is_active(owner_email):
        return
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_user_datasets WHERE id=? AND owner_email=?", (dataset_id, owner_email.lower())).fetchone()
    if row is None:
        return
    rec = dict(row)
    parsed_txt = ""
    cleaned_txt = ""
    fp = pathlib.Path(str(rec.get("file_path") or ""))
    if fp.is_file():
        parsed_txt = _whole_lines(fp)
    cp = pathlib.Path(str(rec.get("cleaned_path") or ""))
    if cp.is_file():
        cleaned_txt = _whole_lines(cp)
    _cloud.put(owner_email, "datasets", dataset_id, {"row": rec, "parsed_jsonl": parsed_txt, "cleaned_jsonl": cleaned_txt})


def _hydrate_dataset_from_cloud(owner_email: str, ds_id: str, blob: dict[str, Any]) -> None:
    rec = blob.get("row") if isinstance(blob, dict) else None
    if not isinstance(rec, dict) or str(rec.get("owner_email") or "").lower() != owner_email.lower():
        return
    ds_dir = safe_resolve_under(user_workspace_dir(owner_email), "datasets", ds_id)
    ds_dir.mkdir(parents=True, exist_ok=True)
    parsed_txt = str(blob.get("parsed_jsonl") or "")
    cleaned_txt = str(blob.get("cleaned_jsonl") or "")
    fp_str = ""
    cp_str = ""
    if parsed_txt:
        fp = safe_resolve_under(ds_dir, "parsed.jsonl")
        fp.write_bytes(parsed_txt.encode("utf-8"))
        fp_str = str(fp)
    if cleaned_txt:
        cp = safe_resolve_under(ds_dir, "cleaned.jsonl")
        cp.write_bytes(cleaned_txt.encode("utf-8"))
        cp_str = str(cp)
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_user_datasets "
            "(id, owner_email, project_id, name, source, source_ref, file_path, cleaned_path, "
            "row_count, size_bytes, pii_redacted, duplicates_removed, leakage_overlap, status, report_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ds_id, owner_email.lower(), rec.get("project_id") or "", rec.get("name") or "dataset.csv",
                rec.get("source") or "upload", rec.get("source_ref") or "", fp_str, cp_str,
                int(rec.get("row_count") or 0), int(rec.get("size_bytes") or 0),
                int(rec.get("pii_redacted") or 0), int(rec.get("duplicates_removed") or 0),
                int(rec.get("leakage_overlap") or 0), rec.get("status") or "uploaded",
                rec.get("report_json") or "{}", rec.get("created_at") or now_iso(), rec.get("updated_at") or now_iso(),
            ),
        )


def list_datasets(owner_email: str) -> list[dict[str, Any]]:
    _db.init_db()
    if _cloud.is_active(owner_email):
        for blob in _cloud.list_bucket(owner_email, "datasets", limit=50):
            row_d = blob.get("row") if isinstance(blob, dict) else None
            if isinstance(row_d, dict) and row_d.get("id"):
                _hydrate_dataset_from_cloud(owner_email, str(row_d["id"]), blob)
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT id, project_id, name, source, source_ref, row_count, size_bytes, pii_redacted, duplicates_removed, leakage_overlap, status, report_json, created_at, updated_at "
            "FROM v3_user_datasets WHERE owner_email=? ORDER BY created_at DESC",
            (owner_email.lower(),),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["report"] = json.loads(d.pop("report_json") or "{}")
        except ValueError:
            d["report"] = {}
        out.append(d)
    return out


def _get_dataset_row(owner_email: str, dataset_id: str) -> dict[str, Any]:
    _db.init_db()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_user_datasets WHERE id=?", (dataset_id,)).fetchone()
    need_cloud = row is None
    if row is not None and str(row["owner_email"] or "").lower() == owner_email.lower():
        fp = str(row["file_path"] or "")
        if not fp or not pathlib.Path(fp).is_file():
            need_cloud = True
    if need_cloud and _cloud.is_active(owner_email):
        blob = _cloud.get(owner_email, "datasets", dataset_id)
        if isinstance(blob, dict):
            _hydrate_dataset_from_cloud(owner_email, dataset_id, blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_user_datasets WHERE id=?", (dataset_id,)).fetchone()
    return _assert_row_owner(row, owner_email, "Dataset")


def upload_dataset(owner_email: str, filename: str, raw_bytes: bytes, project_id: str = "") -> dict[str, Any]:
    if project_id:
        get_project(owner_email, project_id)
    name = safe_filename(filename)
    return _add_dataset(owner_email, project_id, name, "upload", name, _parse_dataset(name, raw_bytes), len(raw_bytes))


def preview_dataset(owner_email: str, dataset_id: str, limit: int = 15) -> dict[str, Any]:
    rec = _get_dataset_row(owner_email, dataset_id)
    limit = max(1, min(limit, 50))
    report = _report_of(rec)
    raw = _read_jsonl(pathlib.Path(rec.get("file_path") or ""), 200)
    cleaned = pathlib.Path(rec.get("cleaned_path") or "")
    if rec.get("cleaned_path") and cleaned.is_file():
        rows = _read_jsonl(cleaned, limit)
    else:
        layout = _layout_of(rec, raw)
        rows = [e for row in raw for e in _rows.examples(row, layout)][:limit]
    # Older data has no list of columns saved with it.
    report = {"columns": _rows.columns_of(raw), "layout": _layout_of(rec, raw).as_dict() if raw else {}, **report}
    return {
        "ok": True,
        "dataset": {
            "id": rec["id"],
            "project_id": rec["project_id"],
            "name": rec["name"],
            "source": rec["source"],
            "source_ref": rec["source_ref"],
            "row_count": rec["row_count"],
            "size_bytes": rec["size_bytes"],
            "pii_redacted": rec["pii_redacted"],
            "duplicates_removed": rec["duplicates_removed"],
            "leakage_overlap": rec["leakage_overlap"],
            "status": rec["status"],
            "created_at": rec["created_at"],
            "report": report,
        },
        "preview_rows": rows,
    }


def _scrub_row_values(row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    cleaned: dict[str, Any] = {}
    redactions = 0
    for k, v in row.items():
        if isinstance(v, str):
            res = _dpdp.scrub(v)
            if isinstance(res, tuple) and len(res) >= 2:
                cleaned[k] = str(res[0])
                counts = res[1] or {}
                redactions += sum(int(x or 0) for x in counts.values()) if isinstance(counts, dict) else 0
            elif isinstance(res, dict):
                cleaned[k] = res.get("text", v)
                counts = res.get("counts") or {}
                redactions += sum(int(x or 0) for x in counts.values()) if isinstance(counts, dict) else 0
            else:
                cleaned[k] = str(res)
        elif isinstance(v, list):
            new_list = []
            for item in v:
                if isinstance(item, dict):
                    sub, c = _scrub_row_values(item)
                    redactions += c
                    new_list.append(sub)
                else:
                    new_list.append(item)
            cleaned[k] = new_list
        else:
            cleaned[k] = v
    return cleaned, redactions


def validate_and_clean_dataset(owner_email: str, dataset_id: str, choice: dict[str, Any] | None = None) -> dict[str, Any]:
    """Turn the file's rows into training examples, using the columns found or the ones the user chose."""
    rec = _get_dataset_row(owner_email, dataset_id)
    raw_rows = _read_jsonl(pathlib.Path(rec.get("file_path") or ""))
    if not raw_rows:
        raise HTTPException(status_code=404, detail="This data is no longer on the server. Upload the file again.")
    columns = _rows.columns_of(raw_rows)
    try:
        layout = _rows.layout_from(choice, columns) if choice else _layout_of(rec, raw_rows)
    except _rows.UnreadableFile as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    seen: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    masked = duplicates = incomplete = 0
    for row in raw_rows:
        found = _rows.examples(row, layout)
        incomplete += not found
        for example in found:
            clean, hidden = _scrub_row_values(example)
            key = "\x00".join(str(clean.get(k) or "").strip().lower() for k in ("instruction", "input", "output"))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            masked += hidden
            cleaned.append(clean)
    if not cleaned:
        if layout.kind == "pairs":
            detail = f"No row has text in both \"{layout.question}\" and \"{layout.answer}\". Choose other columns, or fill in the answers and upload the file again."
        else:
            detail = "No usable text was found in this file. Choose other columns, or upload another file."
        raise HTTPException(status_code=422, detail=detail)

    ds_dir = safe_resolve_under(user_workspace_dir(owner_email), "datasets", dataset_id)
    ds_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = safe_resolve_under(ds_dir, "cleaned.jsonl")
    cleaned_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned) + "\n", encoding="utf-8")
    report = {
        "columns": columns,
        "layout": layout.as_dict(),
        "input_rows": len(raw_rows),
        "cleaned_rows": len(cleaned),
        "pii_redacted": masked,
        "duplicates_removed": duplicates,
        "incomplete_rows": incomplete,
        "checked_at": now_iso(),
    }
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_user_datasets SET cleaned_path=?, row_count=?, pii_redacted=?, duplicates_removed=?, leakage_overlap=0, status=?, report_json=?, updated_at=? "
            "WHERE id=? AND owner_email=?",
            (str(cleaned_path), len(cleaned), masked, duplicates, "cleaned", json.dumps(report, ensure_ascii=False), now_iso(), dataset_id, owner_email.lower()),
        )
    _sync_dataset_to_cloud(owner_email, dataset_id)
    return preview_dataset(owner_email, dataset_id)


def search_hf_datasets(owner_email: str, query: str, limit: int = 12) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        raise HTTPException(status_code=422, detail="Enter keywords to search Hugging Face datasets.")
    hf_tok = _user_hf_token(owner_email)
    headers = {"Authorization": f"Bearer {hf_tok}"} if hf_tok else {}
    try:
        r = requests.get(
            "https://huggingface.co/api/datasets",
            params={"search": q, "sort": "downloads", "direction": "-1", "limit": max(1, min(limit, 24))},
            headers=headers,
            timeout=12,
        )
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Hugging Face dataset search failed (HTTP {r.status_code}).")
        items = r.json() if r.content else []
    except HTTPException:
        raise
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach Hugging Face datasets catalog.")
    return {
        "ok": True,
        "datasets": [
            {"id": m.get("id"), "downloads": int(m.get("downloads") or 0), "likes": int(m.get("likes") or 0)}
            for m in items if m.get("id")
        ],
    }


def import_hf_dataset(owner_email: str, dataset_ref: str, project_id: str = "") -> dict[str, Any]:
    ref = (dataset_ref or "").strip()
    if not HF_REPO_RE.match(ref):
        raise HTTPException(status_code=422, detail="Enter a valid Hugging Face dataset name like 'owner/dataset-name'.")
    if project_id:
        get_project(owner_email, project_id)
    raw_rows = _hub_rows(ref, _user_hf_token(owner_email))
    parsed = _rows.Parsed(raw_rows, _rows.find_layout(raw_rows), _rows.columns_of(raw_rows))
    return _add_dataset(owner_email, project_id, safe_filename(ref.replace("/", "__") + ".jsonl"), "huggingface", ref, parsed, 0)


_HUB_PAGE = 100  # the most the service gives at once
_HUB_MAX_ROWS = 1000
_HUB_MAX_SECONDS = 25


def _hub_rows(ref: str, token: str) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    base = "https://datasets-server.huggingface.co"
    started = time.monotonic()
    out: list[dict[str, Any]] = []
    try:
        r = requests.get(f"{base}/splits", params={"dataset": ref}, headers=headers, timeout=15)
        splits = (r.json().get("splits") or []) if r.status_code == 200 else []
        if not splits:
            raise HTTPException(status_code=422, detail=f"Hugging Face cannot show the rows of {ref}. It may be private, need approval, or use a format it does not open.")
        split = next((x for x in splits if x.get("split") == "train"), splits[0])
        while len(out) < _HUB_MAX_ROWS and time.monotonic() - started < _HUB_MAX_SECONDS:
            r = requests.get(f"{base}/rows", params={"dataset": ref, "config": split["config"], "split": split["split"], "offset": len(out), "length": _HUB_PAGE}, headers=headers, timeout=15)
            if r.status_code != 200:
                break
            page = [x["row"] for x in r.json().get("rows") or [] if isinstance(x.get("row"), dict)]
            out.extend(page)
            if len(page) < _HUB_PAGE:
                break
    except (requests.RequestException, ValueError) as exc:
        if not out:
            raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc
    if not out:
        raise HTTPException(status_code=422, detail=f"Hugging Face returned no rows for {ref}. Try another one.")
    return out


def search_kaggle_datasets(owner_email: str, query: str) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        raise HTTPException(status_code=422, detail="Enter keywords to search Kaggle datasets.")
    uname, key = _user_kaggle_creds(owner_email)
    if not key:
        raise HTTPException(status_code=422, detail="Connect your Kaggle account in Settings to search Kaggle datasets.")
    try:
        headers, auth = _kaggle_auth(uname, key)
        r = requests.get("https://www.kaggle.com/api/v1/datasets/list", params={"search": q, "page": 1}, headers=headers, auth=auth, timeout=12)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Kaggle search returned HTTP {r.status_code}.")
        items = r.json() if r.content else []
    except HTTPException:
        raise
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach Kaggle datasets catalog.")
    return {
        "ok": True,
        "datasets": [
            {"ref": it.get("ref"), "title": it.get("title") or it.get("ref"), "totalBytes": int(it.get("totalBytes") or 0)}
            for it in items[:15] if it.get("ref")
        ],
    }


def import_kaggle_dataset(owner_email: str, dataset_ref: str, project_id: str = "") -> dict[str, Any]:
    ref = (dataset_ref or "").strip()
    if not HF_REPO_RE.match(ref):
        raise HTTPException(status_code=422, detail="Enter a valid Kaggle dataset reference like 'owner/dataset-slug'.")
    if project_id:
        get_project(owner_email, project_id)
    uname, key = _user_kaggle_creds(owner_email)
    if not key:
        raise HTTPException(status_code=422, detail="Connect your Kaggle account in Settings before importing Kaggle datasets.")

    ds_id = f"ds-{uuid.uuid4().hex[:12]}"
    ds_dir = safe_resolve_under(user_workspace_dir(owner_email), "datasets", ds_id)
    ds_dir.mkdir(parents=True, exist_ok=True)
    zip_path = safe_resolve_under(ds_dir, "archive.zip")

    headers, auth = _kaggle_auth(uname, key)
    owner_slug, ds_slug = ref.split("/", 1)
    try:
        with requests.get(
            f"https://www.kaggle.com/api/v1/datasets/download/{owner_slug}/{ds_slug}",
            headers=headers,
            auth=auth,
            stream=True,
            timeout=30,
        ) as r:
            if r.status_code != 200:
                raise HTTPException(status_code=422, detail=f"Kaggle rejected dataset download for '{ref}' (HTTP {r.status_code}).")
            written = 0
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    written += len(chunk)
                    if written > MAX_DATASET_BYTES:
                        raise HTTPException(status_code=413, detail="This Kaggle dataset is larger than 50 MB. Choose a smaller one, or upload a part of it.")
                    f.write(chunk)
    except HTTPException:
        raise
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Failed downloading dataset from Kaggle.")

    try:
        raw_bytes = zip_path.read_bytes()
    finally:
        shutil.rmtree(ds_dir, ignore_errors=True)
    parsed = _parse_dataset("archive.zip", raw_bytes)
    return _add_dataset(owner_email, project_id, safe_filename(ds_slug), "kaggle", ref, parsed, len(raw_bytes))


def get_user_dataset_record(owner_email: str, dataset_id: str) -> dict[str, Any]:
    rec = _get_dataset_row(owner_email, dataset_id)
    report: dict[str, Any] = {}
    try:
        report = json.loads(rec.get("report_json") or "{}")
    except ValueError:
        report = {}
    target = pathlib.Path(rec.get("cleaned_path") or rec.get("file_path") or "")
    rows: list[dict[str, Any]] = []
    if target.is_file():
        for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
            if len(rows) >= 50:
                break
    st = str(rec.get("status") or "uploaded")
    approved = bool(report.get("approved")) or st == "approved"
    return {
        "dataset_id": rec["id"],
        "id": rec["id"],
        "owner_email": rec["owner_email"],
        "project_id": rec.get("project_id") or "",
        "filename": rec.get("name") or "",
        "name": rec.get("name") or "",
        "source": rec.get("source") or "upload",
        "source_ref": rec.get("source_ref") or "",
        "row_count": int(rec.get("row_count") or 0),
        "size_bytes": int(rec.get("size_bytes") or 0),
        "pii_redacted": int(rec.get("pii_redacted") or 0),
        "duplicates_removed": int(rec.get("duplicates_removed") or 0),
        "leakage_overlap": int(rec.get("leakage_overlap") or 0),
        "status": st,
        "approved": approved,
        "approved_by": str(report.get("approved_by") or ""),
        "approved_at": str(report.get("approved_at") or ""),
        "created_at": rec.get("created_at") or "",
        "updated_at": rec.get("updated_at") or "",
        "report": report,
        "preview": rows[:10],
        "rows": rows,
    }


def approve_user_dataset(owner_email: str, dataset_id: str, approved: bool = True) -> dict[str, Any]:
    rec = _get_dataset_row(owner_email, dataset_id)
    report: dict[str, Any] = {}
    try:
        report = json.loads(rec.get("report_json") or "{}")
    except ValueError:
        report = {}
    ts = now_iso()
    status = "approved" if approved else "rejected"
    report["approved"] = bool(approved)
    report["approved_by"] = owner_email.lower()
    report["approved_at"] = ts
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_user_datasets SET status=?, report_json=?, updated_at=? WHERE id=? AND owner_email=?",
            (status, json.dumps(report, ensure_ascii=False), ts, rec["id"], owner_email.lower()),
        )
    _sync_dataset_to_cloud(owner_email, rec["id"])
    return {
        "dataset_id": rec["id"],
        "approved": bool(approved),
        "status": status,
        "approved_by": owner_email.lower(),
        "approved_at": ts,
    }


def delete_dataset(owner_email: str, dataset_id: str) -> dict[str, Any]:
    rec = _get_dataset_row(owner_email, dataset_id)
    ds_dir = safe_resolve_under(user_workspace_dir(owner_email), "datasets", dataset_id)
    if ds_dir.is_dir():
        shutil.rmtree(ds_dir, ignore_errors=True)
    with _db.get_db() as conn:
        conn.execute("DELETE FROM v3_user_datasets WHERE id=? AND owner_email=?", (rec["id"], owner_email.lower()))
    _cloud.delete(owner_email, "datasets", dataset_id)
    return {"ok": True, "deleted_id": dataset_id}


# ---------------------------------------------------------------------------
# Training Configuration, Preflight, Notebooks, Kaggle Runs & SSE
# ---------------------------------------------------------------------------
def validate_training_config(payload: dict[str, Any]) -> dict[str, Any]:
    preset = str(payload.get("preset") or "balanced").strip().lower()
    if preset not in PRESET_DEFAULTS:
        raise HTTPException(status_code=422, detail="Training speed preset must be Fast, Balanced, or High Quality.")
    defaults = PRESET_DEFAULTS[preset]

    base_model_id = str(payload.get("base_model_id") or "").strip()
    if not HF_REPO_RE.match(base_model_id):
        raise HTTPException(status_code=422, detail="Choose a valid starter model or Hugging Face model repository.")

    out_name = str(payload.get("output_model_name") or "").strip()
    if not MODEL_NAME_RE.match(out_name):
        raise HTTPException(
            status_code=422,
            detail="Output model name must be 2–64 characters (letters, numbers, dots, underscores, or hyphens; start with letter or digit).",
        )

    method = str(payload.get("method") or defaults["method"]).strip().lower()
    if method not in ("qlora", "lora", "full"):
        raise HTTPException(status_code=422, detail="Fine-tuning method must be QLoRA, LoRA, or Full.")

    quant = str(payload.get("quantization") or defaults["quantization"]).strip().lower()
    if quant not in ("4bit", "8bit", "16bit"):
        raise HTTPException(status_code=422, detail="Quantization must be 4bit, 8bit, or 16bit.")

    try:
        epochs = int(payload.get("epochs") if payload.get("epochs") not in (None, "") else defaults["epochs"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Epochs must be a whole number between 1 and 20.")
    if not (1 <= epochs <= 20):
        raise HTTPException(status_code=422, detail="Epochs must be between 1 and 20.")

    try:
        lr = float(payload.get("learning_rate") if payload.get("learning_rate") not in (None, "") else defaults["learning_rate"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Learning rate must be a valid decimal between 0.000001 and 0.01.")
    if not (1e-6 <= lr <= 1e-2):
        raise HTTPException(status_code=422, detail="Learning rate must be between 1e-6 and 1e-2.")

    try:
        rank = int(payload.get("lora_rank") if payload.get("lora_rank") not in (None, "") else defaults["lora_rank"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="LoRA rank must be an integer between 4 and 128.")
    if not (4 <= rank <= 128):
        raise HTTPException(status_code=422, detail="LoRA rank must be between 4 and 128.")

    try:
        batch = int(payload.get("batch_size") if payload.get("batch_size") not in (None, "") else defaults["batch_size"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Batch size must be an integer between 1 and 32.")
    if not (1 <= batch <= 32):
        raise HTTPException(status_code=422, detail="Batch size must be between 1 and 32.")

    try:
        max_seq_len = int(payload.get("max_seq_len") if payload.get("max_seq_len") not in (None, "") else defaults["max_seq_len"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Max sequence length must be an integer between 128 and 8192.")
    if not (128 <= max_seq_len <= 8192):
        raise HTTPException(status_code=422, detail="Max sequence length must be between 128 and 8192.")

    return {
        "preset": preset,
        "base_model_id": base_model_id,
        "output_model_name": out_name,
        "project_id": str(payload.get("project_id") or "").strip(),
        "dataset_id": str(payload.get("dataset_id") or "").strip(),
        "method": method,
        "quantization": quant,
        "epochs": epochs,
        "learning_rate": lr,
        "lora_rank": rank,
        "batch_size": batch,
        "max_seq_len": max_seq_len,
    }


def _estimate_vram_gb(cfg: dict[str, Any]) -> float:
    mid = cfg["base_model_id"].lower()
    params_b = 0.5
    m = re.search(r"(\d+(?:\.\d+)?)b", mid)
    if m:
        params_b = max(0.5, float(m.group(1)))
    q_factor = 0.7 if cfg["quantization"] == "4bit" else (1.2 if cfg["quantization"] == "8bit" else 2.4)
    if cfg["method"] == "full":
        q_factor *= 2.5
    overhead = 1.6 + (cfg["batch_size"] * cfg["max_seq_len"]) / 2048.0 * 1.4
    return round(params_b * q_factor + overhead, 2)


def run_preflight(owner_email: str, payload: dict[str, Any]) -> dict[str, Any]:
    cfg = validate_training_config(payload)
    if cfg["project_id"]:
        get_project(owner_email, cfg["project_id"])
    ds = _get_dataset_row(owner_email, cfg["dataset_id"]) if cfg["dataset_id"] else None
    vram_gb = _estimate_vram_gb(cfg)
    fits_t4 = vram_gb <= 14.8
    vault = vault_status_for(owner_email)
    warnings = []
    if not ds:
        warnings.append("Select or upload a dataset before launching training.")
    elif ds.get("status") != "cleaned":
        warnings.append("Click 'Validate & Clean Data' on your dataset to remove sensitive PII before training.")
    if not vault["huggingface"]["connected"]:
        warnings.append("Connect your Hugging Face account in Settings to save trained weights to your Hub.")
    if not vault["kaggle"]["connected"]:
        warnings.append("Connect your Kaggle account in Settings for cloud T4 training (or download a Colab/Kaggle notebook).")
    if not fits_t4:
        warnings.append(f"Estimated memory ({vram_gb} GB) may exceed a 16 GB T4 GPU. Try Fast preset or 4-bit QLoRA.")

    return {
        "ok": True,
        "ready_for_cloud_training": bool(ds and fits_t4 and vault["huggingface"]["connected"] and vault["kaggle"]["connected"]),
        "ready_for_notebook_export": bool(fits_t4),
        "estimated_vram_gb": vram_gb,
        "t4_vram_limit_gb": 16.0,
        "fits_free_t4": fits_t4,
        "dataset_ready": bool(ds),
        "dataset_cleaned": bool(ds and ds.get("status") == "cleaned"),
        "hf_connected": vault["huggingface"]["connected"],
        "kaggle_connected": vault["kaggle"]["connected"],
        "warnings": warnings,
        "config": cfg,
    }


def _validate_notebook_ast(nb_dict: dict[str, Any]) -> None:
    nb_obj = nbformat.from_dict(nb_dict)
    nbformat.validate(nb_obj)
    for idx, cell in enumerate(nb_obj.cells):
        if cell.cell_type != "code":
            continue
        src_txt = "".join(cell.source) if isinstance(cell.source, list) else str(cell.source or "")
        cleaned = _notebooks._strip_notebook_magics(src_txt)
        if not cleaned.strip():
            continue
        try:
            ast.parse(cleaned)
        except SyntaxError as exc:
            raise HTTPException(status_code=500, detail=f"Generated notebook cell {idx + 1} syntax verification failed: {exc.msg}")


def generate_validated_notebook(owner_email: str, kind: str, payload: dict[str, Any], custom_rows: list[dict[str, Any]] | None = None) -> tuple[str, bytes]:
    cfg = validate_training_config(payload)
    vault = vault_status_for(owner_email)
    hf_user = vault["huggingface"]["username"] or "your-hf-username"
    ds_name = "your-dataset"
    if cfg["dataset_id"]:
        ds = _get_dataset_row(owner_email, cfg["dataset_id"])
        ds_name = ds.get("source_ref") or ds.get("name") or ds_name

    nb_cfg = {
        "base_model": cfg["base_model_id"],
        "dataset_id": ds_name,
        "method": cfg["method"],
        "quantization": cfg["quantization"],
        "epochs": cfg["epochs"],
        "lr": cfg["learning_rate"],
        "batch_size": cfg["batch_size"],
        "max_seq_len": cfg["max_seq_len"],
        "hf_repo_id": f"{hf_user}/{cfg['output_model_name']}",
        # the generator embeds these in the notebook, so they must be carried through
        "output_model_name": cfg["output_model_name"],
        "developer_name": str(payload.get("developer_name") or "").strip(),
        "private": True,
        "custom_rows": custom_rows or [],
    }
    nb_kind = (kind or "auto").strip().lower()
    if nb_kind not in ("auto", "manual"):
        raise HTTPException(status_code=422, detail="Notebook kind must be 'auto' or 'manual'.")
    nb_dict = _notebooks.generate_auto_notebook(nb_cfg) if nb_kind == "auto" else _notebooks.generate_manual_notebook(nb_cfg)
    _validate_notebook_ast(nb_dict)
    raw = (json.dumps(nb_dict, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fname = safe_filename(f"kaveri_v3_{cfg['output_model_name']}_{nb_kind}.ipynb")
    return fname, raw


def _push_kaggle_kernel(uname: str, key: str, kernel_dir: pathlib.Path, title: str, slug: str, env: dict[str, str]) -> tuple[bool, str, str]:
    nb_file = kernel_dir / "train_kaveri_v3.ipynb"
    meta = {
        "id": f"{uname}/{slug}",
        "title": title[:50],
        "code_file": nb_file.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    headers, auth = _kaggle_auth(uname, key)
    headers = {**headers, "Content-Type": "application/json"}
    body = {
        "slug": meta["id"],
        "newTitle": meta["title"],
        "text": nb_file.read_text(encoding="utf-8"),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": True,
    }
    try:
        r = requests.post("https://www.kaggle.com/api/v1/kernels/push", json=body, headers=headers, auth=auth, timeout=20)
        if r.status_code in (200, 201):
            resp = r.json() if r.content else {}
            return True, _norm_kernel_ref(str(resp.get("ref") or meta["id"])), "Kernel queued on Kaggle T4."
        return False, meta["id"], f"Kaggle returned HTTP {r.status_code}: {redact_secrets(r.text[:250])}"
    except requests.RequestException as exc:
        return False, meta["id"], f"Could not reach Kaggle kernels service: {redact_secrets(str(exc)[:180])}"


def _upsert_run_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_training_runs "
            "(id, owner_email, project_id, dataset_id, base_model_id, output_model_name, preset, config_json, "
            "compute_target, kaggle_kernel_ref, status, progress, error_message, logs_json, artifacts_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), rec.get("project_id") or "", rec.get("dataset_id") or "",
                rec.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct", rec.get("output_model_name") or "model",
                rec.get("preset") or "balanced", rec.get("config_json") or "{}",
                rec.get("compute_target") or "kaggle_t4", rec.get("kaggle_kernel_ref") or "",
                rec.get("status") or "queued", int(rec.get("progress") or 0),
                rec.get("error_message") or "", rec.get("logs_json") or "[]",
                rec.get("artifacts_json") or "{}", rec.get("created_at") or now_iso(), rec.get("updated_at") or now_iso(),
            ),
        )


def _sync_run_to_cloud(owner_email: str, run_id: str) -> None:
    if not _cloud.is_active(owner_email):
        return
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_training_runs WHERE id=? AND owner_email=?", (run_id, owner_email.lower())).fetchone()
    if row is not None:
        _cloud.put(owner_email, "runs", run_id, dict(row))


def start_training_run(owner_email: str, payload: dict[str, Any]) -> dict[str, Any]:
    cfg = validate_training_config(payload)
    if cfg["project_id"]:
        get_project(owner_email, cfg["project_id"])
    if not cfg["dataset_id"]:
        raise HTTPException(status_code=422, detail="Select or upload a dataset before starting training.")
    ds = _get_dataset_row(owner_email, cfg["dataset_id"])
    train_rows = _dataset_rows_for_training(owner_email, ds)

    vault = vault_status_for(owner_email)
    hf_tok = _user_hf_token(owner_email)
    kg_user, kg_key = _user_kaggle_creds(owner_email)
    if not hf_tok or not kg_key:
        raise HTTPException(
            status_code=422,
            detail="Connect both your Hugging Face and Kaggle accounts in Settings to launch Cloud T4 training, or download the notebook to run in Colab/Kaggle manually.",
        )

    run_id = f"run-{uuid.uuid4().hex[:12]}"
    run_dir = safe_resolve_under(user_workspace_dir(owner_email), "runs", run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    _, nb_bytes = generate_validated_notebook(owner_email, "auto", cfg, custom_rows=train_rows)
    (run_dir / "train_kaveri_v3.ipynb").write_bytes(nb_bytes)

    slug = re.sub(r"[^a-z0-9-]+", "-", f"kaveri-{cfg['output_model_name']}-{run_id[-6:]}".lower()).strip("-")[:50]
    ok, kernel_ref, detail_msg = _push_kaggle_kernel(kg_user, kg_key, run_dir, f"Kaveri V3 {cfg['output_model_name']}", slug, clean_env())

    ts = now_iso()
    status = "queued" if ok else "failed"
    progress = 15 if ok else 0
    err_msg = "" if ok else detail_msg
    logs = [
        {"ts": ts, "level": "info", "message": f"Prepared training job for {cfg['base_model_id']} using dataset {ds['name']} ({len(train_rows)} row(s) embedded in the notebook)."},
        {"ts": ts, "level": "success" if ok else "error", "message": detail_msg},
    ]

    _db.init_db()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_training_runs "
            "(id, owner_email, project_id, dataset_id, base_model_id, output_model_name, preset, config_json, compute_target, kaggle_kernel_ref, status, progress, error_message, logs_json, artifacts_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, owner_email.lower(), cfg["project_id"], cfg["dataset_id"], cfg["base_model_id"], cfg["output_model_name"], cfg["preset"], json.dumps(cfg), "kaggle_t4", kernel_ref, status, progress, err_msg, json.dumps(logs), "{}", ts, ts),
        )
    _sync_run_to_cloud(owner_email, run_id)
    if not ok:
        add_notification(owner_email, "error", "Training Launch Blocked", detail_msg)
        return get_training_run(owner_email, run_id)

    add_notification(owner_email, "info", "Training Started", f"Submitted {cfg['output_model_name']} to Kaggle T4 ({kernel_ref}).")
    return get_training_run(owner_email, run_id)


def list_training_runs(owner_email: str) -> list[dict[str, Any]]:
    _db.init_db()
    if _cloud.is_active(owner_email):
        for blob in _cloud.list_bucket(owner_email, "runs", limit=30):
            if isinstance(blob, dict):
                _upsert_run_row(blob)
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM v3_training_runs WHERE owner_email=? ORDER BY created_at DESC",
            (owner_email.lower(),),
        ).fetchall()
    return [_format_run_row(dict(r)) for r in rows]


def _format_run_row(r: dict[str, Any]) -> dict[str, Any]:
    for jf, key in (("config_json", "config"), ("logs_json", "logs"), ("artifacts_json", "artifacts")):
        try:
            r[key] = json.loads(r.pop(jf) or ("[]" if key == "logs" else "{}"))
        except ValueError:
            r[key] = [] if key == "logs" else {}
    return r


def get_training_run(owner_email: str, run_id: str) -> dict[str, Any]:
    _db.init_db()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_training_runs WHERE id=?", (run_id,)).fetchone()
    if row is None and _cloud.is_active(owner_email):
        blob = _cloud.get(owner_email, "runs", run_id)
        if isinstance(blob, dict):
            _upsert_run_row(blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_training_runs WHERE id=?", (run_id,)).fetchone()
    rec = _assert_row_owner(row, owner_email, "Training run")
    return _format_run_row(rec)



# ---------------------------------------------------------------------------
# Last-mile training helpers: embedded dataset (G1) + Kaggle outputs / model
# registration (G2). Both are real network/file effects; no simulated data.
# ---------------------------------------------------------------------------
_MAX_EMBED_ROWS = 1500
_MAX_EMBED_BYTES = 1_500_000
_MAX_OUTPUT_FILES = 80
_MAX_OUTPUT_BYTES = 1_500_000_000


def _dataset_rows_for_training(owner_email: str, ds_row: dict[str, Any], limit: int = _MAX_EMBED_ROWS, max_bytes: int = _MAX_EMBED_BYTES, with_text: bool = False) -> list[dict[str, Any]]:
    """Question and answer rows. Plain text has no question, so it is included only when asked for."""
    cleaned = pathlib.Path(str(ds_row.get("cleaned_path") or ""))
    if ds_row.get("cleaned_path") and cleaned.is_file():
        found = _read_jsonl(cleaned)
    else:
        raw = _read_jsonl(pathlib.Path(str(ds_row.get("file_path") or "")))
        layout = _layout_of(ds_row, raw)
        found = [e for row in raw for e in _rows.examples(row, layout)]
    rows: list[dict[str, Any]] = []
    total = 0
    for r in found:
        ask = "\n\n".join(t for t in (str(r.get("instruction") or "").strip(), str(r.get("input") or "").strip()) if t)
        reply = str(r.get("output") or "").strip()
        if not reply or not (ask or with_text):
            continue
        rec = {"instruction": ask, "input": "", "output": reply}
        total += len(json.dumps(rec, ensure_ascii=False).encode("utf-8")) + 1
        if len(rows) >= limit or total > max_bytes:
            break
        rows.append(rec)
    return rows


def _kaggle_fetch_outputs(kg_user: str, kg_key: str, kref: str, dest_dir: pathlib.Path) -> tuple[list[dict[str, Any]], str]:
    """List + download a finished Kaggle kernel's output files and log."""
    headers, auth = _kaggle_auth(kg_user, kg_key)
    u_slug, k_slug = _norm_kernel_ref(kref).split("/", 1)
    dest_dir.mkdir(parents=True, exist_ok=True)
    files_out: list[dict[str, Any]] = []
    log_text = ""
    total_bytes = 0
    page_token = ""
    for _ in range(12):
        params = {"userName": u_slug, "kernelSlug": k_slug, "pageSize": 50}
        if page_token:
            params["pageToken"] = page_token
        r = requests.get(
            "https://www.kaggle.com/api/v1/kernels/output",
            params=params,
            headers=headers,
            auth=auth,
            timeout=25,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Kaggle output list returned HTTP {r.status_code}")
        data = r.json() if r.content else {}
        if isinstance(data, list):
            entries, page_log, page_token = data, "", ""
        else:
            entries = data.get("files") or data.get("data") or []
            page_log = str(data.get("log") or "")
            page_token = str(data.get("nextPageToken") or data.get("next_page_token") or "")
        log_text += page_log
        for item in entries:
            if len(files_out) >= _MAX_OUTPUT_FILES:
                break
            if not isinstance(item, dict):
                continue
            fname = str(item.get("fileName") or item.get("file_name") or item.get("name") or "").strip()
            url = str(item.get("url") or "").strip()
            if not fname or not url:
                continue
            rel_parts = [safe_filename(part) for part in fname.replace("\\", "/").split("/") if part and part not in (".", "..")]
            rel_name = "/".join(p for p in rel_parts if p)
            if not rel_name:
                continue
            dest = safe_resolve_under(dest_dir, rel_name)
            if dest.exists():
                stem, suffix = dest.stem, dest.suffix
                n = 1
                while dest.exists():
                    dest = dest.with_name(f"{stem}-{n}{suffix}")
                    n += 1
                rel_name = dest.relative_to(dest_dir).as_posix()
            # Pre-signed storage URLs reject a Kaggle auth header; only send credentials to kaggle.com
            get_headers = headers if "kaggle.com" in url else {}
            fr = requests.get(url, headers=get_headers, timeout=180)
            if fr.status_code != 200:
                continue
            content = fr.content
            if total_bytes + len(content) > _MAX_OUTPUT_BYTES:
                break
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            total_bytes += len(content)
            files_out.append({"name": rel_name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        if not page_token:
            break
    return files_out, log_text


def _register_model_from_outputs(owner_email: str, rec: dict[str, Any], out_dir: pathlib.Path) -> dict[str, Any] | None:
    """Create a ready model record from fetched kernel outputs (weights + tokenizer + docs)."""
    try:
        _db.init_db()
        with _db.get_db() as conn:
            ex = conn.execute(
                "SELECT id FROM v3_models WHERE owner_email=? AND run_id=? LIMIT 1",
                (owner_email.lower(), rec["id"]),
            ).fetchone()
        if ex is not None:
            return get_model_record(owner_email, str(ex["id"]))
        name = str(rec.get("output_model_name") or "").strip()
        if not MODEL_NAME_RE.match(name):
            name = "kaveri-model"
        base = str(rec.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct")
        mod_id = f"mod-{uuid.uuid4().hex[:12]}"
        art_dir = safe_resolve_under(user_workspace_dir(owner_email), "models", mod_id)
        art_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(out_dir.rglob("*")):
            if src.is_file():
                if src.name in ("__results__.html", "__notebook__.ipynb"):
                    continue
                rel = src.relative_to(out_dir).as_posix()
                if rel.startswith("kaveri_final_model/"):
                    rel = rel[len("kaveri_final_model/"):]
                if not rel:
                    continue
                dst = safe_resolve_under(art_dir, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        u = _db.get_user(owner_email.lower()) or {}
        dev_name = str(u.get("org") or owner_email.split("@")[0]).strip() or "Kaveri User"
        hf_repo = ""
        try:
            hf_user = str((vault_status_for(owner_email).get("huggingface") or {}).get("username") or "").strip()
            if hf_user:
                hf_repo = f"{hf_user}/{name}"
        except Exception:
            hf_repo = ""
        local = rec.get("compute_target") == "local_computer"
        card_md, _ = _build_model_artifacts(art_dir, name, dev_name, base, hf_repo, "LoRA (full precision, CPU)" if local else "QLoRA (4-bit NF4)")
        manifest: dict[str, str] = {}
        for p in sorted(art_dir.rglob("*")):
            if p.is_file() and p.name != "sha256_manifest.json":
                manifest[p.relative_to(art_dir).as_posix()] = _signing.compute_file_sha256(str(p))
        (art_dir / "sha256_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        ts = now_iso()
        with _db.get_db() as conn:
            conn.execute(
                "INSERT INTO v3_models (id, owner_email, project_id, run_id, name, base_model_id, hf_repo_id, artifact_dir, model_card_md, sha256_manifest_json, published_url, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (mod_id, owner_email.lower(), rec.get("project_id") or "", rec["id"], name, base, hf_repo, str(art_dir), card_md, json.dumps(manifest), "", "ready", ts, ts),
            )
        _sync_model_to_cloud(owner_email, mod_id)
        add_notification(owner_email, "success", "Model Ready", f"Trained model '{name}' was saved with SHA-256 checksums.")
        return get_model_record(owner_email, mod_id)
    except Exception:
        return None


def _fetch_run_outputs_and_register(owner_email: str, run_id: str) -> dict[str, Any]:
    """Fetch outputs + log for a completed run, save them, and register the trained model."""
    rec = get_training_run(owner_email, run_id)
    arts = rec.get("artifacts") if isinstance(rec.get("artifacts"), dict) else {}
    if arts.get("files"):
        return rec
    kg_user, kg_key = _user_kaggle_creds(owner_email)
    kref = _norm_kernel_ref(str(rec.get("kaggle_kernel_ref") or ""))
    if not kg_key or "/" not in kref:
        return rec
    run_dir = safe_resolve_under(user_workspace_dir(owner_email), "runs", run_id)
    out_dir = run_dir / "output"
    logs = list(rec.get("logs") or [])
    try:
        files, log_text = _kaggle_fetch_outputs(kg_user, kg_key, kref, out_dir)
    except Exception as exc:
        logs.append({"ts": now_iso(), "level": "warn", "message": f"Could not fetch Kaggle outputs yet: {redact_secrets(str(exc)[:180])}"})
        with _db.get_db() as conn:
            conn.execute(
                "UPDATE v3_training_runs SET logs_json=?, updated_at=? WHERE id=? AND owner_email=?",
                (json.dumps(logs[-40:]), now_iso(), run_id, owner_email.lower()),
            )
        _sync_run_to_cloud(owner_email, run_id)
        return get_training_run(owner_email, run_id)
    weights = [f["name"] for f in files if f["name"].lower().endswith((".safetensors", ".bin", ".gguf", ".pt"))]
    artifacts: dict[str, Any] = {
        "files": files,
        "total_bytes": sum(int(f.get("bytes") or 0) for f in files),
        "artifact_dir": str(out_dir),
        "weights": weights,
        "fetched_at": now_iso(),
    }
    if log_text:
        (out_dir / "kaggle_kernel.log").write_text(log_text, encoding="utf-8", errors="replace")
        artifacts["log_file"] = "kaggle_kernel.log"
        artifacts["log_chars"] = len(log_text)
    logs.append({"ts": now_iso(), "level": "info", "message": f"Fetched {len(files)} Kaggle output file(s), {artifacts['total_bytes']} bytes."})
    if log_text:
        tail = " ".join(log_text.split())[-180:]
        logs.append({"ts": now_iso(), "level": "info", "message": f"Kernel log tail: {redact_secrets(tail)}"})
    model = _register_model_from_outputs(owner_email, rec, out_dir) if weights else None
    if model:
        artifacts["model_id"] = model.get("id", "")
        logs.append({"ts": now_iso(), "level": "success", "message": f"Registered trained model '{rec.get('output_model_name')}' with {len(weights)} weight file(s)."})
    elif not weights:
        logs.append({"ts": now_iso(), "level": "warn", "message": "Kernel finished but no weight files (.safetensors/.bin/.gguf) were found in its output."})
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_training_runs SET artifacts_json=?, logs_json=?, updated_at=? WHERE id=? AND owner_email=?",
            (json.dumps(artifacts), json.dumps(logs[-40:]), now_iso(), run_id, owner_email.lower()),
        )
    _sync_run_to_cloud(owner_email, run_id)
    return get_training_run(owner_email, run_id)


def _kaggle_error_tail(kg_user: str, kg_key: str, kref: str) -> str:
    """Fetch a compact redacted error summary from a failed Kaggle kernel log."""
    norm = _norm_kernel_ref(kref)
    if not kg_key or "/" not in norm:
        return ""
    u_slug, k_slug = norm.split("/", 1)
    headers, auth = _kaggle_auth(kg_user, kg_key)
    try:
        r = requests.get(
            "https://www.kaggle.com/api/v1/kernels/output",
            params={"userName": u_slug, "kernelSlug": k_slug, "pageSize": 1},
            headers=headers,
            auth=auth,
            timeout=10,
        )
        if r.status_code != 200 or not r.content:
            return ""
        payload = r.json()
        if not isinstance(payload, dict):
            return ""
        log_raw = str(payload.get("log") or "")
        if not log_raw:
            return ""
        if log_raw.lstrip().startswith("["):
            try:
                arr = json.loads(log_raw)
                if isinstance(arr, list):
                    log_raw = "".join(str(x.get("data") or "") for x in arr if isinstance(x, dict))
            except Exception:
                pass
        clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", log_raw)
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if not lines:
            return ""
        err_keys = ("Error", "Exception", "Traceback", "CUDA out of memory", "RuntimeError", "AssertionError", "SyntaxError")
        picked = ""
        for ln in reversed(lines):
            if any(k in ln for k in err_keys):
                picked = ln
                break
        if not picked:
            picked = " | ".join(lines[-2:])
        return redact_secrets(picked)[:320]
    except Exception:
        return ""


def poll_training_run(owner_email: str, run_id: str) -> dict[str, Any]:
    rec = get_training_run(owner_email, run_id)
    kg_user, kg_key = _user_kaggle_creds(owner_email)
    kref = _norm_kernel_ref(str(rec.get("kaggle_kernel_ref") or ""))
    if not kg_key or not kref or "/" not in kref:
        return rec

    headers, auth = _kaggle_auth(kg_user, kg_key)
    u_slug, k_slug = kref.split("/", 1)
    try:
        r = requests.get(
            "https://www.kaggle.com/api/v1/kernels/status",
            params={"userName": u_slug, "kernelSlug": k_slug},
            headers=headers,
            auth=auth,
            timeout=12,
        )
        if r.status_code == 200:
            data = r.json() if r.content else {}
            kstatus = str(data.get("status") or "").lower()
            logs = list(rec.get("logs") or [])
            status = rec["status"]
            progress = rec["progress"]
            err = rec.get("error_message") or ""
            if "complete" in kstatus:
                status = "completed"
                progress = 100
            elif "running" in kstatus:
                status = "running"
                progress = max(45, progress)
            elif "error" in kstatus or "cancel" in kstatus:
                status = "failed"
                raw_fail = str(data.get("failureMessage") or "").strip()
                if raw_fail:
                    err = raw_fail
                else:
                    tail = _kaggle_error_tail(kg_user, kg_key, kref)
                    err = f"Kaggle kernel {kstatus}: {tail}" if tail else f"Kaggle reported status: {kstatus}"
            logs.append({"ts": now_iso(), "level": "info", "message": f"Polled Kaggle status: {kstatus or status}."})
            logs = logs[-25:]
            with _db.get_db() as conn:
                conn.execute(
                    "UPDATE v3_training_runs SET status=?, progress=?, error_message=?, logs_json=?, updated_at=? WHERE id=? AND owner_email=?",
                    (status, progress, redact_secrets(err), json.dumps(logs), now_iso(), run_id, owner_email.lower()),
                )
            _sync_run_to_cloud(owner_email, run_id)
    except requests.RequestException:
        pass
    updated = get_training_run(owner_email, run_id)
    if str(updated.get("status") or "") == "completed":
        arts = updated.get("artifacts") if isinstance(updated.get("artifacts"), dict) else {}
        if not arts.get("files"):
            updated = _fetch_run_outputs_and_register(owner_email, run_id)
    return updated


# ---------------------------------------------------------------------------
# Evaluations & Hallucination Analysis (Real HF Inference Router — Zero Mocks)
# ---------------------------------------------------------------------------
def _query_hf_router(model_id: str, prompt: str, hf_tok: str) -> tuple[bool, str, str]:
    try:
        r = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={"Authorization": f"Bearer {hf_tok}", "Content-Type": "application/json"},
            json={"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": 0.2},
            timeout=25,
        )
        if r.status_code == 200:
            data = r.json() if r.content else {}
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                txt = str(((choices[0].get("message") or {}).get("content")) or "").strip()
                if txt:
                    return True, txt, ""
            return False, "", "Model returned an empty response."
        msg = ""
        try:
            err_obj = r.json()
            msg = str(err_obj.get("error") or err_obj.get("message") or "")
        except ValueError:
            msg = r.text[:180]
        return False, "", f"Hosted inference unavailable for '{model_id}' (HTTP {r.status_code}): {redact_secrets(msg)}"
    except requests.RequestException as exc:
        return False, "", f"Could not reach Hugging Face Inference Router for '{model_id}': {redact_secrets(str(exc)[:180])}"


def _upsert_eval_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_evaluations "
            "(id, owner_email, project_id, base_model_id, candidate_model_id, prompt, expected_answer, "
            "base_response, candidate_response, metrics_json, hallucination_json, status, error_message, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), rec.get("project_id") or "",
                rec.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct", rec.get("candidate_model_id") or "",
                rec.get("prompt") or "", rec.get("expected_answer") or "",
                rec.get("base_response") or "", rec.get("candidate_response") or "",
                rec.get("metrics_json") or "{}", rec.get("hallucination_json") or "{}",
                rec.get("status") or "completed", rec.get("error_message") or "", rec.get("created_at") or now_iso(),
            ),
        )


def run_evaluation(owner_email: str, payload: dict[str, Any]) -> dict[str, Any]:
    prompt = str(payload.get("prompt") or "").strip()
    if len(prompt) < 3 or len(prompt) > 4000:
        raise HTTPException(status_code=422, detail="Enter a test question or prompt (3–4000 characters).")
    base_model_id = str(payload.get("base_model_id") or "").strip()
    if not HF_REPO_RE.match(base_model_id):
        raise HTTPException(status_code=422, detail="Choose a valid base model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct).")
    cand_model_id = str(payload.get("candidate_model_id") or "").strip()
    if cand_model_id and not HF_REPO_RE.match(cand_model_id):
        raise HTTPException(status_code=422, detail="Candidate model ID must be in 'owner/model-name' format.")
    project_id = str(payload.get("project_id") or "").strip()
    if project_id:
        get_project(owner_email, project_id)
    expected = str(payload.get("expected_answer") or "").strip()[:2000]

    hf_tok = _user_hf_token(owner_email)
    if not hf_tok:
        raise HTTPException(status_code=422, detail="Connect your Hugging Face account in Settings to test models live.")

    base_ok, base_txt, base_err = _query_hf_router(base_model_id, prompt, hf_tok)
    cand_ok, cand_txt, cand_err = (True, "", "")
    if cand_model_id:
        cand_ok, cand_txt, cand_err = _query_hf_router(cand_model_id, prompt, hf_tok)

    metrics: dict[str, Any] = {}
    hal_info: dict[str, Any] = {}
    if base_ok:
        hal_info["base"] = _evaluator.analyze_hallucination(prompt, base_txt)
        if expected:
            metrics["base_token_f1"] = round(_evaluator.compute_token_f1(base_txt, expected), 4)
    if cand_model_id and cand_ok and cand_txt:
        hal_info["candidate"] = _evaluator.analyze_hallucination(prompt, cand_txt)
        if expected:
            metrics["candidate_token_f1"] = round(_evaluator.compute_token_f1(cand_txt, expected), 4)

    errs = [e for e in (base_err, cand_err) if e]
    status = "completed" if (base_ok and (not cand_model_id or cand_ok)) else ("partial" if (base_ok or (cand_model_id and cand_ok)) else "unavailable")
    err_summary = " | ".join(errs)

    ev_id = f"evl-{uuid.uuid4().hex[:12]}"
    ts = now_iso()
    ev_row = {
        "id": ev_id, "owner_email": owner_email.lower(), "project_id": project_id,
        "base_model_id": base_model_id, "candidate_model_id": cand_model_id,
        "prompt": prompt, "expected_answer": expected, "base_response": base_txt,
        "candidate_response": cand_txt, "metrics_json": json.dumps(metrics),
        "hallucination_json": json.dumps(hal_info), "status": status,
        "error_message": err_summary, "created_at": ts,
    }
    _db.init_db()
    _upsert_eval_row(ev_row)
    _cloud.put(owner_email, "evals", ev_id, ev_row)
    return get_evaluation(owner_email, ev_id)


def get_evaluation(owner_email: str, eval_id: str) -> dict[str, Any]:
    _db.init_db()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_evaluations WHERE id=?", (eval_id,)).fetchone()
    if row is None and _cloud.is_active(owner_email):
        blob = _cloud.get(owner_email, "evals", eval_id)
        if isinstance(blob, dict):
            _upsert_eval_row(blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_evaluations WHERE id=?", (eval_id,)).fetchone()
    rec = _assert_row_owner(row, owner_email, "Evaluation")
    for jf, key in (("metrics_json", "metrics"), ("hallucination_json", "hallucination")):
        try:
            rec[key] = json.loads(rec.pop(jf) or "{}")
        except ValueError:
            rec[key] = {}
    return rec


def list_evaluations(owner_email: str) -> list[dict[str, Any]]:
    _db.init_db()
    if _cloud.is_active(owner_email):
        for blob in _cloud.list_bucket(owner_email, "evals", limit=30):
            if isinstance(blob, dict):
                _upsert_eval_row(blob)
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM v3_evaluations WHERE owner_email=? ORDER BY created_at DESC LIMIT 40",
            (owner_email.lower(),),
        ).fetchall()
    out = []
    for row in rows:
        rec = dict(row)
        for jf, key in (("metrics_json", "metrics"), ("hallucination_json", "hallucination")):
            try:
                rec[key] = json.loads(rec.pop(jf) or "{}")
            except ValueError:
                rec[key] = {}
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Models Registry, Model Cards, Verified Bundle ZIP & HF Publishing
# ---------------------------------------------------------------------------
def _sync_model_to_cloud(owner_email: str, model_id: str) -> None:
    if not _cloud.is_active(owner_email):
        return
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_models WHERE id=? AND owner_email=?", (model_id, owner_email.lower())).fetchone()
    if row is None:
        return
    rec = dict(row)
    files_map: dict[str, str] = {}
    art_dir = pathlib.Path(str(rec.get("artifact_dir") or ""))
    if art_dir.is_dir():
        for p in sorted(art_dir.iterdir()):
            if p.is_file() and p.stat().st_size <= 250_000:
                files_map[p.name] = p.read_text(encoding="utf-8", errors="replace")
    _cloud.put(owner_email, "models", model_id, {"row": rec, "files": files_map})


def _hydrate_model_from_cloud(owner_email: str, mod_id: str, blob: dict[str, Any]) -> None:
    rec = blob.get("row") if isinstance(blob, dict) else None
    if not isinstance(rec, dict) or str(rec.get("owner_email") or "").lower() != owner_email.lower():
        return
    art_dir = safe_resolve_under(user_workspace_dir(owner_email), "models", mod_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    files_map = blob.get("files") if isinstance(blob.get("files"), dict) else {}
    for fname, content in files_map.items():
        if isinstance(content, str):
            fpath = safe_resolve_under(art_dir, safe_filename(str(fname)))
            fpath.write_bytes(content.encode("utf-8"))
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_models "
            "(id, owner_email, project_id, run_id, name, base_model_id, hf_repo_id, artifact_dir, "
            "model_card_md, sha256_manifest_json, published_url, status, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                mod_id, owner_email.lower(), rec.get("project_id") or "", rec.get("run_id") or "",
                rec.get("name") or "model", rec.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct",
                rec.get("hf_repo_id") or "", str(art_dir), rec.get("model_card_md") or "",
                rec.get("sha256_manifest_json") or "{}", rec.get("published_url") or "",
                rec.get("status") or "ready", rec.get("created_at") or now_iso(), rec.get("updated_at") or now_iso(),
            ),
        )


def _build_model_artifacts(art_dir: pathlib.Path, model_name: str, dev_name: str, base_model_id: str, hf_repo_id: str,
                           tuning_method: str = "QLoRA (4-bit NF4)") -> tuple[str, dict[str, str]]:
    art_dir.mkdir(parents=True, exist_ok=True)
    card_md = _card_gen.build_rebranded_model_card(
        custom_model_name=model_name,
        developer_name=dev_name or "Kaveri User",
        base_model_id=base_model_id,
        hf_username=hf_repo_id.split("/")[0] if "/" in hf_repo_id else (dev_name or "user"),
        tuning_method=tuning_method,
        metrics={},
    )
    (art_dir / "README.md").write_bytes(card_md.encode("utf-8"))
    if not (art_dir / "Modelfile").is_file():  # local training brings its own, with the right chat layout
        (art_dir / "Modelfile").write_bytes((
            f"# Ollama Modelfile for {model_name}\n"
            f"# Place fused weights or GGUF next to this Modelfile before running `ollama create`\n"
            f"PARAMETER temperature 0.3\n"
            f"SYSTEM \"You are {model_name}, built with Kaveri AI.\"\n"
        ).encode("utf-8"))
    (art_dir / "model_metadata.json").write_bytes(
        (json.dumps({"name": model_name, "base_model_id": base_model_id, "hf_repo_id": hf_repo_id, "created_at": now_iso()}, indent=2) + "\n").encode("utf-8")
    )
    manifest: dict[str, str] = {}
    for p in sorted(art_dir.iterdir()):
        if p.is_file() and p.name != "sha256_manifest.json":
            manifest[p.name] = _signing.compute_file_sha256(str(p))
    (art_dir / "sha256_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return card_md, manifest


def register_model(owner_email: str, payload: dict[str, Any]) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    if not MODEL_NAME_RE.match(name):
        raise HTTPException(status_code=422, detail="Model name must be 2–64 characters (letters, numbers, dots, underscores, or hyphens).")
    base_model_id = str(payload.get("base_model_id") or "").strip()
    if not HF_REPO_RE.match(base_model_id):
        raise HTTPException(status_code=422, detail="Enter a valid base model repository ID like 'Qwen/Qwen2.5-0.5B-Instruct'.")
    hf_repo_id = str(payload.get("hf_repo_id") or "").strip()
    if hf_repo_id and not HF_REPO_RE.match(hf_repo_id):
        raise HTTPException(status_code=422, detail="Hugging Face repo ID must be in 'username/model-name' format.")
    project_id = str(payload.get("project_id") or "").strip()
    if project_id:
        get_project(owner_email, project_id)
    run_id = str(payload.get("run_id") or "").strip()
    if run_id:
        get_training_run(owner_email, run_id)

    u = _db.get_user(owner_email.lower()) or {}
    dev_name = str(u.get("org") or owner_email.split("@")[0]).strip()
    mod_id = f"mod-{uuid.uuid4().hex[:12]}"
    art_dir = safe_resolve_under(user_workspace_dir(owner_email), "models", mod_id)
    card_md, manifest = _build_model_artifacts(art_dir, name, dev_name, base_model_id, hf_repo_id)

    ts = now_iso()
    _db.init_db()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_models (id, owner_email, project_id, run_id, name, base_model_id, hf_repo_id, artifact_dir, model_card_md, sha256_manifest_json, published_url, status, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (mod_id, owner_email.lower(), project_id, run_id, name, base_model_id, hf_repo_id, str(art_dir), card_md, json.dumps(manifest), "", "ready", ts, ts),
        )
    _sync_model_to_cloud(owner_email, mod_id)
    add_notification(owner_email, "success", "Model Saved", f"Saved model '{name}' with verified SHA-256 artifacts.")
    return get_model_record(owner_email, mod_id)


def _format_model_row(rec: dict[str, Any]) -> dict[str, Any]:
    try:
        rec["sha256_manifest"] = json.loads(rec.pop("sha256_manifest_json") or "{}")
    except ValueError:
        rec["sha256_manifest"] = {}
    return rec


def list_models(owner_email: str) -> list[dict[str, Any]]:
    _db.init_db()
    if _cloud.is_active(owner_email):
        for blob in _cloud.list_bucket(owner_email, "models", limit=50):
            row_d = blob.get("row") if isinstance(blob, dict) else None
            if isinstance(row_d, dict) and row_d.get("id"):
                _hydrate_model_from_cloud(owner_email, str(row_d["id"]), blob)
    with _db.get_db() as conn:
        rows = conn.execute("SELECT * FROM v3_models WHERE owner_email=? ORDER BY created_at DESC", (owner_email.lower(),)).fetchall()
    return [_format_model_row(dict(r)) for r in rows]


def get_model_record(owner_email: str, model_id: str) -> dict[str, Any]:
    _db.init_db()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_models WHERE id=?", (model_id,)).fetchone()
    need_cloud = row is None
    if row is not None and str(row["owner_email"] or "").lower() == owner_email.lower():
        ad = str(row["artifact_dir"] or "")
        if not ad or not pathlib.Path(ad).is_dir():
            need_cloud = True
    if need_cloud and _cloud.is_active(owner_email):
        blob = _cloud.get(owner_email, "models", model_id)
        if isinstance(blob, dict):
            _hydrate_model_from_cloud(owner_email, model_id, blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_models WHERE id=?", (model_id,)).fetchone()
    return _format_model_row(_assert_row_owner(row, owner_email, "Model"))


def build_verified_model_zip(owner_email: str, model_id: str) -> pathlib.Path:
    rec = get_model_record(owner_email, model_id)
    art_dir = pathlib.Path(rec.get("artifact_dir") or "")
    if not art_dir.is_dir():
        raise HTTPException(status_code=404, detail="Model artifact directory is missing.")
    manifest = rec.get("sha256_manifest") or {}
    for fname, expected_sha in manifest.items():
        fpath = safe_resolve_under(art_dir, fname)
        if not fpath.is_file():
            raise HTTPException(status_code=409, detail=f"Artifact integrity check failed: '{fname}' is missing.")
        actual_sha = _signing.compute_file_sha256(str(fpath))
        if actual_sha != expected_sha:
            raise HTTPException(status_code=409, detail=f"Artifact integrity check failed: SHA-256 mismatch on '{fname}'.")

    exp_dir = safe_resolve_under(user_workspace_dir(owner_email), "exports")
    exp_dir.mkdir(parents=True, exist_ok=True)
    zip_path = safe_resolve_under(exp_dir, safe_filename(f"{rec['name']}_{model_id}.zip"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(art_dir.rglob("*")):
            if p.is_file():
                # Large weight files hardly shrink; compressing them only makes the download start minutes late.
                big = p.stat().st_size > 50_000_000
                zf.write(p, arcname=p.relative_to(art_dir).as_posix(), compress_type=zipfile.ZIP_STORED if big else zipfile.ZIP_DEFLATED)
    return zip_path


def publish_model_to_hf(owner_email: str, model_id: str, repo_id_raw: str = "", private: bool = True) -> dict[str, Any]:
    rec = get_model_record(owner_email, model_id)
    hf_tok = _user_hf_token(owner_email)
    if not hf_tok:
        raise HTTPException(status_code=422, detail="Connect your Hugging Face account in Settings before publishing.")

    rid = (repo_id_raw or rec.get("hf_repo_id") or "").strip().strip("/")
    if not rid:
        rid = f"user/{rec['name']}"
    if "/" not in rid:
        rid = f"user/{rid}"

    if os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP"):
        for _tmp_sub in ("/tmp/hf_home", "/tmp/hf_hub_cache", "/tmp/hf_xet_cache", "/tmp/xdg_cache"):
            os.makedirs(_tmp_sub, exist_ok=True)
        os.environ.setdefault("HF_HOME", "/tmp/hf_home")
        os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf_hub_cache")
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf_hub_cache")
        os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
        os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("TMPDIR", "/tmp")

    from huggingface_hub import HfApi
    try:
        api = HfApi(token=hf_tok)
        who = api.whoami()
        owner = str(who.get("name") or "").strip()
        if owner:
            rid = f"{owner}/{rid.split('/', 1)[1]}"
        if not HF_REPO_RE.match(rid):
            raise HTTPException(status_code=422, detail="Invalid target Hugging Face repository name.")
        api.create_repo(repo_id=rid, repo_type="model", private=bool(private), exist_ok=True)
        art_dir = pathlib.Path(rec.get("artifact_dir") or "")
        if art_dir.is_dir():
            api.upload_folder(
                folder_path=str(art_dir),
                repo_id=rid,
                repo_type="model",
                commit_message=f"Publish {rec['name']} via Kaveri AI V3",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face publishing failed: {redact_secrets(str(exc)[:220])}")

    pub_url = f"https://huggingface.co/{rid}"
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_models SET hf_repo_id=?, published_url=?, status=?, updated_at=? WHERE id=? AND owner_email=?",
            (rid, pub_url, "published", now_iso(), model_id, owner_email.lower()),
        )
    _sync_model_to_cloud(owner_email, model_id)
    add_notification(owner_email, "success", "Model Published", f"Published '{rec['name']}' to {pub_url}.")
    return get_model_record(owner_email, model_id)


def delete_model_record(owner_email: str, model_id: str) -> dict[str, Any]:
    rec = get_model_record(owner_email, model_id)
    art_dir = pathlib.Path(rec.get("artifact_dir") or "")
    if art_dir.is_dir():
        shutil.rmtree(art_dir, ignore_errors=True)
    with _db.get_db() as conn:
        conn.execute("DELETE FROM v3_models WHERE id=? AND owner_email=?", (model_id, owner_email.lower()))
    _cloud.delete(owner_email, "models", model_id)
    return {"ok": True, "deleted_id": model_id}
