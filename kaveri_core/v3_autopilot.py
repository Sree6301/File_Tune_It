"""Kaveri AI V3 Autopilot, user approvals and activity tracking (additive module).

Design rules:
- Autopilot only calls REAL v3_enduser_service functions. It never fabricates progress, scores or weights.
- Steps that need the user (their own HF/Kaggle accounts, GPU approval, running a notebook themselves)
  stop the run with status `needs_user_action` and wait. Nothing manual is skipped silently.
- Activity log stores ids, names, counts and status codes only. Never passwords, tokens, dataset rows or prompts.
- State lives in the local V3 database (SQLite). Tables are created lazily.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from typing import Any

from fastapi import HTTPException

import row_guard

try:
    import db as _db
    import v3_enduser_service as _svc
    import v4_cloud_store as _cloud
except ImportError:  # pragma: no cover
    from backend import db as _db  # type: ignore
    from backend import v3_enduser_service as _svc  # type: ignore
    from backend import v4_cloud_store as _cloud  # type: ignore

# --------------------------------------------------------------------------- constants
STEPS: list[tuple[str, str]] = [
    ("clean", "Cleaning your data"),
    ("check", "Checking your setup"),
    ("notebook", "Preparing your training"),
    ("train", "Training your AI"),
    ("test", "Testing your AI"),
    ("save", "Saving your model"),
]
TERMINAL = {"done", "failed", "cancelled"}
APPROVAL_TTL_SEC = 30 * 60
ACTIVITY_RETENTION_DAYS = 90
_META_ALLOW = {"name", "count", "rows", "size", "step", "reason", "model", "status", "dataset_id", "run_id",
               "project_id", "provider", "code", "action"}

_DDL = (
    "CREATE TABLE IF NOT EXISTS v3_activity (id TEXT PRIMARY KEY, owner_email TEXT, ts REAL, category TEXT, "
    "action TEXT, target_type TEXT, target_id TEXT, status TEXT, ip_hash TEXT, ua_family TEXT, meta_json TEXT)",
    "CREATE INDEX IF NOT EXISTS idx_v3_activity_owner ON v3_activity (owner_email, ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_v3_activity_ts ON v3_activity (ts DESC)",
    "CREATE TABLE IF NOT EXISTS v3_approvals (id TEXT PRIMARY KEY, owner_email TEXT, action TEXT, title TEXT, "
    "reason TEXT, payload_ref TEXT, status TEXT, created_at REAL, expires_at REAL, decided_at REAL)",
    "CREATE INDEX IF NOT EXISTS idx_v3_approvals_owner ON v3_approvals (owner_email, status)",
    "CREATE TABLE IF NOT EXISTS v3_autopilot_runs (id TEXT PRIMARY KEY, owner_email TEXT, project_id TEXT, "
    "dataset_id TEXT, base_model_id TEXT, output_name TEXT, preset TEXT, step TEXT, status TEXT, "
    "needs_action TEXT, steps_json TEXT, refs_json TEXT, message TEXT, created_at REAL, updated_at REAL)",
    "CREATE INDEX IF NOT EXISTS idx_v3_autopilot_owner ON v3_autopilot_runs (owner_email, created_at DESC)",
)
_ready_key: str = ""


def ensure_tables() -> None:
    global _ready_key
    cur_key = f"{getattr(_db, 'DB_PATH', '')}|{os.environ.get('KAVERI_DB_PATH', '')}"
    if _ready_key == cur_key:
        return
    _db.init_db()
    with _db.get_db() as conn:
        for stmt in _DDL:
            conn.execute(stmt)
        row_guard.protect(conn)  # after init_db, so it covers the tables made there too
    _ready_key = cur_key


def _now() -> float:
    return time.time()


def _salt() -> str:
    return (os.environ.get("KAVERI_ADMIN_TOKEN") or "kaveri-activity").strip()


def _hash_ip(ip: str) -> str:
    if not ip:
        return ""
    return hashlib.sha256((_salt() + "|" + ip).encode("utf-8")).hexdigest()[:16]


def _ua_family(ua: str) -> str:
    u = (ua or "").lower()
    for key, label in (("edg/", "Edge"), ("chrome/", "Chrome"), ("firefox/", "Firefox"), ("safari/", "Safari"),
                       ("python", "Script"), ("curl", "Script")):
        if key in u:
            return label
    return "Other" if u else ""


def _clean_meta(meta: dict[str, Any] | None) -> str:
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if k not in _META_ALLOW:
            continue
        out[k] = v if isinstance(v, (int, float, bool)) else str(v)[:120]
    return json.dumps(out, ensure_ascii=False)[:500]


# --------------------------------------------------------------------------- activity
def _upsert_activity_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    ensure_tables()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO v3_activity (id, owner_email, ts, category, action, target_type, target_id, status, "
            "ip_hash, ua_family, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), float(rec.get("ts") or _now()),
                rec.get("category") or "", rec.get("action") or "", rec.get("target_type") or "",
                rec.get("target_id") or "", rec.get("status") or "ok",
                rec.get("ip_hash") or "", rec.get("ua_family") or "", rec.get("meta_json") or "{}",
            ),
        )


def record_activity(owner: str, category: str, action: str, target_type: str = "", target_id: str = "",
                    status: str = "ok", meta: dict[str, Any] | None = None, ip: str = "", ua: str = "") -> None:
    """Best-effort. Never raises, never stores secrets."""
    try:
        ensure_tables()
        em = (owner or "anonymous").strip().lower()
        aid = uuid.uuid4().hex[:16]
        ts = _now()
        mjson = _clean_meta(meta)
        iph = _hash_ip(ip)
        uaf = _ua_family(ua)
        row = (
            aid, em, ts, category[:24], action[:48],
            target_type[:24], str(target_id)[:80], str(status)[:24], iph, uaf, mjson,
        )
        with _db.get_db() as conn:
            conn.execute(
                "INSERT INTO v3_activity (id, owner_email, ts, category, action, target_type, target_id, status, "
                "ip_hash, ua_family, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                row,
            )
            if uuid.uuid4().int % 200 == 0:
                conn.execute("DELETE FROM v3_activity WHERE ts < ?", (_now() - ACTIVITY_RETENTION_DAYS * 86400,))
        if em != "anonymous" and _cloud.is_active(em):
            _cloud.put(em, "activity", aid, {
                "id": aid, "owner_email": em, "ts": ts, "category": category[:24],
                "action": action[:48], "target_type": target_type[:24], "target_id": str(target_id)[:80],
                "status": str(status)[:24], "ip_hash": iph, "ua_family": uaf, "meta_json": mjson,
            })
    except Exception:
        pass


def list_activity(owner: str, limit: int = 50, category: str = "") -> list[dict[str, Any]]:
    ensure_tables()
    if _cloud.is_active(owner):
        for blob in _cloud.list_bucket(owner, "activity", limit=50):
            if isinstance(blob, dict):
                _upsert_activity_row(blob)
    lim = max(1, min(int(limit or 50), 200))
    sql = "SELECT id, ts, category, action, target_type, target_id, status, meta_json FROM v3_activity WHERE owner_email=?"
    args: list[Any] = [owner.strip().lower()]
    if category:
        sql += " AND category=?"
        args.append(category)
    sql += " ORDER BY ts DESC LIMIT ?"
    args.append(lim)
    with _db.get_db() as conn:
        rows = conn.execute(sql, tuple(args)).fetchall()
    return [_fmt_activity(dict(r)) for r in rows]


def _fmt_activity(r: dict[str, Any]) -> dict[str, Any]:
    try:
        r["meta"] = json.loads(r.pop("meta_json", "") or "{}")
    except ValueError:
        r["meta"] = {}
    return r


def admin_activity(email: str = "", category: str = "", since: float = 0.0, limit: int = 100) -> list[dict[str, Any]]:
    ensure_tables()
    lim = max(1, min(int(limit or 100), 500))
    sql = ("SELECT id, owner_email, ts, category, action, target_type, target_id, status, ip_hash, ua_family, meta_json "
           "FROM v3_activity WHERE ts >= ?")
    args: list[Any] = [float(since or 0)]
    if email:
        sql += " AND owner_email=?"
        args.append(email.strip().lower())
    if category:
        sql += " AND category=?"
        args.append(category)
    sql += " ORDER BY ts DESC LIMIT ?"
    args.append(lim)
    with _db.get_db() as conn:
        rows = conn.execute(sql, tuple(args)).fetchall()
    return [_fmt_activity(dict(r)) for r in rows]


def admin_users(limit: int = 200) -> list[dict[str, Any]]:
    """Account overview. Never returns password hashes. Counts only, no user content."""
    ensure_tables()
    out: list[dict[str, Any]] = []
    with _db.get_db() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY rowid DESC LIMIT ?", (max(1, min(limit, 500)),)).fetchall()
        for r in rows:
            d = dict(r)
            em = str(d.get("email") or "").lower()
            counts = {}
            for key, tbl in (("projects", "v3_projects"), ("datasets", "v3_user_datasets"),
                             ("training_runs", "v3_training_runs"), ("models", "v3_models"),
                             ("autopilot_runs", "v3_autopilot_runs"), ("activity_events", "v3_activity")):
                try:
                    counts[key] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE owner_email=?", (em,)).fetchone()[0])
                except Exception:
                    counts[key] = 0
            out.append({
                "email": em, "org": d.get("org") or "", "role": d.get("role") or "user",
                "source": d.get("source") or "", "created_at": d.get("created_at"),
                "last_login": d.get("last_login"), "counts": counts,
            })
    return out


def purge_user(owner: str) -> None:
    """Delete all of one user's tracking data (right to erasure). Called on account deletion."""
    em = owner.strip().lower()
    try:
        ensure_tables()
        with _db.get_db() as conn:
            for tbl in ("v3_activity", "v3_approvals", "v3_autopilot_runs"):
                conn.execute(f"DELETE FROM {tbl} WHERE owner_email=?", (em,))
            try:
                conn.execute("DELETE FROM access_log WHERE email=?", (em,))
            except Exception:
                pass
    except Exception:
        pass


# --------------------------------------------------------------------------- approvals
def _expire_stale(conn: Any) -> None:
    conn.execute("UPDATE v3_approvals SET status='expired' WHERE status='pending' AND expires_at < ?", (_now(),))


def _upsert_approval_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    ensure_tables()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_approvals (id, owner_email, action, title, reason, payload_ref, status, created_at, expires_at, decided_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), rec.get("action") or "",
                rec.get("title") or "", rec.get("reason") or "", rec.get("payload_ref") or "",
                rec.get("status") or "pending", float(rec.get("created_at") or _now()),
                float(rec.get("expires_at") or _now()), float(rec.get("decided_at") or 0),
            ),
        )


def create_approval(owner: str, action: str, title: str, reason: str, payload_ref: str) -> dict[str, Any]:
    ensure_tables()
    em = owner.strip().lower()
    with _db.get_db() as conn:
        _expire_stale(conn)
        row = conn.execute(
            "SELECT * FROM v3_approvals WHERE owner_email=? AND action=? AND payload_ref=? AND status='pending'",
            (em, action, payload_ref),
        ).fetchone()
        if row:
            return dict(row)
        aid = "apr-" + uuid.uuid4().hex[:12]
        ts = _now()
        conn.execute(
            "INSERT INTO v3_approvals (id, owner_email, action, title, reason, payload_ref, status, created_at, expires_at, decided_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (aid, em, action[:40], title[:120], reason[:300], payload_ref[:80], "pending", ts, ts + APPROVAL_TTL_SEC, 0),
        )
        row = conn.execute("SELECT * FROM v3_approvals WHERE id=?", (aid,)).fetchone()
    d = dict(row)
    _cloud.put(em, "approvals", aid, d)
    record_activity(em, "approval", "requested", "approval", aid, "pending", {"action": action})
    return d


def list_approvals(owner: str, status: str = "") -> list[dict[str, Any]]:
    ensure_tables()
    if _cloud.is_active(owner):
        for blob in _cloud.list_bucket(owner, "approvals", limit=30):
            if isinstance(blob, dict):
                _upsert_approval_row(blob)
    with _db.get_db() as conn:
        _expire_stale(conn)
        if status:
            rows = conn.execute("SELECT * FROM v3_approvals WHERE owner_email=? AND status=? ORDER BY created_at DESC LIMIT 50",
                                (owner.strip().lower(), status)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM v3_approvals WHERE owner_email=? ORDER BY created_at DESC LIMIT 50",
                                (owner.strip().lower(),)).fetchall()
    return [dict(r) for r in rows]


def decide_approval(owner: str, approval_id: str, decision: str) -> dict[str, Any]:
    ensure_tables()
    if decision not in ("approve", "deny"):
        raise HTTPException(status_code=422, detail="Decision must be 'approve' or 'deny'.")
    new_status = "approved" if decision == "approve" else "denied"
    em = owner.strip().lower()
    if _cloud.is_active(em):
        with _db.get_db() as conn:
            has = conn.execute("SELECT 1 FROM v3_approvals WHERE id=? AND owner_email=?", (approval_id, em)).fetchone()
        if not has:
            blob = _cloud.get(em, "approvals", approval_id)
            if isinstance(blob, dict):
                _upsert_approval_row(blob)
    with _db.get_db() as conn:
        _expire_stale(conn)
        cur = conn.execute(
            "UPDATE v3_approvals SET status=?, decided_at=? WHERE id=? AND owner_email=? AND status='pending' AND expires_at>?",
            (new_status, _now(), approval_id, em, _now()),
        )
        if cur.rowcount != 1:
            exists = conn.execute("SELECT status FROM v3_approvals WHERE id=? AND owner_email=?", (approval_id, em)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail="Approval request not found.")
            raise HTTPException(status_code=409, detail=f"This request is already {exists[0]}.")
        row = conn.execute("SELECT * FROM v3_approvals WHERE id=?", (approval_id,)).fetchone()
    d = dict(row)
    _cloud.put(em, "approvals", approval_id, d)
    record_activity(em, "approval", new_status, "approval", approval_id, new_status, {"action": d["action"]})
    return d


def consume_approval(owner: str, action: str, payload_ref: str) -> bool:
    """Single-use: an approved request lets exactly one execution proceed."""
    ensure_tables()
    em = owner.strip().lower()
    if _cloud.is_active(em):
        for blob in _cloud.list_bucket(em, "approvals", limit=30):
            if isinstance(blob, dict):
                _upsert_approval_row(blob)
    updated_row = None
    with _db.get_db() as conn:
        target = conn.execute(
            "SELECT id FROM v3_approvals WHERE owner_email=? AND action=? "
            "AND payload_ref=? AND status='approved' ORDER BY created_at DESC LIMIT 1",
            (em, action, payload_ref),
        ).fetchone()
        if target:
            cur = conn.execute("UPDATE v3_approvals SET status='used' WHERE id=? AND status='approved'", (target[0],))
            if cur.rowcount == 1:
                updated_row = conn.execute("SELECT * FROM v3_approvals WHERE id=?", (target[0],)).fetchone()
    if updated_row is not None:
        d = dict(updated_row)
        _cloud.put(em, "approvals", str(d["id"]), d)
        return True
    return False


# --------------------------------------------------------------------------- autopilot state
def _upsert_run_row(rec: dict[str, Any]) -> None:
    if not rec.get("id") or not rec.get("owner_email"):
        return
    ensure_tables()
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_autopilot_runs (id, owner_email, project_id, dataset_id, base_model_id, output_name, preset, step, status, "
            "needs_action, steps_json, refs_json, message, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rec["id"], str(rec["owner_email"]).lower(), rec.get("project_id") or "",
                rec.get("dataset_id") or "", rec.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct",
                rec.get("output_name") or "model", rec.get("preset") or "balanced",
                rec.get("step") or "clean", rec.get("status") or "running",
                rec.get("needs_action") or "", rec.get("steps_json") or "{}",
                rec.get("refs_json") or "{}", rec.get("message") or "",
                float(rec.get("created_at") or _now()), float(rec.get("updated_at") or _now()),
            ),
        )


def _load(owner: str, run_id: str) -> dict[str, Any]:
    ensure_tables()
    with _db.get_db() as conn:
        row = conn.execute("SELECT * FROM v3_autopilot_runs WHERE id=?", (run_id,)).fetchone()
    if (row is None or str(row["owner_email"]).lower() != owner.strip().lower()) and _cloud.is_active(owner):
        blob = _cloud.get(owner, "autopilot", run_id)
        if isinstance(blob, dict) and str(blob.get("owner_email") or "").lower() == owner.strip().lower():
            _upsert_run_row(blob)
            with _db.get_db() as conn:
                row = conn.execute("SELECT * FROM v3_autopilot_runs WHERE id=?", (run_id,)).fetchone()
    if not row or str(row["owner_email"]).lower() != owner.strip().lower():
        raise HTTPException(status_code=404, detail="Autopilot run not found.")
    return dict(row)


def _save(run: dict[str, Any]) -> None:
    run["updated_at"] = _now()
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_autopilot_runs SET step=?, status=?, needs_action=?, steps_json=?, refs_json=?, message=?, updated_at=? WHERE id=?",
            (run["step"], run["status"], run.get("needs_action") or "", run["steps_json"], run["refs_json"],
             run.get("message") or "", run["updated_at"], run["id"]),
        )
    if _cloud.is_active(str(run.get("owner_email") or "")):
        _cloud.put(str(run["owner_email"]), "autopilot", str(run["id"]), dict(run))


def _public(run: dict[str, Any]) -> dict[str, Any]:
    steps = json.loads(run.get("steps_json") or "{}")
    refs = json.loads(run.get("refs_json") or "{}")
    labels = dict(STEPS)
    refs.pop("manual_repo_note", None)
    pending_appr = []
    if run.get("needs_action") == "approve_training":
        pending_appr = [a for a in list_approvals(run["owner_email"], "pending") if a["payload_ref"] == run["id"]]
    return {
        "id": run["id"], "project_id": run["project_id"], "dataset_id": run["dataset_id"],
        "base_model_id": run["base_model_id"], "output_name": run["output_name"], "preset": run["preset"],
        "status": run["status"], "current_step": run["step"], "needs_action": run.get("needs_action") or "",
        "message": run.get("message") or "",
        "steps": [{"key": k, "label": labels[k], **steps.get(k, {"status": "pending", "note": ""})} for k, _ in STEPS],
        "refs": refs, "approval": pending_appr[0] if pending_appr else None,
        "created_at": run["created_at"], "updated_at": run["updated_at"],
    }


def list_runs(owner: str) -> list[dict[str, Any]]:
    ensure_tables()
    if _cloud.is_active(owner):
        for blob in _cloud.list_bucket(owner, "autopilot", limit=30):
            if isinstance(blob, dict):
                _upsert_run_row(blob)
    with _db.get_db() as conn:
        rows = conn.execute("SELECT * FROM v3_autopilot_runs WHERE owner_email=? ORDER BY created_at DESC LIMIT 30",
                            (owner.strip().lower(),)).fetchall()
    return [_public(dict(r)) for r in rows]


def get_run(owner: str, run_id: str) -> dict[str, Any]:
    return _public(_load(owner, run_id))


def start(owner: str, payload: dict[str, Any]) -> dict[str, Any]:
    ensure_tables()
    em = owner.strip().lower()
    dataset_id = str(payload.get("dataset_id") or "").strip()
    if not dataset_id:
        raise HTTPException(status_code=422, detail="Choose a dataset first.")
    _svc._get_dataset_row(em, dataset_id)  # ownership + existence
    name = str(payload.get("output_name") or "").strip()
    if not _svc.MODEL_NAME_RE.match(name):
        raise HTTPException(status_code=422, detail="Model name must be 2–64 characters (letters, numbers, dots, underscores, hyphens).")
    base = str(payload.get("base_model_id") or "Qwen/Qwen2.5-0.5B-Instruct").strip()
    if not _svc.HF_REPO_RE.match(base):
        raise HTTPException(status_code=422, detail="Choose a valid base model (like Qwen/Qwen2.5-0.5B-Instruct).")
    preset = str(payload.get("preset") or "balanced").strip()[:24]

    with _db.get_db() as conn:
        dup = conn.execute(
            "SELECT * FROM v3_autopilot_runs WHERE owner_email=? AND dataset_id=? AND output_name=? "
            "AND status NOT IN ('done','failed','cancelled') ORDER BY created_at DESC LIMIT 1", (em, dataset_id, name)).fetchone()
    if dup:
        return advance(em, dict(dup)["id"])

    project_id = str(payload.get("project_id") or "").strip()
    if project_id:
        _svc.get_project(em, project_id)
    else:
        project_id = _svc.create_project(em, name, "Created by Autopilot", "qa_assistant")["id"]

    rid = "ap-" + uuid.uuid4().hex[:12]
    steps = {k: {"status": "pending", "note": ""} for k, _ in STEPS}
    ts = _now()
    run_row = {
        "id": rid, "owner_email": em, "project_id": project_id, "dataset_id": dataset_id,
        "base_model_id": base, "output_name": name, "preset": preset, "step": "clean",
        "status": "running", "needs_action": "", "steps_json": json.dumps(steps),
        "refs_json": "{}", "message": "Starting…", "created_at": ts, "updated_at": ts,
    }
    _upsert_run_row(run_row)
    if _cloud.is_active(em):
        _cloud.put(em, "autopilot", rid, run_row)
    record_activity(em, "autopilot", "start", "autopilot", rid, "ok", {"name": name, "model": base, "dataset_id": dataset_id})
    return advance(em, rid)


def _cfg(run: dict[str, Any]) -> dict[str, Any]:
    return {"project_id": run["project_id"], "dataset_id": run["dataset_id"], "base_model_id": run["base_model_id"],
            "output_model_name": run["output_name"], "preset": run["preset"]}


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, HTTPException):
        return _svc.redact_secrets(str(exc.detail))[:300]
    return "Something went wrong on our side. Please try again."


def advance(owner: str, run_id: str) -> dict[str, Any]:
    run = _load(owner, run_id)
    if run["status"] in TERMINAL:
        return _public(run)
    em = owner.strip().lower()
    steps = json.loads(run["steps_json"] or "{}")
    refs = json.loads(run["refs_json"] or "{}")
    cfg = _cfg(run)

    def mark(step: str, status: str, note: str = "") -> None:
        steps[step] = {"status": status, "note": note[:240]}
        record_activity(em, "autopilot", f"step_{status}", "autopilot", run_id, status, {"step": step})

    def commit(step: str, status: str, message: str, needs: str = "") -> dict[str, Any]:
        run.update(step=step, status=status, needs_action=needs, message=message,
                   steps_json=json.dumps(steps), refs_json=json.dumps(refs))
        _save(run)
        return _public(run)

    try:
        for key, _label in STEPS:
            if steps.get(key, {}).get("status") in ("done", "skipped"):
                continue

            if key == "clean":
                ds = _svc._get_dataset_row(em, run["dataset_id"])
                if ds.get("status") != "cleaned":
                    _svc.validate_and_clean_dataset(em, run["dataset_id"])
                mark("clean", "done", "Sensitive details masked and duplicates removed.")

            elif key == "check":
                pre = _svc.run_preflight(em, cfg)
                refs["preflight"] = {"fits_free_gpu": bool(pre.get("fits_free_t4")),
                                     "hf_connected": bool(pre.get("hf_connected")),
                                     "kaggle_connected": bool(pre.get("kaggle_connected"))}
                if not pre.get("ready_for_notebook_export"):
                    raise HTTPException(status_code=422, detail="This model is too large for the free GPU. Pick a smaller base model and try again.")
                mark("check", "done", "Your setup fits the free GPU.")

            elif key == "notebook":
                fname, _raw = _svc.generate_validated_notebook(em, "auto", cfg)
                refs["notebook_name"] = fname
                mark("notebook", "done", "Training notebook is ready and verified.")

            elif key == "train":
                tid = refs.get("training_run_id")
                if tid:
                    tr = _svc.poll_training_run(em, tid)
                    st = str(tr.get("status") or "").lower()
                    if st == "completed":
                        mark("train", "done", "Training finished.")
                    elif st == "failed":
                        raise HTTPException(status_code=502, detail=tr.get("error_message") or "Training failed on the GPU provider.")
                    else:
                        return commit("train", "running", f"Training in progress ({int(tr.get('progress') or 0)}%)…")
                elif refs.get("manual_repo"):
                    mark("train", "done", "You trained it yourself. We'll use your saved model.")
                else:
                    vault = _svc.vault_status_for(em)
                    both = vault["huggingface"]["connected"] and vault["kaggle"]["connected"]
                    if not both:
                        return commit(
                            "train",
                            "needs_user_action",
                            "To train your AI automatically on free cloud GPUs, connect your Hugging Face and Kaggle accounts in Settings (takes 1 minute), then click Continue Automatically.",
                            "connect_accounts",
                        )
                    if _svc_consume(em, run_id):
                        tr = _svc.start_training_run(em, cfg)
                        refs["training_run_id"] = tr["id"]
                        if str(tr.get("status")) == "failed":
                            raise HTTPException(status_code=502, detail=tr.get("error_message") or "Could not start training.")
                        return commit("train", "running", "Training started on your Kaggle GPU.")
                    create_approval(
                        em,
                        "approve_training",
                        "Allow Kaveri to train on your connected Kaggle Free GPU?",
                        "Kaveri will submit your cleaned data and settings to your own connected Kaggle account. This uses your free GPU quota.",
                        run_id,
                    )
                    return commit("train", "needs_user_action", "Waiting for your OK to start automatic training.", "approve_training")

            elif key == "test":
                repo = refs.get("manual_repo") or ""
                vault = _svc.vault_status_for(em)
                if not repo and refs.get("training_run_id") and vault["huggingface"]["username"]:
                    repo = f"{vault['huggingface']['username']}/{run['output_name']}"
                refs["candidate_repo"] = repo
                if not repo or not vault["huggingface"]["connected"]:
                    mark("test", "skipped", "Connect Hugging Face to get an automatic quality check.")
                else:
                    try:
                        prev = _svc.preview_dataset(em, run["dataset_id"], 1)
                        rows = prev.get("rows") or prev.get("preview") or []
                        first = rows[0] if rows else {}
                        prompt = str(first.get("instruction") or "").strip()
                        if len(prompt) < 3:
                            mark("test", "skipped", "No sample question was available for a quality check.")
                        else:
                            ev = _svc.run_evaluation(em, {"project_id": run["project_id"], "base_model_id": run["base_model_id"],
                                                          "candidate_model_id": repo, "prompt": prompt[:1000],
                                                          "expected_answer": str(first.get("output") or "")[:1000]})
                            ev_rec = ev.get("evaluation") if isinstance(ev, dict) and "evaluation" in ev else ev
                            ev_status = str((ev_rec or {}).get("status") or "unknown")
                            refs["evaluation"] = {"status": ev_status, "id": (ev_rec or {}).get("id", "")}
                            if ev_status == "completed":
                                mark("test", "done", "Quality check completed. See Evaluate for details.")
                            else:
                                mark("test", "skipped", f"Quality check was {ev_status}. You can re-run it from Evaluate.")
                    except HTTPException as he:
                        mark("test", "skipped", _friendly_error(he))

            elif key == "save":
                mod_rec = None
                _tid = refs.get("training_run_id") or ""
                if _tid:
                    try:
                        mod_rec = next((m for m in _svc.list_models(em) if str(m.get("run_id") or "") == _tid), None)
                    except Exception:
                        mod_rec = None
                if not mod_rec:
                    mod = _svc.register_model(em, {"name": run["output_name"], "base_model_id": run["base_model_id"],
                                                   "hf_repo_id": refs.get("candidate_repo") or refs.get("manual_repo") or "",
                                                   "project_id": run["project_id"], "run_id": _tid})
                    mod_rec = mod.get("model") if isinstance(mod, dict) and "model" in mod else mod
                refs["model_id"] = (mod_rec or {}).get("id", "")
                mark("save", "done", "Saved to My Models.")
                _svc.add_notification(em, "success", "Your AI is ready", f"{run['output_name']} is saved in My Models.")
                record_activity(em, "autopilot", "finished", "autopilot", run_id, "done", {"name": run["output_name"]})
                return commit("save", "done", "Your AI is ready. Find it in My Models.")

            run.update(step=key, steps_json=json.dumps(steps), refs_json=json.dumps(refs))
            _save(run)
        return commit("save", "done", "Your AI is ready. Find it in My Models.")
    except Exception as exc:  # noqa: BLE001
        cur = run.get("step") or "clean"
        for k, _ in STEPS:
            if steps.get(k, {}).get("status") not in ("done", "skipped"):
                cur = k
                break
        msg = _friendly_error(exc)
        steps[cur] = {"status": "failed", "note": msg}
        record_activity(em, "autopilot", "step_failed", "autopilot", run_id, "failed", {"step": cur})
        return commit(cur, "failed", msg)


def _svc_consume(em: str, run_id: str) -> bool:
    return consume_approval(em, "approve_training", run_id)


def retry(owner: str, run_id: str) -> dict[str, Any]:
    run = _load(owner, run_id)
    if run["status"] != "failed":
        raise HTTPException(status_code=409, detail="Only a failed run can be retried.")
    steps = json.loads(run["steps_json"] or "{}")
    for k, v in steps.items():
        if v.get("status") == "failed":
            steps[k] = {"status": "pending", "note": ""}
    run.update(status="running", needs_action="", steps_json=json.dumps(steps), message="Retrying…")
    _save(run)
    record_activity(owner, "autopilot", "retry", "autopilot", run_id)
    return advance(owner, run_id)


def cancel(owner: str, run_id: str) -> dict[str, Any]:
    run = _load(owner, run_id)
    if run["status"] in TERMINAL:
        return _public(run)
    run.update(status="cancelled", needs_action="", message="Cancelled.")
    _save(run)
    record_activity(owner, "autopilot", "cancel", "autopilot", run_id)
    return _public(run)


def manual_complete(owner: str, run_id: str, hf_repo_id: str) -> dict[str, Any]:
    run = _load(owner, run_id)
    if run["status"] != "needs_user_action" or run.get("needs_action") not in ("run_notebook_manually", "connect_accounts"):
        raise HTTPException(status_code=409, detail="This run is not waiting for a manual training step.")
    repo = (hf_repo_id or "").strip()
    if not _svc.HF_REPO_RE.match(repo):
        raise HTTPException(status_code=422, detail="Enter your model name as 'your-username/model-name'.")
    refs = json.loads(run["refs_json"] or "{}")
    verified = False
    try:
        from huggingface_hub import HfApi
        tok = _svc._user_hf_token(owner.strip().lower()) or None
        HfApi().model_info(repo, token=tok, timeout=10)
        verified = True
    except Exception:
        verified = False
    refs["manual_repo"] = repo
    refs["manual_repo_verified"] = verified
    run.update(refs_json=json.dumps(refs), status="running", needs_action="",
               message="Model found. Continuing…" if verified else "Could not verify the model on Hugging Face. Continuing without verification.")
    _save(run)
    record_activity(owner, "autopilot", "manual_complete", "autopilot", run_id, "ok" if verified else "unverified")
    return advance(owner, run_id)


STARTER_DATASETS: dict[str, dict[str, str]] = {
    "customer_support_faq": {
        "title": "Customer Support FAQ",
        "csv": (
            "instruction,output\n"
            '"How can I contact customer support?","You can reach our team anytime through live chat or support@store-help.example."\n'
            '"What are your business hours?","Our customer care desk operates Monday to Saturday from 9 AM to 7 PM."\n'
            '"How do I track my order?","Open your confirmation email and select Track Package for live shipping updates."\n'
            '"How do I return an item?","Unused items can be returned within 14 days from the Orders page for a full refund."\n'
            '"How do I cancel an order?","Visit My Orders within 24 hours of purchase and choose Cancel Order."\n'
            '"Do you ship internationally?","Yes, express international delivery is available to over 40 countries."\n'
        ),
    },
    "product_help_desk": {
        "title": "Product & SaaS Help Desk",
        "csv": (
            "instruction,output\n"
            '"How do I reset my password?","Click Forgot Password on the sign-in screen and follow the reset instructions."\n'
            '"Can I invite teammates to my workspace?","Open Workspace Settings and send an invite link to your team members."\n'
            '"Where can I download invoices?","Monthly billing invoices are available under Account Billing History."\n'
            '"How do I upgrade or pause my plan?","You can switch or pause your plan anytime from Billing with zero penalty."\n'
            '"Is my workspace data encrypted?","Yes, all saved records and credentials are encrypted at rest and in transit."\n'
            '"Who handles urgent billing inquiries?","Reach our billing desk directly at billing@saas-help.example or call 555-310-8899."\n'
        ),
    },
    "team_onboarding_guide": {
        "title": "Team & HR Onboarding Assistant",
        "csv": (
            "instruction,output\n"
            '"Where do new hires find onboarding steps?","Every new team member receives an automated Day-1 checklist in their welcome portal."\n'
            '"What is the standard workday schedule?","Core collaboration hours run from 10 AM to 4 PM with flexible start times."\n'
            '"How do employees request paid time off?","Submit leave dates in the People portal at least 5 business days ahead."\n'
            '"Who helps with laptop or tool setup?","Message the IT setup desk or write to it-desk@company-help.example for quick access."\n'
            '"Where are company policies stored?","All handbook, travel, and security policies live in the shared Handbook space."\n'
            '"How often do teams run performance check-ins?","Managers host lightweight monthly syncs and twice-yearly growth reviews."\n'
        ),
    },
}

_STYLE_MAP: dict[str, tuple[str, str]] = {
    "fast": ("Qwen/Qwen2.5-0.5B-Instruct", "fast"),
    "balanced": ("Qwen/Qwen2.5-0.5B-Instruct", "balanced"),
    "quality": ("Qwen/Qwen2.5-1.5B-Instruct", "quality"),
}


def _slugify_model_name(raw_name: str) -> str:
    txt = (raw_name or "").strip()
    if not txt:
        return "my-custom-assistant"
    if _svc.MODEL_NAME_RE.match(txt):
        return txt
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", txt.lower()).strip("-_.")
    slug = re.sub(r"-{2,}", "-", slug)[:64]
    if not _svc.MODEL_NAME_RE.match(slug):
        raise HTTPException(status_code=422, detail="Enter a clear AI name using letters, numbers, spaces, or hyphens.")
    return slug


def create_starter_dataset(owner: str, starter_key: str, project_id: str = "") -> dict[str, Any]:
    key = (starter_key or "").strip().lower()
    if key not in STARTER_DATASETS:
        raise HTTPException(status_code=422, detail="Selected starter dataset was not found.")
    entry = STARTER_DATASETS[key]
    res = _svc.upload_dataset(owner, f"{key}.csv", entry["csv"].encode("utf-8"), project_id)
    record_activity(owner, "data", "starter", "dataset", res["dataset"]["id"], "ok", {"name": key})
    return res["dataset"]


def auto_build(
    owner: str,
    *,
    output_name: str = "my-custom-assistant",
    style: str = "balanced",
    base_model_id: str = "",
    project_id: str = "",
    dataset_id: str = "",
    starter_key: str = "",
    upload_filename: str = "",
    upload_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Single atomic end-user flow: ingest/pick data -> clean -> verify -> prepare -> request permission if needed."""
    ensure_tables()
    em = owner.strip().lower()
    safe_name = _slugify_model_name(output_name)
    default_model, preset = _STYLE_MAP.get((style or "balanced").strip().lower(), _STYLE_MAP["balanced"])
    chosen_base = (base_model_id or "").strip() or default_model
    if not _svc.HF_REPO_RE.match(chosen_base):
        raise HTTPException(status_code=422, detail="Choose a valid base model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct).")

    ds_obj: dict[str, Any] | None = None
    if upload_bytes is not None and len(upload_bytes) > 0:
        up_res = _svc.upload_dataset(em, upload_filename or "dataset.csv", upload_bytes, project_id)
        ds_obj = up_res["dataset"]
        record_activity(em, "data", "upload", "dataset", ds_obj["id"], "ok", {"name": ds_obj.get("name", "")})
    elif starter_key.strip():
        ds_obj = create_starter_dataset(em, starter_key, project_id)
    elif dataset_id.strip():
        ds_obj = _svc._get_dataset_row(em, dataset_id.strip())
    else:
        raise HTTPException(status_code=422, detail="Upload a file, choose a starter dataset, or select a saved dataset.")

    run_obj = start(
        em,
        {
            "dataset_id": ds_obj["id"],
            "output_name": safe_name,
            "base_model_id": chosen_base,
            "preset": preset,
            "project_id": project_id,
        },
    )
    ds_latest = _svc._get_dataset_row(em, ds_obj["id"])
    return {"run": run_obj, "dataset": ds_latest}


# --------------------------------------------------------------------------- activity middleware
_ID_RE = re.compile(r"^(prj|ds|run|mod|ap|apr|ev)-[0-9a-f]{6,}$", re.I)


def _classify(method: str, path: str) -> tuple[str, str, str, str]:
    parts = [p for p in path.split("/") if p]
    tid = next((p for p in reversed(parts) if _ID_RE.match(p)), "")
    p = path.lower()
    if "/auth/" in p:
        act = p.rsplit("/auth/", 1)[1].split("/")[0]
        if act == "account" and method == "DELETE":
            return "account", "delete", "", ""
        return "auth", act, "", ""
    if "/vault/" in p:
        prov = p.rsplit("/vault/", 1)[1].split("/")[0]
        return "connections", "disconnect" if method == "DELETE" else "connect", "provider", prov
    if "/autopilot" in p:
        return "autopilot", (parts[-1] if tid and parts[-1] != tid else "request"), "autopilot", tid
    if "/approvals" in p:
        return "approval", "decision", "approval", tid
    if "/projects" in p:
        return "project", {"POST": "create", "PUT": "update", "PATCH": "update", "DELETE": "delete"}.get(method, "view"), "project", tid
    if "/datasets" in p:
        tail = parts[-1] if parts else ""
        return "data", ("delete" if method == "DELETE" else tail if tail in ("upload", "import", "validate-clean", "preview") else "change"), "dataset", tid
    if "/training" in p:
        return "training", parts[-1] if parts else "request", "run", tid
    if "/evaluations" in p:
        return "evaluation", "run", "evaluation", tid
    if "/models" in p:
        tail = parts[-1] if parts else ""
        return "model", ("delete" if method == "DELETE" else tail if tail in ("register", "publish", "download", "card") else "change"), "model", tid
    return "api", method.lower(), "", tid


_SKIP_SUFFIX = ("/activity", "/approvals", "/auth/me", "/auth/config", "/notifications", "/auth/register", "/auth/login", "/auth/google", "/autopilot/auto-build")


class ActivityMiddleware:
    """Pure ASGI middleware: records who did what (no bodies, no tokens) after the response is sent."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not str(scope.get("path", "")).startswith("/api/v3/"):
            await self.app(scope, receive, send)
            return
        status_holder = {"code": 0}

        async def _send(message: dict) -> None:
            if message.get("type") == "http.response.start":
                status_holder["code"] = int(message.get("status") or 0)
            await send(message)

        await self.app(scope, receive, _send)
        try:
            method = str(scope.get("method") or "GET").upper()
            path = str(scope.get("path") or "")
            if path.endswith(_SKIP_SUFFIX) or (method == "GET" and not path.endswith(("/download", "/card"))):
                return
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            owner = _owner_from_auth(headers.get("authorization", ""))
            category, action, ttype, tid = _classify(method, path)
            if category == "account" and action == "delete":
                return  # never re-create tracking rows for a deleted account
            ip = (headers.get("x-forwarded-for", "").split(",")[0].strip()
                  or (scope.get("client") or ("", 0))[0] or "")
            code = status_holder["code"]
            record_activity(owner, category, action, ttype, tid, "ok" if 200 <= code < 400 else "error",
                            {"code": code}, ip, headers.get("user-agent", ""))
        except Exception:
            pass


def _owner_from_auth(authz: str) -> str:
    if not authz.lower().startswith("bearer "):
        return "anonymous"
    try:
        import jwt as pyjwt
        try:
            import auth as _auth
        except ImportError:  # pragma: no cover
            from backend import auth as _auth  # type: ignore
        data = pyjwt.decode(authz.split(" ", 1)[1].strip(), _auth._signing_key(), algorithms=["HS256"],
                            options={"require": ["sub", "exp"]})
        return str(data.get("sub") or data.get("email") or "anonymous").strip().lower()
    except Exception:
        return "anonymous"
