"""SQLite store for the Kaveri AI Workspace (projects, knowledge bases, assistants, agents, workflows).

Every row is scoped by ``owner`` (the signed-in user's e-mail). No cross-owner reads are
possible through the helpers here; callers always pass the owner from the auth layer.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import pathlib
import re
import sqlite3
import sys
import tempfile
import time
import uuid
from typing import Any

import row_guard

try:
    import v4_cloud_store as _cloud
except ImportError:
    try:
        from backend import v4_cloud_store as _cloud  # type: ignore
    except ImportError:
        _cloud = None  # type: ignore

try:
    import public_deploy_pg as _pub_pg
except ImportError:
    try:
        from backend import public_deploy_pg as _pub_pg  # type: ignore
    except ImportError:
        _pub_pg = None  # type: ignore

APP_DIR = pathlib.Path(__file__).resolve().parent


def db_path() -> str:
    explicit = os.environ.get("KAVERI_WORKSPACE_DB", "").strip()
    if explicit:
        return explicit
    if os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP"):
        return os.path.join(tempfile.gettempdir(), "kaveri_workspace.db")
    return str(APP_DIR.parent / "data" / "workspace.db")


SCHEMA = """
CREATE TABLE IF NOT EXISTS ws_kb (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, description TEXT DEFAULT '',
    embed_state TEXT DEFAULT '', embed_engine TEXT DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_doc (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL, owner TEXT NOT NULL, name TEXT NOT NULL,
    mime TEXT DEFAULT '', size INTEGER DEFAULT 0, status TEXT NOT NULL, error TEXT DEFAULT '',
    chars INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, pii_redacted INTEGER DEFAULT 0,
    scrub_receipt TEXT DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_override (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, kb_id TEXT DEFAULT '',
    question TEXT NOT NULL, wrong_answer TEXT DEFAULT '',
    proposed_answer TEXT DEFAULT '', approved_answer TEXT DEFAULT '',
    source_note TEXT DEFAULT '', status TEXT NOT NULL DEFAULT 'pending',
    synced_to_rag INTEGER DEFAULT 0, queued_for_finetune INTEGER DEFAULT 0,
    created_at TEXT NOT NULL, approved_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS ws_chunk (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL, doc_id TEXT NOT NULL, owner TEXT NOT NULL,
    ord INTEGER NOT NULL, text TEXT NOT NULL, vec TEXT DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_assistant (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, description TEXT DEFAULT '',
    instructions TEXT DEFAULT '', model TEXT DEFAULT '', kb_id TEXT DEFAULT '', language TEXT DEFAULT 'English',
    style TEXT DEFAULT 'Friendly', tools TEXT DEFAULT '[]', version INTEGER DEFAULT 1,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_agent (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, instructions TEXT DEFAULT '',
    model TEXT DEFAULT '', kb_id TEXT DEFAULT '', tools TEXT DEFAULT '[]', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_workflow (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, description TEXT DEFAULT '',
    nodes TEXT DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_run (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, target_id TEXT DEFAULT '',
    summary TEXT DEFAULT '', status TEXT DEFAULT 'ok', ms INTEGER DEFAULT 0,
    detail TEXT DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_deploy (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, assistant_id TEXT NOT NULL, api_key TEXT NOT NULL,
    status TEXT DEFAULT 'live', calls INTEGER DEFAULT 0, last_error TEXT DEFAULT '',
    allowed_origins TEXT DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_usage (
    owner TEXT NOT NULL, ym TEXT NOT NULL, queries INTEGER DEFAULT 0,
    PRIMARY KEY (owner, ym)
);
CREATE TABLE IF NOT EXISTS ws_eval (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, question TEXT NOT NULL, results TEXT DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_feedback (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT DEFAULT 'bug', message TEXT NOT NULL,
    page TEXT DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_provider (
    owner TEXT NOT NULL, provider TEXT NOT NULL, base_url TEXT DEFAULT '', model TEXT DEFAULT '',
    status TEXT DEFAULT 'unknown', detail TEXT DEFAULT '', updated_at TEXT NOT NULL,
    PRIMARY KEY (owner, provider)
);
CREATE TABLE IF NOT EXISTS ws_setting (
    owner TEXT PRIMARY KEY, default_model TEXT DEFAULT '', mode TEXT DEFAULT 'beginner', updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_app_log (
    id TEXT PRIMARY KEY, deploy_id TEXT NOT NULL, owner TEXT NOT NULL, question TEXT DEFAULT '',
    answer TEXT DEFAULT '', ms INTEGER DEFAULT 0, ok INTEGER DEFAULT 1, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ws_page_visit (
    id TEXT PRIMARY KEY,
    ts INTEGER NOT NULL,
    day_utc TEXT NOT NULL,
    visitor_hash TEXT NOT NULL,
    path TEXT NOT NULL,
    referrer_host TEXT DEFAULT '',
    device TEXT DEFAULT 'desktop',
    country TEXT DEFAULT '',
    is_bot INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ws_page_visit_day ON ws_page_visit(day_utc);
CREATE INDEX IF NOT EXISTS idx_ws_page_visit_ts ON ws_page_visit(ts);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


_schema_ready: set[tuple[str, int]] = set()


def connect() -> sqlite3.Connection:
    path = db_path()
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path, timeout=15)
    con.row_factory = sqlite3.Row
    # Creating the schema on every connection took a write lock and most of each request's time.
    # The file id changes if the database file is replaced.
    ready_key = (path, os.stat(path).st_ino)
    if ready_key in _schema_ready:
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='ws_page_visit'").fetchone():
            return con
    con.executescript(SCHEMA)
    # Safe idempotent upgrade for pre-existing ws_doc / ws_deploy tables
    cols = {r[1] for r in con.execute("PRAGMA table_info(ws_doc)").fetchall()}
    if "pii_redacted" not in cols:
        con.execute("ALTER TABLE ws_doc ADD COLUMN pii_redacted INTEGER DEFAULT 0")
    if "scrub_receipt" not in cols:
        con.execute("ALTER TABLE ws_doc ADD COLUMN scrub_receipt TEXT DEFAULT '{}'")
    dcols = {r[1] for r in con.execute("PRAGMA table_info(ws_deploy)").fetchall()}
    if "allowed_origins" not in dcols:
        con.execute("ALTER TABLE ws_deploy ADD COLUMN allowed_origins TEXT DEFAULT ''")
    row_guard.protect(con)
    con.commit()
    _schema_ready.add(ready_key)
    return con


def _rows(sql: str, args: tuple = (), one: bool = False) -> Any:
    con = connect()
    try:
        cur = con.execute(sql, args)
        rows = cur.fetchall()
        return (dict(rows[0]) if rows else None) if one else [dict(r) for r in rows]
    finally:
        con.close()


def _exec(sql: str, args: tuple = ()) -> None:
    con = connect()
    try:
        con.execute(sql, args)
        con.commit()
    finally:
        con.close()


# ── cloud mirror helpers (ephemeral serverless /tmp durability) ─────────────
_CLOUD_CHUNKS_PER_FILE = 400


def _cloud_active(owner: str) -> bool:
    if _cloud is None:
        return False
    try:
        return bool(_cloud.is_active(owner))
    except Exception:
        return False


def _sync_public_deploys(owner: str, assistant_id: str | None = None, kb_id: str | None = None) -> None:
    if _pub_pg is None:
        return
    try:
        _pub_pg.sync_owner_deployments(owner, sys.modules[__name__], assistant_id=assistant_id, kb_id=kb_id)
    except Exception:
        pass


_deferred_kbs: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar("kaveri_deferred_kbs", default=None)


@contextlib.contextmanager
def batch_kb_changes(owner: str, kb_id: str):
    """Group many edits to one knowledge base into a single cloud save when the block ends.

    Yields a dict; after the block, ``result["saved"]`` is False when cloud storage was
    active but the save failed, so callers can tell the user instead of losing data silently.
    """
    result: dict[str, Any] = {"saved": True}
    token = _deferred_kbs.set({*(_deferred_kbs.get() or set()), kb_id})
    try:
        yield result
    finally:
        _deferred_kbs.reset(token)
        result["saved"] = _mirror_kb_bundle(owner, kb_id)


def _save_kb_to_cloud(owner: str, kb_id: str) -> bool:
    """Save every chunk. Chunks past the first batch go into part files.

    Part names carry a revision and the main file is written last, so a failed save
    leaves the previous complete copy in place.
    """
    kb = _rows("SELECT * FROM ws_kb WHERE owner=? AND id=?", (owner, kb_id), one=True)
    if not kb:
        return True
    docs = _rows("SELECT * FROM ws_doc WHERE owner=? AND kb_id=? ORDER BY created_at", (owner, kb_id))
    chunks = _rows("SELECT * FROM ws_chunk WHERE owner=? AND kb_id=? ORDER BY doc_id, ord", (owner, kb_id))
    previous = _cloud.get(owner, "ws_kbs", kb_id)
    old_parts = list((previous or {}).get("chunk_parts") or []) if isinstance(previous, dict) else []
    rev = uuid.uuid4().hex[:8]
    parts: list[str] = []
    for start in range(_CLOUD_CHUNKS_PER_FILE, len(chunks), _CLOUD_CHUNKS_PER_FILE):
        part_id = f"{kb_id}.{rev}.{len(parts) + 1}"
        body = {"kb_id": kb_id, "chunks": chunks[start:start + _CLOUD_CHUNKS_PER_FILE]}
        if not _cloud.put(owner, "ws_kb_parts", part_id, body):
            return False
        parts.append(part_id)
    main = {"kb": kb, "docs": docs, "chunks": chunks[:_CLOUD_CHUNKS_PER_FILE],
            "chunk_parts": parts, "chunk_total": len(chunks)}
    if not _cloud.put(owner, "ws_kbs", kb_id, main):
        return False
    for part_id in old_parts:
        _cloud.delete(owner, "ws_kb_parts", str(part_id))
    return True


def _mirror_kb_bundle(owner: str, kb_id: str) -> bool:
    if kb_id in (_deferred_kbs.get() or set()):
        return True
    saved = True
    if _cloud_active(owner):
        try:
            saved = _save_kb_to_cloud(owner, kb_id)
        except Exception:
            saved = False
    _sync_public_deploys(owner, kb_id=kb_id)
    return saved


def _with_chunk_parts(owner: str, blob: dict[str, Any]) -> dict[str, Any]:
    """Return the blob with its part files joined, skipping the download when chunks are already local."""
    parts = blob.get("chunk_parts") or []
    if not parts:
        return blob
    kb_id = str((blob.get("kb") or {}).get("id") or "")
    local = _rows("SELECT COUNT(*) AS n FROM ws_chunk WHERE owner=? AND kb_id=?", (owner, kb_id), one=True)
    if int((local or {}).get("n") or 0) >= int(blob.get("chunk_total") or 0):
        return blob
    chunks = list(blob.get("chunks") or [])
    for part_id in parts:
        part = _cloud.get(owner, "ws_kb_parts", str(part_id))
        if not isinstance(part, dict):
            raise RuntimeError("A saved part of this knowledge base could not be loaded.")
        chunks.extend(part.get("chunks") or [])
    return {**blob, "chunks": chunks}


def _hydrate_kb_blob(owner: str, blob: dict[str, Any]) -> None:
    kb = blob.get("kb") if isinstance(blob, dict) else None
    if not isinstance(kb, dict) or not kb.get("id"):
        return
    if str(kb.get("owner") or "").strip().lower() != owner.strip().lower():
        return
    kid = str(kb["id"])
    docs = blob.get("docs") if isinstance(blob.get("docs"), list) else []
    chunks = blob.get("chunks") if isinstance(blob.get("chunks"), list) else []
    con = connect()
    try:
        con.execute(
            "INSERT OR REPLACE INTO ws_kb(id,owner,name,description,embed_state,embed_engine,created_at) VALUES(?,?,?,?,?,?,?)",
            (kid, owner, kb.get("name") or "", kb.get("description") or "", kb.get("embed_state") or "",
             kb.get("embed_engine") or "", kb.get("created_at") or _now()),
        )
        for d in docs:
            if not isinstance(d, dict) or not d.get("id") or str(d.get("owner") or "").strip().lower() != owner.strip().lower():
                continue
            con.execute(
                "INSERT OR REPLACE INTO ws_doc(id,kb_id,owner,name,mime,size,status,error,chars,chunks,pii_redacted,scrub_receipt,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (d["id"], kid, owner, d.get("name") or "", d.get("mime") or "", int(d.get("size") or 0),
                 d.get("status") or "uploaded", d.get("error") or "", int(d.get("chars") or 0),
                 int(d.get("chunks") or 0), int(d.get("pii_redacted") or 0),
                 d.get("scrub_receipt") if isinstance(d.get("scrub_receipt"), str) else json.dumps(d.get("scrub_receipt") or {}),
                 d.get("created_at") or _now()),
            )
        for c in chunks:
            if not isinstance(c, dict) or not c.get("id") or str(c.get("owner") or "").strip().lower() != owner.strip().lower():
                continue
            con.execute(
                "INSERT OR REPLACE INTO ws_chunk(id,kb_id,doc_id,owner,ord,text,vec,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (c["id"], kid, c.get("doc_id") or "", owner, int(c.get("ord") or 0),
                 c.get("text") or "", c.get("vec") or "{}", c.get("created_at") or _now()),
            )
        con.commit()
    finally:
        con.close()


def _hydrate_kb_if_missing(owner: str, kb_id: str | None = None) -> None:
    if not _cloud_active(owner):
        return
    try:
        if kb_id:
            if _rows("SELECT id FROM ws_kb WHERE owner=? AND id=?", (owner, kb_id), one=True):
                return
            blob = _cloud.get(owner, "ws_kbs", kb_id)
            if isinstance(blob, dict):
                _hydrate_kb_blob(owner, _with_chunk_parts(owner, blob))
            return
        for blob in _cloud.list_bucket(owner, "ws_kbs", limit=50):
            if isinstance(blob, dict):
                _hydrate_kb_blob(owner, _with_chunk_parts(owner, blob))
    except Exception:
        pass


# ── knowledge bases ─────────────────────────────────────────────────────────
def create_kb(owner: str, name: str, description: str = "") -> dict:
    kid = _id("kb")
    _exec("INSERT INTO ws_kb(id,owner,name,description,created_at) VALUES(?,?,?,?,?)",
          (kid, owner, name[:120], description[:500], _now()))
    _mirror_kb_bundle(owner, kid)
    return get_kb(owner, kid) or {}


def get_kb(owner: str, kb_id: str) -> dict | None:
    row = _rows("SELECT * FROM ws_kb WHERE owner=? AND id=?", (owner, kb_id), one=True)
    if not row:
        _hydrate_kb_if_missing(owner, kb_id)
        row = _rows("SELECT * FROM ws_kb WHERE owner=? AND id=?", (owner, kb_id), one=True)
    return row


def list_kbs(owner: str) -> list[dict]:
    _hydrate_kb_if_missing(owner)
    return _rows("SELECT * FROM ws_kb WHERE owner=? ORDER BY created_at DESC", (owner,))


def delete_kb(owner: str, kb_id: str) -> bool:
    if not get_kb(owner, kb_id):
        return False
    con = connect()
    try:
        con.execute("DELETE FROM ws_chunk WHERE owner=? AND kb_id=?", (owner, kb_id))
        con.execute("DELETE FROM ws_doc WHERE owner=? AND kb_id=?", (owner, kb_id))
        con.execute("DELETE FROM ws_kb WHERE owner=? AND id=?", (owner, kb_id))
        con.commit()
    finally:
        con.close()
    if _cloud_active(owner):
        try:
            main = _cloud.get(owner, "ws_kbs", kb_id)
            for part_id in ((main or {}).get("chunk_parts") or []):
                _cloud.delete(owner, "ws_kb_parts", str(part_id))
            _cloud.delete(owner, "ws_kbs", kb_id)
        except Exception:
            pass
    return True


def set_kb_embed_state(owner: str, kb_id: str, state: dict, engine: str) -> None:
    _exec("UPDATE ws_kb SET embed_state=?, embed_engine=? WHERE owner=? AND id=?",
          (json.dumps(state), engine, owner, kb_id))
    _mirror_kb_bundle(owner, kb_id)


# ── documents & chunks ──────────────────────────────────────────────────────
def add_doc(owner: str, kb_id: str, name: str, mime: str, size: int) -> dict:
    did = _id("doc")
    _exec("INSERT INTO ws_doc(id,kb_id,owner,name,mime,size,status,created_at) VALUES(?,?,?,?,?,?,?,?)",
          (did, kb_id, owner, name[:200], mime[:100], size, "uploaded", _now()))
    _mirror_kb_bundle(owner, kb_id)
    return get_doc(owner, did) or {}


def get_doc(owner: str, doc_id: str) -> dict | None:
    return _rows("SELECT * FROM ws_doc WHERE owner=? AND id=?", (owner, doc_id), one=True)


def update_doc(owner: str, doc_id: str, **fields: Any) -> None:
    allowed = {"status", "error", "chars", "chunks", "name", "pii_redacted", "scrub_receipt"}
    keys = [k for k in fields if k in allowed]
    if not keys:
        return
    sets = ", ".join(f"{k}=?" for k in keys)
    _exec(f"UPDATE ws_doc SET {sets} WHERE owner=? AND id=?", tuple(fields[k] for k in keys) + (owner, doc_id))
    doc = get_doc(owner, doc_id)
    if doc and doc.get("kb_id"):
        _mirror_kb_bundle(owner, doc["kb_id"])


def list_docs(owner: str, kb_id: str) -> list[dict]:
    _hydrate_kb_if_missing(owner, kb_id)
    return _rows("SELECT * FROM ws_doc WHERE owner=? AND kb_id=? ORDER BY created_at", (owner, kb_id))


def delete_doc(owner: str, doc_id: str) -> bool:
    doc = get_doc(owner, doc_id)
    if not doc:
        return False
    kb_id = doc.get("kb_id") or ""
    con = connect()
    try:
        con.execute("DELETE FROM ws_chunk WHERE owner=? AND doc_id=?", (owner, doc_id))
        con.execute("DELETE FROM ws_doc WHERE owner=? AND id=?", (owner, doc_id))
        con.commit()
    finally:
        con.close()
    if kb_id:
        _mirror_kb_bundle(owner, kb_id)
    return True


def add_chunk(owner: str, kb_id: str, doc_id: str, ord_: int, text: str, vec: dict) -> str:
    cid = _id("chk")
    _exec("INSERT INTO ws_chunk(id,kb_id,doc_id,owner,ord,text,vec,created_at) VALUES(?,?,?,?,?,?,?,?)",
          (cid, kb_id, doc_id, owner, ord_, text, json.dumps(vec), _now()))
    _mirror_kb_bundle(owner, kb_id)
    return cid


def add_chunks(owner: str, kb_id: str, doc_id: str, texts: list[str]) -> None:
    """Insert all chunks of a document in one transaction, then save to the cloud once."""
    now = _now()
    con = connect()
    try:
        con.executemany(
            "INSERT INTO ws_chunk(id,kb_id,doc_id,owner,ord,text,vec,created_at) VALUES(?,?,?,?,?,?,?,?)",
            [(_id("chk"), kb_id, doc_id, owner, i, t, "{}", now) for i, t in enumerate(texts)],
        )
        con.commit()
    finally:
        con.close()
    _mirror_kb_bundle(owner, kb_id)


def get_chunk_at(owner: str, kb_id: str, doc_id: str, ord_: int) -> dict | None:
    return _rows("SELECT id, ord, text FROM ws_chunk WHERE owner=? AND kb_id=? AND doc_id=? AND ord=?",
                 (owner, kb_id, doc_id, ord_), one=True)


def kb_signature(owner: str, kb_id: str) -> tuple:
    """Changes whenever the knowledge base's chunks change; lets callers cache work on them."""
    row = _rows("SELECT COUNT(*) AS n, MAX(rowid) AS top, TOTAL(LENGTH(text)) AS size FROM ws_chunk WHERE owner=? AND kb_id=?",
                (owner, kb_id), one=True) or {}
    return db_path(), row.get("n"), row.get("top"), row.get("size")


def chunks_for_kb(owner: str, kb_id: str) -> list[dict]:
    _hydrate_kb_if_missing(owner, kb_id)
    return _rows("SELECT c.*, d.name AS doc_name FROM ws_chunk c JOIN ws_doc d ON d.id=c.doc_id "
                 "WHERE c.owner=? AND c.kb_id=? ORDER BY c.ord", (owner, kb_id))


# ── assistants / agents / workflows (with cloud mirror hydration) ───────────
def _mirror_row(owner: str, bucket: str, item_id: str, row: dict[str, Any] | None) -> None:
    if not row or not _cloud_active(owner):
        return
    try:
        _cloud.put(owner, bucket, str(item_id), row)
    except Exception:
        pass


def _delete_mirror(owner: str, bucket: str, item_id: str) -> None:
    if not _cloud_active(owner):
        return
    try:
        _cloud.delete(owner, bucket, str(item_id))
    except Exception:
        pass


def _hydrate_assistant_blob(owner: str, blob: dict[str, Any]) -> None:
    if not isinstance(blob, dict) or not blob.get("id"):
        return
    if str(blob.get("owner") or "").strip().lower() != owner.strip().lower():
        return
    _exec(
        "INSERT OR REPLACE INTO ws_assistant"
        "(id,owner,name,description,instructions,model,kb_id,language,style,tools,version,created_at,updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            str(blob["id"]), owner, str(blob.get("name") or "Assistant"), str(blob.get("description") or ""),
            str(blob.get("instructions") or ""), str(blob.get("model") or ""), str(blob.get("kb_id") or ""),
            str(blob.get("language") or "English"), str(blob.get("style") or "Friendly"),
            blob.get("tools") if isinstance(blob.get("tools"), str) else json.dumps(blob.get("tools") or []),
            int(blob.get("version") or 1), str(blob.get("created_at") or _now()), str(blob.get("updated_at") or _now()),
        ),
    )


def _hydrate_assistants(owner: str, aid: str | None = None) -> None:
    if not _cloud_active(owner):
        return
    try:
        if aid:
            blob = _cloud.get(owner, "ws_assistants", aid)
            if isinstance(blob, dict):
                _hydrate_assistant_blob(owner, blob)
            return
        for blob in _cloud.list_bucket(owner, "ws_assistants", limit=100):
            if isinstance(blob, dict):
                _hydrate_assistant_blob(owner, blob)
    except Exception:
        pass


def _hydrate_agent_blob(owner: str, blob: dict[str, Any]) -> None:
    if not isinstance(blob, dict) or not blob.get("id"):
        return
    if str(blob.get("owner") or "").strip().lower() != owner.strip().lower():
        return
    _exec(
        "INSERT OR REPLACE INTO ws_agent(id,owner,name,instructions,model,kb_id,tools,created_at) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (
            str(blob["id"]), owner, str(blob.get("name") or "Agent"), str(blob.get("instructions") or ""),
            str(blob.get("model") or ""), str(blob.get("kb_id") or ""),
            blob.get("tools") if isinstance(blob.get("tools"), str) else json.dumps(blob.get("tools") or []),
            str(blob.get("created_at") or _now()),
        ),
    )


def _hydrate_agents(owner: str, gid: str | None = None) -> None:
    if not _cloud_active(owner):
        return
    try:
        if gid:
            blob = _cloud.get(owner, "ws_agents", gid)
            if isinstance(blob, dict):
                _hydrate_agent_blob(owner, blob)
            return
        for blob in _cloud.list_bucket(owner, "ws_agents", limit=100):
            if isinstance(blob, dict):
                _hydrate_agent_blob(owner, blob)
    except Exception:
        pass


def _hydrate_workflow_blob(owner: str, blob: dict[str, Any]) -> None:
    if not isinstance(blob, dict) or not blob.get("id"):
        return
    if str(blob.get("owner") or "").strip().lower() != owner.strip().lower():
        return
    _exec(
        "INSERT OR REPLACE INTO ws_workflow(id,owner,name,description,nodes,created_at,updated_at) "
        "VALUES(?,?,?,?,?,?,?)",
        (
            str(blob["id"]), owner, str(blob.get("name") or "Workflow"), str(blob.get("description") or ""),
            blob.get("nodes") if isinstance(blob.get("nodes"), str) else json.dumps(blob.get("nodes") or []),
            str(blob.get("created_at") or _now()), str(blob.get("updated_at") or _now()),
        ),
    )


def _hydrate_workflows(owner: str, wid: str | None = None) -> None:
    if not _cloud_active(owner):
        return
    try:
        if wid:
            blob = _cloud.get(owner, "ws_workflows", wid)
            if isinstance(blob, dict):
                _hydrate_workflow_blob(owner, blob)
            return
        for blob in _cloud.list_bucket(owner, "ws_workflows", limit=100):
            if isinstance(blob, dict):
                _hydrate_workflow_blob(owner, blob)
    except Exception:
        pass


def create_assistant(owner: str, payload: dict) -> dict:
    aid = _id("asst")
    now = _now()
    _exec("INSERT INTO ws_assistant(id,owner,name,description,instructions,model,kb_id,language,style,tools,version,created_at,updated_at)"
          " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
          (aid, owner, payload.get("name", "Assistant")[:120], payload.get("description", "")[:400],
           payload.get("instructions", "")[:4000], payload.get("model", ""), payload.get("kb_id", ""),
           payload.get("language", "English")[:40], payload.get("style", "Friendly")[:40],
           json.dumps(payload.get("tools", [])), 1, now, now))
    row = _rows("SELECT * FROM ws_assistant WHERE owner=? AND id=?", (owner, aid), one=True) or {}
    _mirror_row(owner, "ws_assistants", aid, row)
    return row


def get_assistant(owner: str, aid: str) -> dict | None:
    row = _rows("SELECT * FROM ws_assistant WHERE owner=? AND id=?", (owner, aid), one=True)
    if not row:
        _hydrate_assistants(owner, aid)
        row = _rows("SELECT * FROM ws_assistant WHERE owner=? AND id=?", (owner, aid), one=True)
    return row


def list_assistants(owner: str) -> list[dict]:
    _hydrate_assistants(owner)
    return _rows("SELECT * FROM ws_assistant WHERE owner=? ORDER BY updated_at DESC", (owner,))


def update_assistant(owner: str, aid: str, payload: dict) -> dict | None:
    cur = get_assistant(owner, aid)
    if not cur:
        return None
    fields = {k: v for k, v in payload.items()
              if k in {"name", "description", "instructions", "model", "kb_id", "language", "style"}}
    if "tools" in payload:
        fields["tools"] = json.dumps(payload["tools"])
    if not fields:
        return cur
    sets = ", ".join(f"{k}=?" for k in fields)
    _exec(f"UPDATE ws_assistant SET {sets}, version=version+1, updated_at=? WHERE owner=? AND id=?",
          tuple(fields.values()) + (_now(), owner, aid))
    row = _rows("SELECT * FROM ws_assistant WHERE owner=? AND id=?", (owner, aid), one=True)
    _mirror_row(owner, "ws_assistants", aid, row)
    _sync_public_deploys(owner, assistant_id=aid)
    return row


def delete_assistant(owner: str, aid: str) -> bool:
    if not get_assistant(owner, aid):
        return False
    _exec("DELETE FROM ws_assistant WHERE owner=? AND id=?", (owner, aid))
    _delete_mirror(owner, "ws_assistants", aid)
    return True


def create_agent(owner: str, payload: dict) -> dict:
    gid = _id("agent")
    _exec("INSERT INTO ws_agent(id,owner,name,instructions,model,kb_id,tools,created_at) VALUES(?,?,?,?,?,?,?,?)",
          (gid, owner, payload.get("name", "Agent")[:120], payload.get("instructions", "")[:4000],
           payload.get("model", ""), payload.get("kb_id", ""), json.dumps(payload.get("tools", [])), _now()))
    row = _rows("SELECT * FROM ws_agent WHERE owner=? AND id=?", (owner, gid), one=True) or {}
    _mirror_row(owner, "ws_agents", gid, row)
    return row


def get_agent(owner: str, gid: str) -> dict | None:
    row = _rows("SELECT * FROM ws_agent WHERE owner=? AND id=?", (owner, gid), one=True)
    if not row:
        _hydrate_agents(owner, gid)
        row = _rows("SELECT * FROM ws_agent WHERE owner=? AND id=?", (owner, gid), one=True)
    return row


def list_agents(owner: str) -> list[dict]:
    _hydrate_agents(owner)
    return _rows("SELECT * FROM ws_agent WHERE owner=? ORDER BY created_at DESC", (owner,))


def delete_agent(owner: str, gid: str) -> bool:
    if not get_agent(owner, gid):
        return False
    _exec("DELETE FROM ws_agent WHERE owner=? AND id=?", (owner, gid))
    _delete_mirror(owner, "ws_agents", gid)
    return True


def create_workflow(owner: str, payload: dict) -> dict:
    wid = _id("wf")
    now = _now()
    _exec("INSERT INTO ws_workflow(id,owner,name,description,nodes,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
          (wid, owner, payload.get("name", "Workflow")[:120], payload.get("description", "")[:400],
           json.dumps(payload.get("nodes", [])), now, now))
    row = _rows("SELECT * FROM ws_workflow WHERE owner=? AND id=?", (owner, wid), one=True) or {}
    _mirror_row(owner, "ws_workflows", wid, row)
    return row


def get_workflow(owner: str, wid: str) -> dict | None:
    row = _rows("SELECT * FROM ws_workflow WHERE owner=? AND id=?", (owner, wid), one=True)
    if not row:
        _hydrate_workflows(owner, wid)
        row = _rows("SELECT * FROM ws_workflow WHERE owner=? AND id=?", (owner, wid), one=True)
    return row


def list_workflows(owner: str) -> list[dict]:
    _hydrate_workflows(owner)
    return _rows("SELECT * FROM ws_workflow WHERE owner=? ORDER BY updated_at DESC", (owner,))


def update_workflow(owner: str, wid: str, payload: dict) -> dict | None:
    cur = get_workflow(owner, wid)
    if not cur:
        return None
    fields = {k: v for k, v in payload.items() if k in {"name", "description"}}
    if "nodes" in payload:
        fields["nodes"] = json.dumps(payload["nodes"])
    if not fields:
        return cur
    sets = ", ".join(f"{k}=?" for k in fields)
    _exec(f"UPDATE ws_workflow SET {sets}, updated_at=? WHERE owner=? AND id=?",
          tuple(fields.values()) + (_now(), owner, wid))
    row = _rows("SELECT * FROM ws_workflow WHERE owner=? AND id=?", (owner, wid), one=True)
    _mirror_row(owner, "ws_workflows", wid, row)
    return row


def delete_workflow(owner: str, wid: str) -> bool:
    if not get_workflow(owner, wid):
        return False
    _exec("DELETE FROM ws_workflow WHERE owner=? AND id=?", (owner, wid))
    _delete_mirror(owner, "ws_workflows", wid)
    return True


# ── runs / deploys / evals / feedback / providers ───────────────────────────
def add_run(owner: str, kind: str, target_id: str, summary: str, status: str = "ok",
            ms: int = 0, detail: Any = None) -> str:
    rid = _id("run")
    _exec("INSERT INTO ws_run(id,owner,kind,target_id,summary,status,ms,detail,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
          (rid, owner, kind, target_id, summary[:300], status, int(ms), json.dumps(detail or {}), _now()))
    return rid


def list_runs(owner: str, limit: int = 25, kind: str | None = None) -> list[dict]:
    if kind:
        return _rows("SELECT * FROM ws_run WHERE owner=? AND kind=? ORDER BY created_at DESC LIMIT ?",
                     (owner, kind, limit))
    return _rows("SELECT * FROM ws_run WHERE owner=? ORDER BY created_at DESC LIMIT ?", (owner, limit))


def _hydrate_deploy_blob(owner: str, blob: dict[str, Any]) -> None:
    if not isinstance(blob, dict) or not blob.get("id") or not blob.get("api_key"):
        return
    if str(blob.get("owner") or "").strip().lower() != owner.strip().lower():
        return
    _exec(
        "INSERT OR REPLACE INTO ws_deploy(id,owner,assistant_id,api_key,status,calls,last_error,allowed_origins,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (
            str(blob["id"]), owner, str(blob.get("assistant_id") or ""), str(blob.get("api_key") or ""),
            str(blob.get("status") or "live"), int(blob.get("calls") or 0),
            str(blob.get("last_error") or ""), str(blob.get("allowed_origins") or ""),
            str(blob.get("created_at") or _now()),
        ),
    )


def _hydrate_deploys(owner: str, did: str | None = None) -> None:
    if not _cloud_active(owner):
        return
    try:
        if did:
            blob = _cloud.get(owner, "ws_deploys", did)
            if isinstance(blob, dict):
                _hydrate_deploy_blob(owner, blob)
            return
        for blob in _cloud.list_bucket(owner, "ws_deploys", limit=100):
            if isinstance(blob, dict):
                _hydrate_deploy_blob(owner, blob)
    except Exception:
        pass


def create_deploy(owner: str, assistant_id: str, api_key: str) -> dict:
    did = _id("app")
    _exec("INSERT INTO ws_deploy(id,owner,assistant_id,api_key,status,created_at) VALUES(?,?,?,?,?,?)",
          (did, owner, assistant_id, api_key, "live", _now()))
    row = _rows("SELECT * FROM ws_deploy WHERE owner=? AND id=?", (owner, did), one=True) or {}
    _mirror_row(owner, "ws_deploys", did, row)
    if _pub_pg is not None and row:
        try:
            bundle = _pub_pg._build_runtime_bundle(sys.modules[__name__], owner, assistant_id)  # noqa: SLF001
            _pub_pg.upsert_deployment(owner, row, bundle)
        except Exception:
            pass
    return row


def get_deploy(owner: str, did: str) -> dict | None:
    row = _rows("SELECT * FROM ws_deploy WHERE owner=? AND id=?", (owner, did), one=True)
    if not row:
        _hydrate_deploys(owner, did)
        row = _rows("SELECT * FROM ws_deploy WHERE owner=? AND id=?", (owner, did), one=True)
    return row


def get_deploy_by_key(api_key: str) -> dict | None:
    if not api_key:
        return None
    if _pub_pg is not None and _pub_pg._public_rest_config():  # noqa: SLF001
        resolved = _pub_pg.resolve_by_key_and_hydrate(api_key, sys.modules[__name__])
        if isinstance(resolved, dict):
            return resolved
        if resolved is False:  # Postgres unreachable -> fall back to local cache (never fail open on a miss)
            return _rows("SELECT * FROM ws_deploy WHERE api_key=?", (api_key,), one=True)
        # Authoritative miss from Postgres: evict stale local cache row if present
        hashed = _pub_pg._hash_key(api_key)  # noqa: SLF001
        _exec("DELETE FROM ws_deploy WHERE api_key IN (?, ?)", (api_key, hashed))
        return None
    return _rows("SELECT * FROM ws_deploy WHERE api_key=?", (api_key,), one=True)


def get_deploy_by_id(did: str) -> dict | None:
    if not did:
        return None
    if _pub_pg is not None and _pub_pg._public_rest_config():  # noqa: SLF001
        resolved = _pub_pg.resolve_by_id_and_hydrate(did, sys.modules[__name__])
        if isinstance(resolved, dict):
            return resolved
        if resolved is False:
            return _rows("SELECT * FROM ws_deploy WHERE id=?", (did,), one=True)
        _exec("DELETE FROM ws_deploy WHERE id=?", (did,))
        return None
    return _rows("SELECT * FROM ws_deploy WHERE id=?", (did,), one=True)


def list_deploys(owner: str) -> list[dict]:
    _hydrate_deploys(owner)
    return _rows("SELECT * FROM ws_deploy WHERE owner=? ORDER BY created_at DESC", (owner,))


def delete_deploy(owner: str, did: str) -> bool:
    if not get_deploy(owner, did):
        return False
    con = connect()
    try:
        con.execute("DELETE FROM ws_app_log WHERE owner=? AND deploy_id=?", (owner, did))
        con.execute("DELETE FROM ws_deploy WHERE owner=? AND id=?", (owner, did))
        con.commit()
    finally:
        con.close()
    _delete_mirror(owner, "ws_deploys", did)
    if _pub_pg is not None:
        try:
            _pub_pg.delete_deployment(owner, did)
        except Exception:
            pass
        _pub_pg.delete_questions(owner, did)
    return True


def log_app_call(deploy_id: str, owner: str, question: str, answer: str, ms: int, ok: bool) -> None:
    entry = {"id": _id("log"), "deploy_id": deploy_id, "question": question[:500], "answer": answer[:2000],
             "ms": int(ms), "ok": 1 if ok else 0, "created_at": _now()}
    con = connect()
    try:
        con.execute("INSERT INTO ws_app_log(id,deploy_id,owner,question,answer,ms,ok,created_at) VALUES(?,?,?,?,?,?,?,?)",
                    (entry["id"], deploy_id, owner, entry["question"], entry["answer"], entry["ms"], entry["ok"], entry["created_at"]))
        con.execute("UPDATE ws_deploy SET calls=calls+1, last_error=? WHERE id=?",
                    ("" if ok else answer[:300], deploy_id))
        con.commit()
    finally:
        con.close()
    if _pub_pg is not None:
        try:
            _pub_pg.record_call(deploy_id, "" if ok else answer[:300])
        except Exception:
            pass
        _pub_pg.save_question(owner, entry)


def list_questions(owner: str, limit: int = 1000) -> list[dict]:
    """Newest visitor questions across all of the owner's assistants.

    The shared copy is used when it is available: each serverless instance only sees its own SQLite rows.
    """
    shared = _pub_pg.list_questions(owner, limit) if _pub_pg is not None else None
    if shared is not None:
        return shared
    return _rows("SELECT id,deploy_id,question,answer,ms,ok,created_at FROM ws_app_log WHERE owner=? "
                 "ORDER BY created_at DESC, rowid DESC LIMIT ?", (owner, limit))


def list_app_logs(owner: str, deploy_id: str, limit: int = 30) -> list[dict]:
    return _rows("SELECT * FROM ws_app_log WHERE owner=? AND deploy_id=? ORDER BY created_at DESC LIMIT ?",
                 (owner, deploy_id, limit))


def update_deploy_origins(owner: str, did: str, allowed_origins: str) -> dict | None:
    cur = get_deploy(owner, did)
    if not cur:
        return None
    cleaned = ",".join(
        p.strip().lower().removeprefix("https://").removeprefix("http://").split("/", 1)[0]
        for p in str(allowed_origins or "").split(",")
        if p.strip()
    )[:500]
    _exec("UPDATE ws_deploy SET allowed_origins=? WHERE owner=? AND id=?", (cleaned, owner, did))
    row = get_deploy(owner, did)
    _mirror_row(owner, "ws_deploys", did, row)
    if row and _pub_pg is not None:
        try:
            bundle = _pub_pg._build_runtime_bundle(sys.modules[__name__], owner, str(row.get("assistant_id") or ""))  # noqa: SLF001
            _pub_pg.upsert_deployment(owner, row, bundle)
        except Exception:
            pass
    return row


def _current_ym() -> str:
    return time.strftime("%Y-%m", time.gmtime())


def get_monthly_quota_limit(owner: str) -> int:
    """From the owner's plan. KAVERI_PLAN_MONTHLY_LIMIT gives everyone the same limit instead."""
    fixed = (os.environ.get("KAVERI_PLAN_MONTHLY_LIMIT") or "").strip()
    if fixed.isdigit():
        return max(1, int(fixed))
    import plans  # plans.py reads this module
    return plans.question_limit(owner)


def get_monthly_usage(owner: str, ym: str = "") -> dict[str, Any]:
    period = ym or _current_ym()
    limit = get_monthly_quota_limit(owner)
    shared = _pub_pg.read_usage(owner, period) if _pub_pg is not None else None
    if shared is None:
        row = _rows("SELECT queries FROM ws_usage WHERE owner=? AND ym=?", (owner, period), one=True)
        shared = int((row or {}).get("queries") or 0)
    used = shared
    pct = round((100.0 * used / limit), 1) if limit else 0.0
    warn = "100_pct" if used >= limit else ("80_pct" if used >= int(0.8 * limit) else "")
    return {"period": period, "used": used, "limit": limit, "pct": pct, "warning": warn}


def check_and_increment_quota(owner: str, limit: int | None = None) -> tuple[bool, int, int, str]:
    """Atomically enforce monthly query quota. Returns (allowed, used, limit, warning)."""
    period = _current_ym()
    cap = int(limit if limit is not None else get_monthly_quota_limit(owner))
    shared = _pub_pg.consume_query(owner, period, cap) if _pub_pg is not None else None
    if shared is not None:
        allowed, used = shared
        warn = "100_pct" if used >= cap else ("80_pct" if used >= int(0.8 * cap) else "")
        return allowed, used, cap, warn
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")  # two requests must not read the same count
        row = con.execute("SELECT queries FROM ws_usage WHERE owner=? AND ym=?", (owner, period)).fetchone()
        used = int(row[0]) if row else 0
        if used >= cap:
            return False, used, cap, "100_pct"
        new_used = used + 1
        con.execute(
            "INSERT INTO ws_usage(owner, ym, queries) VALUES(?, ?, ?) "
            "ON CONFLICT(owner, ym) DO UPDATE SET queries=excluded.queries",
            (owner, period, new_used),
        )
        con.commit()
    finally:
        con.close()
    warn = "100_pct" if new_used >= cap else ("80_pct" if new_used >= int(0.8 * cap) else "")
    return True, new_used, cap, warn


def purge_owner(owner: str) -> int:
    """DPDP erasure: remove every workspace row and live deployment belonging to owner."""
    em = str(owner or "").strip().lower()
    if not em:
        return 0
    deploys = _rows("SELECT id FROM ws_deploy WHERE owner=?", (em,))
    if _pub_pg is not None:
        for d in deploys:
            try:
                _pub_pg.delete_deployment(em, str(d["id"]))
            except Exception:
                pass
        _pub_pg.delete_questions(em)
    tables = (
        "ws_app_log", "ws_deploy", "ws_override", "ws_chunk", "ws_doc", "ws_kb",
        "ws_assistant", "ws_agent", "ws_workflow", "ws_run", "ws_eval",
        "ws_feedback", "ws_provider", "ws_setting", "ws_usage",
    )
    removed = 0
    con = connect()
    try:
        for t in tables:
            try:
                cur = con.execute(f"DELETE FROM {t} WHERE owner=?", (em,))
                removed += int(cur.rowcount or 0)
            except sqlite3.OperationalError:
                pass
        con.commit()
    finally:
        con.close()
    return removed


def add_eval(owner: str, question: str, results: list[dict]) -> str:
    eid = _id("eval")
    _exec("INSERT INTO ws_eval(id,owner,question,results,created_at) VALUES(?,?,?,?,?)",
          (eid, owner, question[:1000], json.dumps(results), _now()))
    return eid


def list_evals(owner: str, limit: int = 20) -> list[dict]:
    return _rows("SELECT * FROM ws_eval WHERE owner=? ORDER BY created_at DESC LIMIT ?", (owner, limit))


def add_feedback(owner: str, kind: str, message: str, page: str) -> str:
    fid = _id("fb")
    _exec("INSERT INTO ws_feedback(id,owner,kind,message,page,created_at) VALUES(?,?,?,?,?,?)",
          (fid, owner, kind[:40], message[:2000], page[:80], _now()))
    return fid


def list_feedback(owner: str, limit: int = 50) -> list[dict]:
    return _rows("SELECT * FROM ws_feedback WHERE owner=? ORDER BY created_at DESC LIMIT ?", (owner, limit))


def set_provider(owner: str, provider: str, base_url: str, model: str, status: str, detail: str) -> None:
    _exec("INSERT INTO ws_provider(owner,provider,base_url,model,status,detail,updated_at) VALUES(?,?,?,?,?,?,?) "
          "ON CONFLICT(owner,provider) DO UPDATE SET base_url=excluded.base_url, model=excluded.model, "
          "status=excluded.status, detail=excluded.detail, updated_at=excluded.updated_at",
          (owner, provider, base_url[:300], model[:120], status, detail[:300], _now()))


def get_providers(owner: str) -> list[dict]:
    return _rows("SELECT * FROM ws_provider WHERE owner=?", (owner,))


def delete_provider(owner: str, provider: str) -> None:
    _exec("DELETE FROM ws_provider WHERE owner=? AND provider=?", (owner, provider))


def get_setting(owner: str) -> dict:
    row = _rows("SELECT * FROM ws_setting WHERE owner=?", (owner,), one=True)
    if not row and _cloud_active(owner):
        try:
            blob = _cloud.get(owner, "ws_settings", "settings")
            if isinstance(blob, dict) and str(blob.get("owner") or "").strip().lower() == owner.strip().lower():
                _exec(
                    "INSERT OR REPLACE INTO ws_setting(owner,default_model,mode,updated_at) VALUES(?,?,?,?)",
                    (owner, str(blob.get("default_model") or ""), str(blob.get("mode") or "beginner"),
                     str(blob.get("updated_at") or _now())),
                )
                row = _rows("SELECT * FROM ws_setting WHERE owner=?", (owner,), one=True)
        except Exception:
            pass
    return row or {"owner": owner, "default_model": "", "mode": "beginner", "updated_at": ""}


def set_setting(owner: str, **fields: Any) -> dict:
    cur = get_setting(owner)
    default_model = fields.get("default_model", cur.get("default_model", ""))
    mode = fields.get("mode", cur.get("mode", "beginner"))
    _exec("INSERT INTO ws_setting(owner,default_model,mode,updated_at) VALUES(?,?,?,?) "
          "ON CONFLICT(owner) DO UPDATE SET default_model=excluded.default_model, mode=excluded.mode, "
          "updated_at=excluded.updated_at", (owner, default_model, mode, _now()))
    row = _rows("SELECT * FROM ws_setting WHERE owner=?", (owner,), one=True) or {"owner": owner, "default_model": default_model, "mode": mode, "updated_at": _now()}
    _mirror_row(owner, "ws_settings", "settings", row)
    return row


# ── Q&A overrides (human-in-the-loop corrections) ───────────────────────────
_NORM_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "can", "will", "would", "could", "should", "you", "your", "our", "is",
    "of", "to", "in", "on", "at", "by", "as", "an", "be", "or", "do", "does",
}


def _norm_question(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _norm_tokens(text: str) -> set[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) >= 2 and t not in _NORM_STOP]
    if not toks:
        toks = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return set(toks)


def _mirror_override(owner: str, row: dict[str, Any] | None) -> None:
    if not row or not _cloud_active(owner):
        return
    try:
        _cloud.put(owner, "ws_overrides", str(row["id"]), row)
    except Exception:
        pass


def _hydrate_overrides_if_missing(owner: str) -> None:
    if not _cloud_active(owner):
        return
    try:
        for blob in _cloud.list_bucket(owner, "ws_overrides", limit=200):
            if not isinstance(blob, dict) or not blob.get("id"):
                continue
            if str(blob.get("owner") or "").strip().lower() != owner.strip().lower():
                continue
            _exec(
                "INSERT OR IGNORE INTO ws_override"
                "(id,owner,kb_id,question,wrong_answer,proposed_answer,approved_answer,source_note,"
                "status,synced_to_rag,queued_for_finetune,created_at,approved_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(blob["id"]), owner, str(blob.get("kb_id") or ""),
                    str(blob.get("question") or ""), str(blob.get("wrong_answer") or ""),
                    str(blob.get("proposed_answer") or ""), str(blob.get("approved_answer") or ""),
                    str(blob.get("source_note") or ""), str(blob.get("status") or "pending"),
                    int(blob.get("synced_to_rag") or 0), int(blob.get("queued_for_finetune") or 0),
                    str(blob.get("created_at") or _now()), str(blob.get("approved_at") or ""),
                ),
            )
    except Exception:
        pass


def propose_override(
    owner: str,
    kb_id: str,
    question: str,
    wrong_answer: str,
    proposed_answer: str,
    source_note: str = "",
) -> dict:
    cid = _id("fix")
    now = _now()
    _exec(
        "INSERT INTO ws_override"
        "(id,owner,kb_id,question,wrong_answer,proposed_answer,approved_answer,source_note,"
        "status,synced_to_rag,queued_for_finetune,created_at,approved_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            cid, owner, (kb_id or "")[:120], question[:2000], wrong_answer[:4000],
            proposed_answer[:4000], "", (source_note or "")[:500], "pending", 0, 0, now, "",
        ),
    )
    row = get_override(owner, cid) or {}
    _mirror_override(owner, row)
    return row


def get_override(owner: str, cid: str) -> dict | None:
    row = _rows("SELECT * FROM ws_override WHERE owner=? AND id=?", (owner, cid), one=True)
    if not row:
        _hydrate_overrides_if_missing(owner)
        row = _rows("SELECT * FROM ws_override WHERE owner=? AND id=?", (owner, cid), one=True)
    return row


def approve_override(owner: str, cid: str, approved_answer: str, source_note: str = "") -> dict | None:
    cur = get_override(owner, cid)
    if not cur:
        return None
    now = _now()
    note = source_note[:500] if source_note else (cur.get("source_note") or "")
    _exec(
        "UPDATE ws_override SET approved_answer=?, source_note=?, status='approved', "
        "synced_to_rag=1, queued_for_finetune=1, approved_at=? WHERE owner=? AND id=?",
        (approved_answer[:4000], note, now, owner, cid),
    )
    row = _rows("SELECT * FROM ws_override WHERE owner=? AND id=?", (owner, cid), one=True)
    _mirror_override(owner, row)
    if row:
        _sync_public_deploys(owner, kb_id=str(row.get("kb_id") or "") or None)
    return row


def list_overrides(owner: str, kb_id: str = "", status: str = "") -> list[dict]:
    _hydrate_overrides_if_missing(owner)
    sql = "SELECT * FROM ws_override WHERE owner=?"
    args: list[Any] = [owner]
    if kb_id:
        sql += " AND kb_id IN ('', ?)"
        args.append(kb_id)
    if status:
        sql += " AND status=?"
        args.append(status)
    sql += " ORDER BY COALESCE(NULLIF(approved_at, ''), created_at) DESC"
    return _rows(sql, tuple(args))


def delete_override(owner: str, cid: str) -> bool:
    cur = get_override(owner, cid)
    if not cur:
        return False
    _exec("DELETE FROM ws_override WHERE owner=? AND id=?", (owner, cid))
    if _cloud_active(owner):
        try:
            _cloud.delete(owner, "ws_overrides", cid)
        except Exception:
            pass
    _sync_public_deploys(owner, kb_id=str(cur.get("kb_id") or "") or None)
    return True


def find_matching_override(owner: str, kb_id: str, question: str, candidates: list[dict] | None = None) -> dict | None:
    q_norm = _norm_question(question)
    if not q_norm:
        return None
    q_toks = _norm_tokens(question)
    if candidates is None:
        candidates = list_overrides(owner, kb_id=kb_id or "", status="approved")
    best: tuple[float, dict] | None = None
    for ov in candidates:
        if not (ov.get("approved_answer") or "").strip():
            continue
        o_norm = _norm_question(ov.get("question") or "")
        if not o_norm:
            continue
        if o_norm == q_norm:
            return ov
        o_toks = _norm_tokens(ov.get("question") or "")
        if not q_toks or not o_toks:
            continue
        inter = len(q_toks & o_toks)
        union = len(q_toks | o_toks)
        jaccard = inter / union if union else 0.0
        overlap = inter / min(len(q_toks), len(o_toks))
        if jaccard >= 0.72 or (len(q_toks) >= 3 and len(o_toks) >= 3 and overlap >= 0.85):
            score = jaccard + 0.1 * overlap
            if best is None or score > best[0]:
                best = (score, ov)
    return best[1] if best else None


def counts(owner: str) -> dict:
    con = connect()
    try:
        def n(table: str) -> int:
            return con.execute(f"SELECT COUNT(*) FROM {table} WHERE owner=?", (owner,)).fetchone()[0]
        return {"knowledge_bases": n("ws_kb"), "documents": n("ws_doc"), "assistants": n("ws_assistant"),
                "agents": n("ws_agent"), "workflows": n("ws_workflow"), "deployments": n("ws_deploy"),
                "evaluations": n("ws_eval"), "chunks": n("ws_chunk"), "overrides": n("ws_override")}
    finally:
        con.close()


def record_page_visit(
    visitor_hash: str,
    path: str,
    referrer_host: str = "",
    device: str = "desktop",
    country: str = "",
    is_bot: bool = False,
) -> dict[str, Any]:
    now_ts = int(time.time())
    day_utc = time.strftime("%Y-%m-%d", time.gmtime(now_ts))
    vid = _id("pv")
    clean_path = (path or "/")[:120]
    clean_ref = (referrer_host or "")[:80]
    clean_dev = device if device in ("desktop", "mobile", "tablet") else "desktop"
    clean_ctry = (country or "")[:8].upper()
    bot_flag = 1 if is_bot else 0
    con = connect()
    try:
        con.execute(
            "INSERT INTO ws_page_visit (id, ts, day_utc, visitor_hash, path, referrer_host, device, country, is_bot) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (vid, now_ts, day_utc, str(visitor_hash)[:32], clean_path, clean_ref, clean_dev, clean_ctry, bot_flag),
        )
        # Occasional pruning keeps SQLite compact without adding write churn on every hit.
        if vid.endswith("0"):
            con.execute("DELETE FROM ws_page_visit WHERE ts < ?", (now_ts - 60 * 86400,))
        con.commit()
    finally:
        con.close()
    return {"id": vid, "ts": now_ts, "day_utc": day_utc, "path": clean_path, "is_bot": bool(bot_flag)}


def get_traffic_summary(days: int = 14) -> dict[str, Any]:
    days = max(1, min(int(days or 14), 60))
    now_ts = int(time.time())
    cutoff_5m = now_ts - 300
    today_utc = time.strftime("%Y-%m-%d", time.gmtime(now_ts))
    cutoff_7d = time.strftime("%Y-%m-%d", time.gmtime(now_ts - 6 * 86400))
    day_list = [time.strftime("%Y-%m-%d", time.gmtime(now_ts - i * 86400)) for i in range(days - 1, -1, -1)]
    con = connect()
    try:
        live_visitors_5m = con.execute(
            "SELECT COUNT(DISTINCT visitor_hash) FROM ws_page_visit WHERE ts >= ? AND is_bot = 0", (cutoff_5m,)
        ).fetchone()[0]
        live_bots_5m = con.execute(
            "SELECT COUNT(*) FROM ws_page_visit WHERE ts >= ? AND is_bot = 1", (cutoff_5m,)
        ).fetchone()[0]
        today_row = con.execute(
            "SELECT COUNT(DISTINCT CASE WHEN is_bot=0 THEN visitor_hash END) AS v, "
            "SUM(CASE WHEN is_bot=0 THEN 1 ELSE 0 END) AS pv, "
            "SUM(CASE WHEN is_bot=1 THEN 1 ELSE 0 END) AS bots "
            "FROM ws_page_visit WHERE day_utc = ?",
            (today_utc,),
        ).fetchone()
        wk_row = con.execute(
            "SELECT COUNT(DISTINCT CASE WHEN is_bot=0 THEN visitor_hash END) AS v, "
            "SUM(CASE WHEN is_bot=0 THEN 1 ELSE 0 END) AS pv "
            "FROM ws_page_visit WHERE day_utc >= ?",
            (cutoff_7d,),
        ).fetchone()
        total_pv = con.execute("SELECT COUNT(*) FROM ws_page_visit WHERE is_bot = 0").fetchone()[0]

        by_day = {
            r["day_utc"]: {
                "visitors": int(r["v"] or 0),
                "pageviews": int(r["pv"] or 0),
                "bots": int(r["bots"] or 0),
            }
            for r in con.execute(
                "SELECT day_utc, "
                "COUNT(DISTINCT CASE WHEN is_bot=0 THEN visitor_hash END) AS v, "
                "SUM(CASE WHEN is_bot=0 THEN 1 ELSE 0 END) AS pv, "
                "SUM(CASE WHEN is_bot=1 THEN 1 ELSE 0 END) AS bots "
                "FROM ws_page_visit WHERE day_utc >= ? GROUP BY day_utc",
                (day_list[0],),
            ).fetchall()
        }
        daily_14d = [
            {
                "date": d,
                "label": d[5:],
                "visitors": by_day.get(d, {}).get("visitors", 0),
                "pageviews": by_day.get(d, {}).get("pageviews", 0),
                "bots": by_day.get(d, {}).get("bots", 0),
            }
            for d in day_list
        ]

        top_pages = [
            {"path": r["path"], "views": int(r["views"] or 0), "visitors": int(r["visitors"] or 0)}
            for r in con.execute(
                "SELECT path, COUNT(*) AS views, COUNT(DISTINCT visitor_hash) AS visitors "
                "FROM ws_page_visit WHERE is_bot = 0 AND day_utc >= ? "
                "GROUP BY path ORDER BY views DESC LIMIT 12",
                (day_list[0],),
            ).fetchall()
        ]
        top_referrers = [
            {"referrer": r["referrer_host"] or "Direct", "views": int(r["views"] or 0)}
            for r in con.execute(
                "SELECT referrer_host, COUNT(*) AS views "
                "FROM ws_page_visit WHERE is_bot = 0 AND day_utc >= ? "
                "GROUP BY referrer_host ORDER BY views DESC LIMIT 10",
                (day_list[0],),
            ).fetchall()
        ]
        top_countries = [
            {"country": r["country"] or "Unknown", "visitors": int(r["visitors"] or 0), "views": int(r["views"] or 0)}
            for r in con.execute(
                "SELECT country, COUNT(DISTINCT visitor_hash) AS visitors, COUNT(*) AS views "
                "FROM ws_page_visit WHERE is_bot = 0 AND day_utc >= ? "
                "GROUP BY country ORDER BY views DESC LIMIT 10",
                (day_list[0],),
            ).fetchall()
        ]
        recent_visits = [
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(r["ts"]))),
                "path": r["path"],
                "referrer_host": r["referrer_host"] or "Direct",
                "device": r["device"] or "desktop",
                "country": r["country"] or "—",
                "is_bot": bool(r["is_bot"]),
            }
            for r in con.execute(
                "SELECT ts, path, referrer_host, device, country, is_bot "
                "FROM ws_page_visit ORDER BY ts DESC LIMIT 40"
            ).fetchall()
        ]
        return {
            "live_visitors_5m": int(live_visitors_5m or 0),
            "live_bots_5m": int(live_bots_5m or 0),
            "today_visitors": int((today_row["v"] if today_row else 0) or 0),
            "today_pageviews": int((today_row["pv"] if today_row else 0) or 0),
            "today_bots": int((today_row["bots"] if today_row else 0) or 0),
            "visitors_7d": int((wk_row["v"] if wk_row else 0) or 0),
            "pageviews_7d": int((wk_row["pv"] if wk_row else 0) or 0),
            "pageviews_total": int(total_pv or 0),
            "daily_14d": daily_14d,
            "top_pages": top_pages,
            "top_referrers": top_referrers,
            "top_countries": top_countries,
            "recent_visits": recent_visits,
        }
    finally:
        con.close()
