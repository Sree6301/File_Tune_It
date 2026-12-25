import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager

import cache

DB_PATH = (
    os.environ.get("KAVERI_DB_PATH")
    or os.environ.get("KAVERI_DB")
    or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "kaveri.db")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  created_at TIMESTAMP,
  status TEXT,
  model_id TEXT,
  dataset_id TEXT,
  config JSON,
  gate1_result JSON,
  gate2_result JSON,
  gate3_result JSON,
  gate4_result JSON,
  gate5_result JSON,
  kaggle_ref TEXT,
  hf_repo_id TEXT,
  duration_sec INTEGER,
  failure JSON
);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  ts TIMESTAMP,
  level TEXT,
  tag TEXT,
  message TEXT
);

CREATE TABLE IF NOT EXISTS errors_seen (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  signature TEXT UNIQUE,
  count INTEGER,
  first_seen TIMESTAMP,
  last_seen TIMESTAMP,
  auto_fix TEXT,
  success BOOLEAN
);

CREATE TABLE IF NOT EXISTS artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  path TEXT,
  sha256 TEXT,
  size_bytes INTEGER,
  verified BOOLEAN
);

CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, id);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_errors_count ON errors_seen(count DESC);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);

CREATE TABLE IF NOT EXISTS agent_threads (
  id TEXT PRIMARY KEY,
  persona_id TEXT,
  title TEXT,
  created_at REAL,
  updated_at REAL
);

CREATE TABLE IF NOT EXISTS agent_messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  thread_id TEXT,
  role TEXT,
  content TEXT,
  meta TEXT,
  created_at REAL
);

CREATE TABLE IF NOT EXISTS agent_docs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT,
  content TEXT,
  created_at REAL
);

CREATE INDEX IF NOT EXISTS idx_agent_msgs_thread ON agent_messages(thread_id, id);
CREATE INDEX IF NOT EXISTS idx_agent_threads_updated ON agent_threads(updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_sessions (
  id TEXT PRIMARY KEY,
  thread_id TEXT,
  title TEXT,
  path TEXT,
  duration_sec INTEGER,
  size_bytes INTEGER,
  created_at REAL
);

CREATE INDEX IF NOT EXISTS idx_agent_sessions_created ON agent_sessions(created_at DESC);

CREATE TABLE IF NOT EXISTS agent_tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT,
  detail TEXT,
  status TEXT,
  source TEXT,
  created_at REAL,
  updated_at REAL,
  done_at REAL
);

CREATE TABLE IF NOT EXISTS agent_integrations (
  key TEXT PRIMARY KEY,
  name TEXT,
  emoji TEXT,
  blurb TEXT,
  connected BOOLEAN,
  updated_at REAL
);

-- Users & access log. MUST stay after every table they reference
-- (SQLite executes SCHEMA top-to-bottom: index-before-table = crash).
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT DEFAULT 'user',
  org TEXT DEFAULT '',
  source TEXT DEFAULT 'organic',
  created_at REAL,
  last_login REAL,
  phone TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_users_org ON users(org);
CREATE INDEX IF NOT EXISTS idx_users_source ON users(source);

CREATE TABLE IF NOT EXISTS access_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL,
  email TEXT,
  role TEXT,
  method TEXT,
  path TEXT,
  status INTEGER,
  ip TEXT,
  behind_proxy INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_access_log_ts ON access_log(ts DESC);

CREATE TABLE IF NOT EXISTS deployments (
  tracking_id TEXT PRIMARY KEY,
  data JSON,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  owner_email TEXT DEFAULT 'anonymous'
);

CREATE TABLE IF NOT EXISTS revoked_tokens (
  token_hash TEXT PRIMARY KEY,
  revoked_at REAL
);

CREATE TABLE IF NOT EXISTS forensic_session_audit (
  token_id TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  role TEXT NOT NULL,
  ip_address TEXT,
  user_agent TEXT,
  view_route TEXT,
  created_at REAL,
  expires_at REAL
);

CREATE INDEX IF NOT EXISTS idx_forensic_token ON forensic_session_audit(token_id);
CREATE INDEX IF NOT EXISTS idx_forensic_email ON forensic_session_audit(email);

CREATE TABLE IF NOT EXISTS v3_datasets (
  dataset_id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'awaiting_user_approval',
  approved INTEGER NOT NULL DEFAULT 0,
  approved_by TEXT DEFAULT '',
  approved_at TEXT DEFAULT '',
  meta_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_datasets_owner ON v3_datasets(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_experiment_batches (
  batch_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  owner_email TEXT NOT NULL,
  seed INTEGER,
  dataset_id TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'created',
  summary_json TEXT DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_batches_owner ON v3_experiment_batches(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_experiment_jobs (
  job_id TEXT PRIMARY KEY,
  batch_id TEXT NOT NULL,
  owner_email TEXT NOT NULL,
  model_id TEXT NOT NULL,
  revision TEXT DEFAULT '',
  custom_model_name TEXT DEFAULT '',
  developer_name TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'queued',
  artifact_dir TEXT DEFAULT '',
  metrics_json TEXT DEFAULT '{}',
  publish_approved INTEGER NOT NULL DEFAULT 0,
  publish_visibility TEXT NOT NULL DEFAULT 'private',
  published_url TEXT DEFAULT '',
  error_text TEXT DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_jobs_batch ON v3_experiment_jobs(batch_id, owner_email);

CREATE TABLE IF NOT EXISTS v3_projects (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  name TEXT NOT NULL,
  description TEXT DEFAULT '',
  task_type TEXT DEFAULT 'qa_assistant',
  base_model_id TEXT DEFAULT '',
  dataset_id TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_projects_owner ON v3_projects(owner_email, updated_at DESC);

CREATE TABLE IF NOT EXISTS v3_user_datasets (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  project_id TEXT DEFAULT '',
  name TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'upload',
  source_ref TEXT DEFAULT '',
  file_path TEXT DEFAULT '',
  cleaned_path TEXT DEFAULT '',
  row_count INTEGER NOT NULL DEFAULT 0,
  size_bytes INTEGER NOT NULL DEFAULT 0,
  pii_redacted INTEGER NOT NULL DEFAULT 0,
  duplicates_removed INTEGER NOT NULL DEFAULT 0,
  leakage_overlap INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'uploaded',
  report_json TEXT DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_user_datasets_owner ON v3_user_datasets(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_training_runs (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  project_id TEXT DEFAULT '',
  dataset_id TEXT DEFAULT '',
  base_model_id TEXT NOT NULL,
  output_model_name TEXT NOT NULL,
  preset TEXT NOT NULL DEFAULT 'balanced',
  config_json TEXT NOT NULL DEFAULT '{}',
  compute_target TEXT NOT NULL DEFAULT 'kaggle_t4',
  kaggle_kernel_ref TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'queued',
  progress INTEGER NOT NULL DEFAULT 0,
  error_message TEXT DEFAULT '',
  logs_json TEXT NOT NULL DEFAULT '[]',
  artifacts_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_training_runs_owner ON v3_training_runs(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_evaluations (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  project_id TEXT DEFAULT '',
  base_model_id TEXT NOT NULL,
  candidate_model_id TEXT DEFAULT '',
  prompt TEXT NOT NULL,
  expected_answer TEXT DEFAULT '',
  base_response TEXT DEFAULT '',
  candidate_response TEXT DEFAULT '',
  metrics_json TEXT NOT NULL DEFAULT '{}',
  hallucination_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  error_message TEXT DEFAULT '',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_evaluations_owner ON v3_evaluations(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_models (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  project_id TEXT DEFAULT '',
  run_id TEXT DEFAULT '',
  name TEXT NOT NULL,
  base_model_id TEXT NOT NULL,
  hf_repo_id TEXT DEFAULT '',
  artifact_dir TEXT DEFAULT '',
  model_card_md TEXT DEFAULT '',
  sha256_manifest_json TEXT NOT NULL DEFAULT '{}',
  published_url TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'ready',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_models_owner ON v3_models(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_notifications (
  id TEXT PRIMARY KEY,
  owner_email TEXT NOT NULL,
  level TEXT NOT NULL DEFAULT 'info',
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_notifications_owner ON v3_notifications(owner_email, created_at DESC);

CREATE TABLE IF NOT EXISTS v3_password_resets (
  id TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  token_hash TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  used INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v3_resets_email ON v3_password_resets(email, created_at DESC);

"""

_lock = threading.RLock()
_wal_initialized_paths: set[str] = set()


@contextmanager
def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with _lock:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            if DB_PATH not in _wal_initialized_paths:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                _wal_initialized_paths.add(DB_PATH)
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db():
    with get_db() as conn:
        conn.executescript(SCHEMA)
        # Idempotent column migration: add gate4_result, gate5_result, and owner_email across tenant tables
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        if "gate4_result" not in cols:
            conn.execute("ALTER TABLE runs ADD COLUMN gate4_result JSON")
        if "gate5_result" not in cols:
            conn.execute("ALTER TABLE runs ADD COLUMN gate5_result JSON")
        if "owner_email" not in cols:
            conn.execute("ALTER TABLE runs ADD COLUMN owner_email TEXT DEFAULT 'anonymous'")

        for tbl in ("deployments", "agent_threads", "agent_docs", "agent_sessions", "agent_tasks"):
            tcols = {row["name"] for row in conn.execute(f"PRAGMA table_info({tbl})")}
            if tcols and "owner_email" not in tcols:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN owner_email TEXT DEFAULT 'anonymous'")

        # Additive indexes for per-owner lookups (safe to re-run; no data is touched).
        for _idx, _tbl, _col in (("idx_runs_owner", "runs", "owner_email, created_at DESC"),
                                 ("idx_threads_owner", "agent_threads", "owner_email"),
                                 ("idx_docs_owner", "agent_docs", "owner_email"),
                                 ("idx_tasks_owner", "agent_tasks", "owner_email"),
                                 ("idx_deployments_owner", "deployments", "owner_email")):
            _have = {row["name"] for row in conn.execute(f"PRAGMA table_info({_tbl})")}
            if "owner_email" in _have:
                conn.execute(f"CREATE INDEX IF NOT EXISTS {_idx} ON {_tbl}({_col})")

        ucols = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if ucols and "phone" not in ucols:
            conn.execute("ALTER TABLE users ADD COLUMN phone TEXT DEFAULT ''")


def new_run_id():
    return f"run-{int(time.time())}-{uuid.uuid4().hex[:6]}"


def _row_to_dict(row):
    return {k: row[k] for k in row.keys()} if row is not None else None


def create_run(model_id, dataset_id, config, owner_email="anonymous"):
    rid = new_run_id()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO runs (id, created_at, status, model_id, dataset_id, config, owner_email) VALUES (?,?,?,?,?,?,?)",
            (rid, time.time(), "CREATED", model_id, dataset_id, json.dumps(config), owner_email or "anonymous"),
        )
    cache.invalidate("runs")
    return rid


def update_run(run_id, **fields):
    if not fields:
        return
    fields = dict(fields)
    # Security: column names are interpolated into SQL, so only real columns
    # of the runs table are accepted (values are always bound parameters).
    with get_db() as conn:
        _cols = {r[1] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
        bad = [k for k in fields if k not in _cols or k == "id"]
        if bad:
            raise ValueError("update_run: invalid column(s): {}".format(", ".join(map(str, bad))))
        set_clause = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [run_id]
        conn.execute(f"UPDATE runs SET {set_clause} WHERE id = ?", values)
    cache.invalidate("runs")


def get_run(run_id):
    def _load():
        with get_db() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_dict(row)
    return cache.get_or_set(f"runs:run:{run_id}", 3, _load)


def list_runs(limit=100, owner_email=None):
    def _load():
        with get_db() as conn:
            if owner_email:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE owner_email = ? ORDER BY created_at DESC LIMIT ?",
                    (owner_email, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_row_to_dict(r) for r in rows]
    cache_key = "runs:list:{}:{}".format(owner_email or "all", limit)
    return cache.get_or_set(cache_key, 3, _load)


def active_runs(exclude=None):
    with get_db() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM runs WHERE status IN ('CREATED','PREFLIGHT','TRAINING','VERIFYING','CANCEL_REQUESTED') AND id != ?",
            (exclude or "",),
        ).fetchone()
    return row["c"]


def list_active_runs(exclude=None):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM runs WHERE status IN ('CREATED','PREFLIGHT','TRAINING','VERIFYING','CANCEL_REQUESTED') AND id != ? ORDER BY created_at ASC",
            (exclude or "",),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def transition_run_status(run_id, allowed_from_states, new_status, **extra_fields):
    """
    Atomically transition a run's status ONLY if its current status is in allowed_from_states.
    Returns True if the atomic SQL UPDATE won the race (rowcount == 1), or False if another
    transition (e.g. DONE or CANCELLED) already committed.
    """
    if isinstance(allowed_from_states, (str, bytes)):
        allowed_tuple = (str(allowed_from_states),)
    else:
        allowed_tuple = tuple(str(s) for s in allowed_from_states)
    if not allowed_tuple:
        return False

    fields = {"status": new_status}
    fields.update(extra_fields)
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    placeholders = ", ".join("?" for _ in allowed_tuple)
    values = list(fields.values()) + [run_id] + list(allowed_tuple)
    sql = f"UPDATE runs SET {set_clause} WHERE id = ? AND status IN ({placeholders})"
    with get_db() as conn:
        cur = conn.execute(sql, values)
        changed = cur.rowcount == 1
    if changed:
        cache.invalidate("runs")
    return changed


def reconcile_orphaned_runs(active_in_memory_ids=None):
    """
    Reconcile runs stranded in CREATED, PREFLIGHT, TRAINING, VERIFYING, or CANCEL_REQUESTED
    after a process restart. Does not launch duplicate remote jobs; marks CANCEL_REQUESTED
    runs as CANCELLED and active orphaned runs without live in-process tasks as FAILED
    (ProcessRestartInterrupted) unless a remote kaggle_ref is still polling.
    """
    live_ids = set(active_in_memory_ids or ())
    reconciled = []
    for orphan in list_active_runs():
        oid = orphan.get("id")
        if not oid or oid in live_ids:
            continue
        cur_status = orphan.get("status")
        if cur_status == "CANCEL_REQUESTED":
            if transition_run_status(
                oid,
                ("CANCEL_REQUESTED",),
                "CANCELLED",
                failure=json.dumps({
                    "stage": "cancel",
                    "error_class": "UserCancelled",
                    "message": "Run cancellation finalized during service reconciliation.",
                    "auto_fix_applied": None,
                    "next_action": "Click Retry to restart this run",
                }),
            ):
                add_event(oid, "warn", "cancel", "Orphaned CANCEL_REQUESTED run finalized as CANCELLED")
                reconciled.append({"run_id": oid, "from": cur_status, "to": "CANCELLED"})
        elif not orphan.get("kaggle_ref"):
            if transition_run_status(
                oid,
                ("CREATED", "PREFLIGHT", "TRAINING", "VERIFYING"),
                "FAILED",
                failure=json.dumps({
                    "stage": "reconciliation",
                    "error_class": "ProcessRestartInterrupted",
                    "message": "Server restarted while run was in progress — click Retry to resume.",
                    "auto_fix_applied": None,
                    "next_action": "Click Retry to resume the job",
                }),
            ):
                add_event(oid, "warn", "reconcile", f"Orphaned {cur_status} run reconciled to FAILED after restart")
                reconciled.append({"run_id": oid, "from": cur_status, "to": "FAILED"})
    return reconciled


def add_event(run_id, level, tag, message):
    ts = time.time()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO events (run_id, ts, level, tag, message) VALUES (?,?,?,?,?)",
            (run_id, ts, level, tag, message),
        )
        eid = cur.lastrowid
    cache.invalidate("events")
    return {"id": eid, "run_id": run_id, "ts": ts, "level": level, "tag": tag, "message": message}


def list_events(run_id, limit=500):
    def _load():
        with get_db() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY id DESC LIMIT ?", (run_id, limit)
            ).fetchall()
        return list(reversed([_row_to_dict(r) for r in rows]))
    return cache.get_or_set(f"events:{run_id}:{limit}", 2, _load)


def upsert_error(signature, auto_fix=None, success=None):
    now = time.time()
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM errors_seen WHERE signature = ?", (signature,)
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO errors_seen (signature, count, first_seen, last_seen, auto_fix, success) VALUES (?,?,?,?,?,?)",
                (signature, 1, now, now, auto_fix, success),
            )
            count = 1
        else:
            count = row["count"] + 1
            conn.execute(
                "UPDATE errors_seen SET count = ?, last_seen = ?, auto_fix = COALESCE(?, auto_fix), success = COALESCE(?, success) WHERE signature = ?",
                (count, now, auto_fix, success, signature),
            )
    cache.invalidate("errors")
    return count


def list_errors():
    def _load():
        with get_db() as conn:
            rows = conn.execute("SELECT * FROM errors_seen ORDER BY count DESC").fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("errors:list", 10, _load)


def add_artifact(run_id, path, sha256, size_bytes, verified=False):
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO artifacts (run_id, path, sha256, size_bytes, verified) VALUES (?,?,?,?,?)",
            (run_id, path, sha256, size_bytes, verified),
        )
        aid = cur.lastrowid
    cache.invalidate("artifacts")
    return aid


def get_artifacts(run_id):
    def _load():
        with get_db() as conn:
            rows = conn.execute("SELECT * FROM artifacts WHERE run_id = ?", (run_id,)).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set(f"artifacts:{run_id}", 5, _load)


def mark_artifact_verified(run_id, path, verified=True):
    with get_db() as conn:
        conn.execute(
            "UPDATE artifacts SET verified = ? WHERE run_id = ? AND path = ?",
            (verified, run_id, path),
        )
    cache.invalidate("artifacts")


# ============ Deployment Tracking ============
def add_deployment(tracking_id, data_json, owner_email="anonymous"):
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO deployments (tracking_id, data, owner_email) VALUES (?,?,?)",
            (tracking_id, data_json, owner_email or "anonymous"),
        )


def get_deployment(tracking_id):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM deployments WHERE tracking_id = ?", (tracking_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def update_deployment(tracking_id, data_json):
    with get_db() as conn:
        conn.execute(
            "UPDATE deployments SET data = ? WHERE tracking_id = ?",
            (data_json, tracking_id),
        )


# ============ AI Employee (agent) storage ============
def create_thread(persona_id, title="New conversation", owner_email="anonymous"):
    tid = f"th-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    now = time.time()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO agent_threads (id, persona_id, title, created_at, updated_at, owner_email) VALUES (?,?,?,?,?,?)",
            (tid, persona_id, title, now, now, owner_email or "anonymous"),
        )
    cache.invalidate("threads")
    return tid


def touch_thread(thread_id, title=None):
    with get_db() as conn:
        if title:
            conn.execute("UPDATE agent_threads SET updated_at = ?, title = ? WHERE id = ?",
                         (time.time(), title, thread_id))
        else:
            conn.execute("UPDATE agent_threads SET updated_at = ? WHERE id = ?",
                         (time.time(), thread_id))
    cache.invalidate("threads")


def get_thread(thread_id):
    def _load():
        with get_db() as conn:
            row = conn.execute("SELECT * FROM agent_threads WHERE id = ?", (thread_id,)).fetchone()
        return _row_to_dict(row)
    return cache.get_or_set(f"threads:thread:{thread_id}", 5, _load)


def list_threads(limit=50, owner_email=None):
    def _load():
        with get_db() as conn:
            if owner_email:
                rows = conn.execute(
                    "SELECT * FROM agent_threads WHERE owner_email = ? ORDER BY updated_at DESC LIMIT ?",
                    (owner_email, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_threads ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("threads:list:{}:{}".format(owner_email or "all", limit), 5, _load)


def add_message(thread_id, role, content, meta=None):
    now = time.time()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO agent_messages (thread_id, role, content, meta, created_at) VALUES (?,?,?,?,?)",
            (thread_id, role, content, json.dumps(meta or {}), now),
        )
        mid = cur.lastrowid
    cache.invalidate("messages")
    return mid


def list_messages(thread_id, limit=200):
    def _load():
        with get_db() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_messages WHERE thread_id = ? ORDER BY id ASC LIMIT ?",
                (thread_id, limit),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set(f"messages:{thread_id}:{limit}", 5, _load)


def add_doc(title, content, owner_email="anonymous"):
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO agent_docs (title, content, created_at, owner_email) VALUES (?,?,?,?)",
            (title, content, time.time(), owner_email or "anonymous"),
        )
        did = cur.lastrowid
    cache.invalidate("docs")
    return did


def get_doc(doc_id):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM agent_docs WHERE id = ?", (doc_id,)).fetchone()
    return _row_to_dict(row)


def list_docs(limit=200, owner_email=None):
    def _load():
        with get_db() as conn:
            if owner_email:
                rows = conn.execute(
                    "SELECT * FROM agent_docs WHERE owner_email = ? ORDER BY id DESC LIMIT ?",
                    (owner_email, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM agent_docs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("docs:list:{}:{}".format(owner_email or "all", limit), 10, _load)


def delete_doc(doc_id):
    with get_db() as conn:
        conn.execute("DELETE FROM agent_docs WHERE id = ?", (doc_id,))
    cache.invalidate("docs")


def add_session(session_id, thread_id, title, path, duration_sec, size_bytes, owner_email="anonymous"):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO agent_sessions (id, thread_id, title, path, duration_sec, size_bytes, created_at, owner_email) VALUES (?,?,?,?,?,?,?,?)",
            (session_id, thread_id, title, path, duration_sec, size_bytes, time.time(), owner_email or "anonymous"),
        )
    cache.invalidate("sessions")


def list_sessions(limit=50, owner_email=None):
    def _load():
        with get_db() as conn:
            if owner_email:
                rows = conn.execute(
                    "SELECT id, thread_id, title, duration_sec, size_bytes, created_at, owner_email FROM agent_sessions WHERE owner_email = ? ORDER BY created_at DESC LIMIT ?",
                    (owner_email, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, thread_id, title, duration_sec, size_bytes, created_at, owner_email FROM agent_sessions ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("sessions:list:{}:{}".format(owner_email or "all", limit), 10, _load)


def get_session(session_id):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM agent_sessions WHERE id = ?", (session_id,)).fetchone()
    return _row_to_dict(row)


# ------------------------------------------------------ task engine (agent) --
TASK_STATUSES = ("pending", "active", "done")


def add_task(title, detail="", status="pending", source="chat", owner_email="anonymous"):
    now = time.time()
    done_at = now if status == "done" else None
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO agent_tasks (title, detail, status, source, created_at, updated_at, done_at, owner_email) VALUES (?,?,?,?,?,?,?,?)",
            (title, detail, status if status in TASK_STATUSES else "pending", source, now, now, done_at, owner_email or "anonymous"),
        )
        tid = cur.lastrowid
    cache.invalidate("tasks")
    return tid


def list_tasks(limit=200, owner_email=None):
    def _load():
        with get_db() as conn:
            if owner_email:
                rows = conn.execute(
                    "SELECT * FROM agent_tasks WHERE owner_email = ? ORDER BY (status = 'done') ASC, created_at ASC LIMIT ?",
                    (owner_email, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_tasks ORDER BY (status = 'done') ASC, created_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("tasks:list:{}:{}".format(owner_email or "all", limit), 5, _load)


def get_task(task_id):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_dict(row)


def update_task(task_id, **fields):
    sets, vals = [], []
    for k in ("title", "detail", "status"):
        if fields.get(k) is not None:
            if k == "status" and fields[k] not in TASK_STATUSES:
                continue
            sets.append(f"{k} = ?")
            vals.append(fields[k])
    if not sets:
        return False
    now = time.time()
    sets.append("updated_at = ?")
    vals.append(now)
    if fields.get("status") == "done":
        sets.append("done_at = ?")
        vals.append(now)
    elif fields.get("status") in ("pending", "active"):
        sets.append("done_at = ?")
        vals.append(None)
    vals.append(task_id)
    set_clause = ", ".join(sets)
    query = f"UPDATE agent_tasks SET {set_clause} WHERE id = ?"
    with get_db() as conn:
        cur = conn.execute(query, vals)
    cache.invalidate("tasks")
    return cur.rowcount > 0


def delete_task(task_id):
    with get_db() as conn:
        conn.execute("DELETE FROM agent_tasks WHERE id = ?", (task_id,))
    cache.invalidate("tasks")


# --------------------------------------------------- tool integrations (agent) --
def upsert_integration(key, name, connected=False, emoji="", blurb=""):
    """Insert a tool; refresh name/emoji/blurb on conflict without resetting `connected`."""
    with get_db() as conn:
        conn.execute(
            "INSERT INTO agent_integrations (key, name, emoji, blurb, connected, updated_at) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET name = excluded.name, emoji = excluded.emoji, blurb = excluded.blurb",
            (key, name, emoji, blurb, 1 if connected else 0, time.time()),
        )
    cache.invalidate("integrations")


def list_integrations():
    def _load():
        with get_db() as conn:
            rows = conn.execute("SELECT * FROM agent_integrations ORDER BY name").fetchall()
        return [_row_to_dict(r) for r in rows]
    return cache.get_or_set("integrations:list", 30, _load)


def get_integration(key):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM agent_integrations WHERE key = ?", (key,)).fetchone()
    return _row_to_dict(row)


def set_integration(key, connected):
    with get_db() as conn:
        cur = conn.execute(
            "UPDATE agent_integrations SET connected = ?, updated_at = ? WHERE key = ?",
            (1 if connected else 0, time.time(), key),
        )
    cache.invalidate("integrations")
    return cur.rowcount > 0


# ============ Users & access log (auth layer) ============
# Passwords are stored only as PBKDF2 hashes (see auth.hash_password);
# db.py stays hash-algorithm-agnostic on purpose (no auth import cycle).
def create_user(email, password_hash, org="", source="organic", role="user", phone=""):
    now = time.time()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, org, source, created_at, last_login, phone) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (email, password_hash, role, org, source, now, None, phone or ""),
        )
    cache.invalidate("users")


def set_user_role(email, role):
    with get_db() as conn:
        conn.execute("UPDATE users SET role = ? WHERE email = ?", (role, email))
    cache.invalidate("users")


def get_user(email):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    return _row_to_dict(row)


def touch_login(email):
    with get_db() as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE email = ?", (time.time(), email))


def count_users(source=None):
    with get_db() as conn:
        if source:
            row = conn.execute("SELECT COUNT(*) AS n FROM users WHERE source = ?", (source,)).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
    return row["n"] if row else 0


def list_users(limit=200):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, email, role, org, source, created_at, last_login "
            "FROM users ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def delete_users_by_source(source):
    """Used by load-test cleanup: removes synthetic accounts, keeps real ones."""
    with get_db() as conn:
        cur = conn.execute("DELETE FROM users WHERE source = ?", (source,))
    cache.invalidate("users")
    return cur.rowcount


def delete_user(email):
    """Delete a single user account by email and cascade-delete all associated personal data."""
    with get_db() as conn:
        # Cascade delete user runs, events, and artifacts
        run_rows = conn.execute("SELECT id FROM runs WHERE owner_email = ?", (email,)).fetchall()
        for r in run_rows:
            conn.execute("DELETE FROM events WHERE run_id = ?", (r["id"],))
            conn.execute("DELETE FROM artifacts WHERE run_id = ?", (r["id"],))
        conn.execute("DELETE FROM runs WHERE owner_email = ?", (email,))

        # Cascade delete user threads and messages
        th_rows = conn.execute("SELECT id FROM agent_threads WHERE owner_email = ?", (email,)).fetchall()
        for t in th_rows:
            conn.execute("DELETE FROM agent_messages WHERE thread_id = ?", (t["id"],))
        conn.execute("DELETE FROM agent_threads WHERE owner_email = ?", (email,))

        # Cascade delete docs, sessions, tasks, deployments, and access logs
        conn.execute("DELETE FROM agent_docs WHERE owner_email = ?", (email,))
        conn.execute("DELETE FROM agent_sessions WHERE owner_email = ?", (email,))
        conn.execute("DELETE FROM agent_tasks WHERE owner_email = ?", (email,))
        tcols = {row["name"] for row in conn.execute("PRAGMA table_info(deployments)")}
        if "owner_email" in tcols:
            conn.execute("DELETE FROM deployments WHERE owner_email = ?", (email,))
        conn.execute("DELETE FROM access_log WHERE email = ?", (email,))

        cur = conn.execute("DELETE FROM users WHERE email = ?", (email,))
    for prefix in ("users", "runs", "threads", "messages", "docs", "sessions", "tasks"):
        cache.invalidate(prefix)
    return cur.rowcount > 0


def log_access(email, role, method, path, status, ip="", behind_proxy=False):
    """Traffic audit trail. Never raises — logging must not break requests."""
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO access_log (ts, email, role, method, path, status, ip, behind_proxy) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), email, role, method, path, status, ip, 1 if behind_proxy else 0),
            )
    except Exception:
        pass


def count_access(since_ts=0):
    with get_db() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM access_log WHERE ts >= ?", (since_ts,)).fetchone()
    return row["n"] if row else 0


# ============ Token Revocation Store ============
def revoke_token(token_hash: str):
    """Record a session token hash as revoked."""
    if not token_hash:
        return
    try:
        with get_db() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS revoked_tokens (token_hash TEXT PRIMARY KEY, revoked_at REAL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO revoked_tokens (token_hash, revoked_at) VALUES (?, ?)",
                (token_hash, time.time()),
            )
            # Prune old expired revocation records (> 7 days)
            conn.execute("DELETE FROM revoked_tokens WHERE revoked_at < ?", (time.time() - 604800,))
    except Exception:
        pass


def is_token_revoked(token_hash: str) -> bool:
    """Check if a session token hash has been explicitly revoked."""
    if not token_hash:
        return False
    try:
        with get_db() as conn:
            row = conn.execute(
                "SELECT token_hash FROM revoked_tokens WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            return row is not None
    except Exception:
        return False


# ============ Forensic Watermark Audit Store ============
def get_forensic_fernet():
    import base64
    import hashlib
    import os

    from cryptography.fernet import Fernet
    key_material = os.environ.get("KAVERI_ADMIN_TOKEN", "kaveri-forensic-secret-key-32-chars!")
    key = base64.urlsafe_b64encode(hashlib.sha256(key_material.encode()).digest())
    return Fernet(key)


def encrypt_forensic_payload(email: str, ip: str, timestamp: float, token_id: str) -> str:
    """Encrypt sensitive attribution data with AES-GCM/Fernet using server master key."""
    try:
        f = get_forensic_fernet()
        raw = f"{email}|{ip}|{int(timestamp)}|{token_id}"
        return f.encrypt(raw.encode()).decode()
    except Exception:
        return ""


def decrypt_forensic_payload(cipher_text: str) -> dict | None:
    """Decrypt encrypted forensic cipher back into email, IP, and timestamp."""
    if not cipher_text:
        return None
    try:
        f = get_forensic_fernet()
        dec = f.decrypt(cipher_text.strip().encode()).decode()
        parts = dec.split("|")
        if len(parts) >= 4:
            return {
                "email": parts[0],
                "ip_address": parts[1],
                "created_at": float(parts[2]),
                "token_id": parts[3],
                "decrypted_via": "AES_MASTER_KEY"
            }
    except Exception:
        pass
    return None


def issue_forensic_token(email: str, role: str, ip: str = "", user_agent: str = "", route: str = "") -> dict:
    """Issue a high-entropy short-lived forensic viewing token tied to session & IP."""
    import secrets
    import time
    token_id = "KVR-WT-" + secrets.token_hex(4).upper() + "-" + secrets.token_hex(4).upper()
    now = time.time()
    expires_at = now + (4 * 3600) # 4 hours TTL
    encrypted_cipher = encrypt_forensic_payload(email or "anonymous", ip or "127.0.0.1", now, token_id)
    short_cipher = "KVRE-" + token_id.replace("KVR-WT-", "")
    
    record = {
        "token_id": token_id,
        "short_cipher": short_cipher,
        "encrypted_cipher": encrypted_cipher,
        "email": email or "anonymous",
        "role": role or "user",
        "ip_address": ip or "127.0.0.1",
        "user_agent": (user_agent or "")[:250],
        "view_route": route or "/app/dashboard.html",
        "created_at": now,
        "expires_at": expires_at
    }
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO forensic_session_audit (token_id, email, role, ip_address, user_agent, view_route, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (record["token_id"], record["email"], record["role"], record["ip_address"], record["user_agent"], record["view_route"], record["created_at"], record["expires_at"])
            )
    except Exception:
        pass
    return record


def lookup_forensic_token(token_id: str) -> dict | None:
    """Retrieve full audit record for a given forensic token or decrypted cipher."""
    if not token_id:
        return None
    tid = token_id.strip()
    
    # 1. If user supplied an encrypted Fernet cipher string, decrypt it directly
    if tid.startswith("gAAAAA"):
        dec = decrypt_forensic_payload(tid)
        if dec:
            # Also fetch full audit record from DB if present
            db_rec = lookup_forensic_token(dec["token_id"])
            if db_rec:
                db_rec.update(dec)
                return db_rec
            return dec

    # 2. Normalize KVRE- prefix to KVR-WT-
    if tid.upper().startswith("KVRE-"):
        tid = "KVR-WT-" + tid.upper().replace("KVRE-", "")
    else:
        tid = tid.upper()

    try:
        with get_db() as conn:
            row = conn.execute(
                "SELECT token_id, email, role, ip_address, user_agent, view_route, created_at, expires_at "
                "FROM forensic_session_audit WHERE token_id = ?",
                (tid,)
            ).fetchone()
            if row:
                res = dict(row)
                res["short_cipher"] = "KVRE-" + res["token_id"].replace("KVR-WT-", "")
                return res
    except Exception:
        pass
    return None


def list_forensic_tokens(limit: int = 50) -> list:
    """List recent forensic watermark sessions."""
    try:
        with get_db() as conn:
            rows = conn.execute(
                "SELECT token_id, email, role, ip_address, view_route, created_at "
                "FROM forensic_session_audit ORDER BY created_at DESC LIMIT ?",
                (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


