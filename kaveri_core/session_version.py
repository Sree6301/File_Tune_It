"""Per-user session version. Every issued session carries the user's version ("sv");
bumping the version (password reset, "log out everywhere") invalidates all older sessions at once.
Table is created lazily so db.py is untouched. Short in-process cache; bump updates it immediately."""
import threading
import time

import server_store

_TTL = 3.0
_cache: dict[str, tuple[int, float]] = {}
_lock = threading.Lock()


def _ensure(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS session_versions (email TEXT PRIMARY KEY, v INTEGER NOT NULL DEFAULT 0)")


def current(get_db, email, now=None):
    now = time.time() if now is None else now
    email = (email or "").strip().lower()
    with _lock:
        hit = _cache.get(email)
        if hit and now - hit[1] < _TTL:
            return hit[0]
    with get_db() as conn:
        _ensure(conn)
        row = conn.execute("SELECT v FROM session_versions WHERE email=?", (email,)).fetchone()
    v = int(row[0]) if row else 0
    with _lock:
        _cache[email] = (v, now)
    return v


def bump(get_db, email, now=None):
    now = time.time() if now is None else now
    email = (email or "").strip().lower()
    with get_db() as conn:
        _ensure(conn)
        conn.execute("INSERT INTO session_versions (email, v) VALUES (?, 1) "
                     "ON CONFLICT(email) DO UPDATE SET v = v + 1", (email,))
        v = int(conn.execute("SELECT v FROM session_versions WHERE email=?", (email,)).fetchone()[0])
    with _lock:
        _cache[email] = (v, now)
    return v


# What ended a session is also kept in Supabase: a free server forgets its disk at every restart,
# and a session that was ended must not work again afterwards.
_KIND = "sessions"
_KEEP_SEC = 8 * 24 * 3600  # a little longer than a session can last
_RECORD_TTL = 60.0
_records: dict[str, tuple[float, dict]] = {}


def _record(email):
    """{"moment": sessions issued before this are over, "tokens": {hash of a signed-out session: when}}"""
    if not server_store.durable():
        return {}
    with _lock:
        hit = _records.get(email)
    if hit and time.monotonic() - hit[0] < _RECORD_TTL:
        return hit[1]
    record = server_store.get(_KIND, server_store.owner_id(email)) or {}
    _remember(email, record)
    return record


def _remember(email, record):
    with _lock:
        if len(_records) > 5000:
            _records.clear()
        _records[email] = (time.monotonic(), record)


def _store(email, record):
    server_store.put(_KIND, server_store.owner_id(email), email, record)
    _remember(email, record)


def end_sessions_before(get_db, email, moment):
    """Reject every session of this account that was issued before ``moment`` (unix seconds)."""
    email = (email or "").strip().lower()
    with get_db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS session_cutoffs (email TEXT PRIMARY KEY, moment INTEGER NOT NULL)")
        conn.execute("INSERT INTO session_cutoffs (email, moment) VALUES (?, ?) "
                     "ON CONFLICT(email) DO UPDATE SET moment = excluded.moment", (email, int(moment)))
    if server_store.durable():
        _store(email, {"moment": int(moment), "tokens": {}})


def end_one(email, token_hash):
    """Remember that this one session was signed out."""
    email = (email or "").strip().lower()
    if not server_store.durable():
        return
    record, now = _record(email), time.time()
    tokens = {h: t for h, t in (record.get("tokens") or {}).items() if now - t < _KEEP_SEC}
    _store(email, {"moment": record.get("moment") or 0, "tokens": {**tokens, token_hash: int(now)}})


def ended(get_db, email, issued_at, token_hash=""):
    email = (email or "").strip().lower()
    with get_db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS session_cutoffs (email TEXT PRIMARY KEY, moment INTEGER NOT NULL)")
        row = conn.execute("SELECT moment FROM session_cutoffs WHERE email=?", (email,)).fetchone()
    record = _record(email)
    moment = max(int(row[0]) if row else 0, int(record.get("moment") or 0))
    return int(issued_at or 0) < moment or token_hash in (record.get("tokens") or {})


def clear_cache():
    with _lock:
        _cache.clear()
        _records.clear()
