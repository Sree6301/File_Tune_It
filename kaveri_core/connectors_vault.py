"""Per-user encrypted connector vault.

Each signed-in user stores their own Hugging Face / Kaggle / OpenRouter / Gmail credentials
here instead of everyone sharing the server-wide .env. Secrets are encrypted at rest with
Fernet (AES-128-CBC + HMAC) and cryptographically bound to (email, provider), so a ciphertext
copied onto another user's row will not decrypt.

Key management:
  * KAVERI_VAULT_KEY (a Fernet key) is used when set. Generate one with:
        python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
  * Otherwise a random key is created once and kept in storage/.vault_key (local dev).
  * Losing the key means stored connector secrets cannot be decrypted; users reconnect.

The vault never returns secrets from list_for(); only get_secret() does, for server-side use.
Cookie fallback for stateless serverless containers stores encrypted blobs in HttpOnly cookies
bound cryptographically to (email, provider) using the same Fernet key.
"""
import contextlib
import contextvars
import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any

import server_store

log = logging.getLogger("kaveri.vault")

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
COOKIE_NAMES: dict[str, str] = {
    "huggingface": "kaveri_v4_vhf",
    "kaggle": "kaveri_v4_vkg",
    "supabase_session": "kaveri_v4_sb",
}
_VISIBLE_PROVIDERS: tuple[str, ...] = ("huggingface", "kaggle")
_REQUEST_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("kaveri_v4_vault_ctx", default=None)


def set_request_cookies(cookies: dict[str, str] | None) -> contextvars.Token[dict[str, Any] | None]:
    """Bind incoming request cookies for stateless serverless vault fallback."""
    return _REQUEST_CTX.set({"cookies": dict(cookies or {}), "cleared": set()})


def reset_request_cookies(token: contextvars.Token[dict[str, Any] | None]) -> None:
    _REQUEST_CTX.reset(token)


class VaultUnavailable(RuntimeError):
    """The vault cannot be used (missing library or invalid key). Never falls back to plaintext."""


def _db_path() -> str:
    return os.environ.get("KAVERI_CONNECTORS_DB", "").strip() or os.path.join(BACKEND_DIR, "storage", "connectors.db")


def _key_file_path() -> str:
    return os.path.join(os.path.dirname(_db_path()), ".vault_key")


def _db_has_stored_credentials() -> bool:
    """True when the connector DB already holds at least one encrypted credential."""
    path = _db_path()
    if not os.path.isfile(path):
        return False
    try:
        with sqlite3.connect(path) as conn:
            return conn.execute("SELECT 1 FROM user_connectors LIMIT 1").fetchone() is not None
    except sqlite3.Error:
        return False


def _load_or_create_key_file() -> str:
    path = _key_file_path()
    # A missing key while ciphertext exists means every stored credential is already
    # unreadable. Minting a new key would silently orphan them (which is exactly what
    # happens when serverless /tmp is recycled), so fail closed and say how to recover.
    if not os.path.exists(path) and _db_has_stored_credentials():
        raise VaultUnavailable(
            "Vault key is missing but stored credentials exist. Set KAVERI_VAULT_KEY "
            "or restore storage/.vault_key; generating a new key would orphan them."
        )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        from cryptography.fernet import Fernet
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(Fernet.generate_key())
    except FileExistsError:
        pass
    with open(path, "rb") as fh:
        return fh.read().decode().strip()


def _fernet():
    try:
        from cryptography.fernet import Fernet
    except ImportError as exc:
        raise VaultUnavailable("Install the 'cryptography' package to enable the connector vault.") from exc
    key = os.environ.get("KAVERI_VAULT_KEY", "").strip() or _load_or_create_key_file()
    try:
        return Fernet(key.encode())
    except Exception as exc:
        raise VaultUnavailable("KAVERI_VAULT_KEY is not a valid Fernet key.") from exc


@contextlib.contextmanager
def _connect():
    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS user_connectors ("
            " email TEXT NOT NULL,"
            " provider TEXT NOT NULL,"
            " secret_blob BLOB NOT NULL,"
            " meta TEXT NOT NULL DEFAULT '{}',"
            " hint TEXT NOT NULL DEFAULT '',"
            " status TEXT NOT NULL DEFAULT 'unverified',"
            " detail TEXT NOT NULL DEFAULT '',"
            " created_at REAL NOT NULL,"
            " updated_at REAL NOT NULL,"
            " last_verified_at REAL,"
            " PRIMARY KEY (email, provider))"
        )
        with conn:
            yield conn
    finally:
        conn.close()


def _norm(email: str) -> str:
    return (email or "").strip().lower()


def _encrypt(email: str, provider: str, secret: dict[str, str]) -> bytes:
    payload = json.dumps({"e": email, "p": provider, "s": secret}, separators=(",", ":")).encode()
    return _fernet().encrypt(payload)


def _decrypt(email: str, provider: str, blob: bytes) -> dict[str, str] | None:
    from cryptography.fernet import InvalidToken
    try:
        data = json.loads(_fernet().decrypt(bytes(blob)))
    except (InvalidToken, ValueError):
        return None
    if data.get("e") != email or data.get("p") != provider:
        return None
    secret = data.get("s")
    return secret if isinstance(secret, dict) else None


def seal(data: dict[str, Any]) -> str:
    """Encrypt a short-lived message to this server, such as the ticket of a training run."""
    return _fernet().encrypt(json.dumps(data, separators=(",", ":")).encode()).decode("ascii")


def unseal(text: str, max_age: int) -> dict[str, Any] | None:
    from cryptography.fernet import InvalidToken
    try:
        data = json.loads(_fernet().decrypt(text.encode("ascii"), ttl=max_age))
    except (InvalidToken, ValueError):
        return None
    return data if isinstance(data, dict) else None


def encrypt_cookie_record(email: str, provider: str, secret: dict[str, str], meta: dict[str, Any],
                          hint: str, status: str, detail: str = "") -> str:
    """Encrypt one user's provider secret + metadata into an HttpOnly cookie payload."""
    email_n = _norm(email)
    payload = json.dumps(
        {
            "e": email_n,
            "p": provider,
            "s": secret,
            "m": meta,
            "h": hint,
            "st": status,
            "d": detail,
            "t": time.time(),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return _fernet().encrypt(payload).decode("ascii")


def read_cookie_payload(raw: str) -> dict[str, Any] | None:
    """Decrypt one of our own cookies without knowing whose it is. None if it is not ours."""
    try:
        data = json.loads(_fernet().decrypt(str(raw or "").encode("ascii")))
    except Exception:  # wrong key, tampered or truncated: all mean "no session"
        return None
    return data if isinstance(data, dict) else None


def _decrypt_cookie_record(email: str, provider: str) -> dict[str, Any] | None:
    ctx = _REQUEST_CTX.get()
    if not ctx:
        return None
    email_n = _norm(email)
    if (email_n, provider) in (ctx.get("cleared") or set()):
        return None
    cname = COOKIE_NAMES.get(provider)
    if not cname:
        return None
    raw = (ctx.get("cookies") or {}).get(cname, "")
    if not raw:
        return None
    try:
        from cryptography.fernet import InvalidToken
        data = json.loads(_fernet().decrypt(raw.encode("ascii")))
    except (InvalidToken, ValueError, VaultUnavailable):
        return None
    except Exception:
        return None
    if data.get("e") != email_n or data.get("p") != provider:
        return None
    if not isinstance(data.get("s"), dict):
        return None
    return data


def get_cookie_secret(email: str, provider: str) -> dict[str, str] | None:
    """Decrypt and return cookie-backed secret payload bound to (email, provider), or None."""
    rec = _decrypt_cookie_record(email, provider)
    return rec["s"] if rec else None


def save(email: str, provider: str, secret: dict[str, str], meta: dict[str, Any],
         hint: str, status: str, detail: str = "") -> None:
    email = _norm(email)
    ctx = _REQUEST_CTX.get()
    if ctx and isinstance(ctx.get("cleared"), set):
        ctx["cleared"].discard((email, provider))
    blob = _encrypt(email, provider, secret)  # raises VaultUnavailable before anything is written
    now = time.time()
    verified_at = now if status == "verified" else None
    with _connect() as conn:
        conn.execute(
            "INSERT INTO user_connectors "
            "(email, provider, secret_blob, meta, hint, status, detail, created_at, updated_at, last_verified_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(email, provider) DO UPDATE SET "
            " secret_blob=excluded.secret_blob, meta=excluded.meta, hint=excluded.hint,"
            " status=excluded.status, detail=excluded.detail, updated_at=excluded.updated_at,"
            " last_verified_at=excluded.last_verified_at",
            (email, provider, blob, json.dumps(meta), hint, status, detail, now, now, verified_at),
        )


    if server_store.durable():
        server_store.put(_REMOTE_KIND, _remote_id(email, provider), email, {
            "provider": provider, "blob": blob.decode("ascii"), "meta": meta, "hint": hint, "status": status, "detail": detail})


# Keys a user connected, still encrypted, are also kept in Supabase: a free server loses its disk at each restart.
_REMOTE_KIND = "connector"
_restored: set[tuple[str, str]] = set()
_restore_lock = threading.Lock()


def _remote_id(email: str, provider: str) -> str:
    return f"{server_store.owner_id(email)}:{provider}"


def _restore(email: str) -> None:
    """Bring this user's saved keys back once after a restart."""
    mark = (_db_path(), email)
    if not email or mark in _restored or not server_store.durable():
        return
    with _restore_lock:
        if mark in _restored:
            return
        try:
            rows = server_store.list_owned(_REMOTE_KIND, email)
        except server_store.StoreError as exc:
            log.warning("saved keys were not restored: %s", exc)  # tried again on the next request
            return
        now = time.time()
        with _connect() as conn:
            for r in rows:
                conn.execute(
                    "INSERT OR IGNORE INTO user_connectors "
                    "(email, provider, secret_blob, meta, hint, status, detail, created_at, updated_at, last_verified_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (email, r["provider"], r["blob"].encode("ascii"), json.dumps(r.get("meta") or {}), r.get("hint") or "",
                     r.get("status") or "verified", r.get("detail") or "", now, now, now),
                )
        _restored.add(mark)


def update_status(email: str, provider: str, status: str, detail: str = "") -> bool:
    email = _norm(email)
    now = time.time()
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE user_connectors SET status=?, detail=?, updated_at=?, "
            "last_verified_at=CASE WHEN ?='verified' THEN ? ELSE last_verified_at END "
            "WHERE email=? AND provider=?",
            (status, detail, now, status, now, email, provider),
        )
        return cur.rowcount > 0


def get_secret(email: str, provider: str) -> dict[str, str] | None:
    """Decrypted credentials for server-side use only. None if absent or undecryptable."""
    email = _norm(email)
    _restore(email)
    with _connect() as conn:
        row = conn.execute(
            "SELECT secret_blob FROM user_connectors WHERE email=? AND provider=?", (email, provider)
        ).fetchone()
    if row is not None:
        sec = _decrypt(email, provider, row["secret_blob"])
        if sec is not None:
            return sec
    rec = _decrypt_cookie_record(email, provider)
    return rec["s"] if rec else None


def list_for(email: str) -> list[dict[str, Any]]:
    """Connector rows for one user. Never includes the secret."""
    email = _norm(email)
    _restore(email)
    with _connect() as conn:
        rows = conn.execute(
            "SELECT provider, meta, hint, status, detail, updated_at, last_verified_at "
            "FROM user_connectors WHERE email=? ORDER BY provider", (email,)
        ).fetchall()
    by_prov: dict[str, dict[str, Any]] = {}
    for r in rows:
        try:
            meta = json.loads(r["meta"])
        except ValueError:
            meta = {}
        by_prov[r["provider"]] = {
            "provider": r["provider"], "meta": meta, "hint": r["hint"], "status": r["status"],
            "detail": r["detail"], "updated_at": r["updated_at"], "last_verified_at": r["last_verified_at"],
        }
    for prov in _VISIBLE_PROVIDERS:
        if prov in by_prov:
            continue
        rec = _decrypt_cookie_record(email, prov)
        if rec:
            ts = rec.get("t") or time.time()
            st = str(rec.get("st") or "verified")
            by_prov[prov] = {
                "provider": prov,
                "meta": rec.get("m") if isinstance(rec.get("m"), dict) else {},
                "hint": str(rec.get("h") or ""),
                "status": st,
                "detail": str(rec.get("d") or ""),
                "updated_at": ts,
                "last_verified_at": ts if st == "verified" else None,
            }
    return [by_prov[p] for p in sorted(by_prov)]


def delete(email: str, provider: str) -> bool:
    email = _norm(email)
    if server_store.durable():  # first, so that a failure leaves the key visible instead of coming back later
        server_store.delete(_REMOTE_KIND, _remote_id(email, provider))
    ctx = _REQUEST_CTX.get()
    if ctx and isinstance(ctx.get("cleared"), set):
        ctx["cleared"].add((email, provider))
    with _connect() as conn:
        cur = conn.execute("DELETE FROM user_connectors WHERE email=? AND provider=?", (email, provider))
        return cur.rowcount > 0 or bool(COOKIE_NAMES.get(provider))


def delete_all_for(email: str) -> int:
    """Remove every connector a user stored (call when an account is deleted)."""
    email = _norm(email)
    if server_store.durable():
        server_store.delete_owned(email)
    ctx = _REQUEST_CTX.get()
    if ctx and isinstance(ctx.get("cleared"), set):
        for prov in COOKIE_NAMES:
            ctx["cleared"].add((email, prov))
    with _connect() as conn:
        cur = conn.execute("DELETE FROM user_connectors WHERE email=?", (email,))
        return cur.rowcount
