"""Cache-aside (lazy population) layer for KaveriAI's hot read paths.

Backends, in order of preference:
1. Redis   -- used automatically when REDIS_URL is set (e.g. redis://127.0.0.1:6379/0)
              and the redis package is importable. Shared across processes, so
              invalidation works across workers/restarts.
2. Memory  -- process-local TTL cache with LRU eviction. Zero-dependency default.

Design rules (kept deliberately simple and safe):
- Reads: get_or_set(key, ttl, loader) -> cache hit skips the loader entirely.
- Writes: invalidate(namespace) bumps a per-namespace generation counter, which
  logically drops every key in that namespace in O(1) (no key scanning needed).
- Every cache operation is wrapped so a broken/slow Redis can NEVER break a
  request: on any error we count it and fall through to the loader (DB read).
- Short TTLs are a safety net: even if a writer path forgets to invalidate,
  stale data self-heals within seconds.

Keys are namespaced by their first token, e.g. "runs:list:100" -> namespace "runs".
Values are JSON-serializable (db layer already returns plain dicts).
"""
import json
import os
import threading
import time
from collections import OrderedDict

MISS = object()  # sentinel: distinguishes "cached None" from "not cached"

# --- tuning -----------------------------------------------------------------
DEFAULT_TTL = 10          # seconds, used when a caller passes ttl=None
MAX_MEMORY_ENTRIES = 2048 # per-process cap; oldest entries are evicted (LRU)

_stats_lock = threading.Lock()
_stats = {"hits": 0, "misses": 0, "sets": 0, "invalidations": 0, "errors": 0}
_backend = None
_backend_name = None
_backend_lock = threading.Lock()


class _MemoryBackend:
    """Thread-safe TTL + LRU cache living in this process only."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data = OrderedDict()  # key -> (expires_at|None, value_str)
        self._gens = {}              # namespace -> generation counter

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at is not None and time.time() > expires_at:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key, value, ttl):
        expires_at = time.time() + ttl if ttl else None
        with self._lock:
            self._data[key] = (expires_at, value)
            self._data.move_to_end(key)
            while len(self._data) > MAX_MEMORY_ENTRIES:
                self._data.popitem(last=False)

    def delete(self, key):
        with self._lock:
            self._data.pop(key, None)

    def gen(self, ns):
        with self._lock:
            return self._gens.get(ns, 0)

    def incr_gen(self, ns):
        with self._lock:
            self._gens[ns] = self._gens.get(ns, 0) + 1
            return self._gens[ns]

    def clear(self):
        with self._lock:
            self._data.clear()
            self._gens.clear()


class _RedisBackend:
    """Redis-backed cache. Shared across processes; invalidation is global."""

    def __init__(self, url):
        import redis  # optional dependency: only needed when REDIS_URL is set
        self._r = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        self._prefix = "kaveri:cache:"

    def ping(self):
        self._r.ping()

    def get(self, key):
        return self._r.get(self._prefix + key)

    def set(self, key, value, ttl):
        self._r.set(self._prefix + key, value, ex=int(ttl) if ttl else None)

    def delete(self, key):
        self._r.delete(self._prefix + key)

    def gen(self, ns):
        val = self._r.get(self._prefix + "gen:" + ns)
        return int(val) if val else 0

    def incr_gen(self, ns):
        return int(self._r.incr(self._prefix + "gen:" + ns))

    def clear(self):
        for k in self._r.scan_iter(match=self._prefix + "*"):
            self._r.delete(k)


def _get_backend():
    """Lazy backend selection: Redis when configured+reachable, else memory."""
    global _backend, _backend_name
    if _backend is not None:
        return _backend
    with _backend_lock:
        if _backend is not None:
            return _backend
        url = os.environ.get("REDIS_URL", "").strip()
        if url:
            try:
                candidate = _RedisBackend(url)
                candidate.ping()  # fail fast if the server is not up
                _backend, _backend_name = candidate, "redis"
                return _backend
            except Exception:
                # Redis unreachable / package missing -> safe in-process fallback.
                with _stats_lock:
                    _stats["errors"] += 1
        _backend, _backend_name = _MemoryBackend(), "memory"
        return _backend


def _ns(key):
    return key.split(":", 1)[0]


def get(key):
    """Return cached value or MISS. Never raises."""
    try:
        raw = _get_backend().get(key)
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1
        return MISS
    if raw is None:
        with _stats_lock:
            _stats["misses"] += 1
        return MISS
    with _stats_lock:
        _stats["hits"] += 1
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return MISS


def set(key, value, ttl=None):
    """Store value (JSON-serializable) under key. Never raises."""
    ttl = DEFAULT_TTL if ttl is None else ttl
    try:
        _get_backend().set(key, json.dumps(value), ttl)
        with _stats_lock:
            _stats["sets"] += 1
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1


def delete(key):
    """Drop a single key. Never raises."""
    try:
        _get_backend().delete(key)
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1


def invalidate(namespace):
    """Drop every key whose first token equals namespace (O(1) generation bump)."""
    try:
        _get_backend().incr_gen(namespace)
        with _stats_lock:
            _stats["invalidations"] += 1
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1


def get_or_set(key, ttl, loader):
    """Cache-aside read: hit -> cached value; miss -> loader() then store.

    The generation counter is embedded in the stored key, so invalidate(ns)
    instantly hides every key of that namespace without scanning.
    """
    backend = _get_backend()
    gen = 0
    try:
        gen = backend.gen(_ns(key))
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1
    real_key = f"{key}#g{gen}"
    try:
        raw = backend.get(real_key)
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1
        raw = None
    if raw is not None:
        with _stats_lock:
            _stats["hits"] += 1
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            pass  # corrupted entry: fall through to the loader and overwrite
    with _stats_lock:
        _stats["misses"] += 1
    value = loader()  # the DB read; errors here must propagate as before
    try:
        backend.set(real_key, json.dumps(value), ttl or DEFAULT_TTL)
        with _stats_lock:
            _stats["sets"] += 1
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1
    return value


def clear():
    """Flush everything (used by tests between cases). Never raises."""
    try:
        _get_backend().clear()
    except Exception:
        with _stats_lock:
            _stats["errors"] += 1


def stats():
    with _stats_lock:
        return dict(_stats)


def backend_name():
    _get_backend()
    return _backend_name


def reset_for_tests():
    """Drop the cached backend handle so backend selection re-evaluates."""
    global _backend, _backend_name
    with _backend_lock:
        _backend, _backend_name = None, None
