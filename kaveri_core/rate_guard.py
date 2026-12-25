"""Best-effort rate limiting + per-account login lockout for the Vercel bundle.

The monolith backend ships ``hacker_defense.py`` (Fail2Ban / DDoS limiter), but the
lean Vercel serverless bundle did not include any auth rate limiting. This module is a
small, dependency-free first line of defence for the production bundle:

* Sliding-window per-IP request limits on sensitive endpoints (login, register, Google
  auth, password reset, admin session, beta/feedback forms).
* The public chat API, so one visitor cannot use up a business's monthly questions.
* Per-account failed-login lockout: after N failed logins inside a window the account
  is temporarily locked (even if the attacker rotates IPs).

It is **best-effort**: Vercel serverless instances are ephemeral, so counters reset on
cold starts and are per-instance. Pair it with platform-level WAF / edge rate limits
for a hard guarantee. Enabled when running on Vercel (``VERCEL`` env) or when
``KAVERI_RATE_LIMIT_ENABLED=1``; force off with ``KAVERI_RATE_LIMIT_DISABLED=1``
(local dev / unit tests that are not about rate limiting).

No external dependencies; thread-safe for the sync handlers + middleware.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import deque
from typing import Deque

# --------------------------------------------------------------------------- config
WINDOW_SEC = 60.0

# (compiled path regex, max requests per window per IP)
IP_RULES = [
    (re.compile(r"^/api/v3/auth/login/?$"), 12),
    (re.compile(r"^/api/(?:v1/chat|ws/apps/[^/]+/chat)/?$"), 120),
    (re.compile(r"^/api/v3/auth/register/?$"), 8),
    (re.compile(r"^/api/v3/auth/google/?$"), 12),
    (re.compile(r"^/api/v3/auth/forgot-password/?$"), 6),
    (re.compile(r"^/api/v3/auth/reset-password/?$"), 6),
    (re.compile(r"^/api/admin/session/?$"), 12),
    (re.compile(r"^/api/ws/feedback/?$"), 20),
    (re.compile(r"^/api/v3/beta/feedback/?$"), 20),
    (re.compile(r"^/api/v3/beta/signup/?$"), 10),
    (re.compile(r"^/api/public/contact/?$"), 10),
    (re.compile(r"^/api/train/token/?$"), 20),
    (re.compile(r"^/api/billing/(?:order|verify)/?$"), 20),
    (re.compile(r"^/api/public/sample-answer/?$"), 30),
    (re.compile(r"^/api/public/unsubscribe/?$"), 10),
]

LOGIN_MAX_FAILS = 5          # failures allowed inside LOGIN_FAIL_WINDOW
LOGIN_FAIL_WINDOW = 600.0    # 10 minutes
LOGIN_LOCK_SEC = 600.0       # lock duration after too many failures

_lock = threading.Lock()
_ip_hits: dict[str, Deque[float]] = {}
_login_fails: dict[str, Deque[float]] = {}
_login_locked: dict[str, float] = {}


# --------------------------------------------------------------------------- helpers
def enabled() -> bool:
    """Whether limits are active in this process (evaluated dynamically)."""
    if os.environ.get("KAVERI_RATE_LIMIT_DISABLED") == "1":
        return False
    return bool(os.environ.get("VERCEL") or os.environ.get("KAVERI_RATE_LIMIT_ENABLED") == "1")


def reset_all() -> None:
    """Clear all in-memory counters (used by tests)."""
    with _lock:
        _ip_hits.clear()
        _login_fails.clear()
        _login_locked.clear()


def _now(now: float | None = None) -> float:
    return time.time() if now is None else float(now)


def _match_rule(path: str) -> int | None:
    clean = (path or "").split("?", 1)[0]
    for idx, (rx, _limit) in enumerate(IP_RULES):
        if rx.match(clean):
            return idx
    return None


# --------------------------------------------------------------------------- IP limits
_next_sweep = 0.0


def _forget_idle(ts: float) -> None:
    """Once a window, drop visitors who stopped calling so memory cannot grow without end."""
    global _next_sweep
    if 0 <= _next_sweep - ts <= WINDOW_SEC:
        return
    _next_sweep = ts + WINDOW_SEC
    for key in [k for k, hits in _ip_hits.items() if not hits or hits[-1] <= ts - WINDOW_SEC]:
        del _ip_hits[key]


def ip_allow(path: str, ip: str, method: str = "GET", now: float | None = None) -> tuple[bool, int, int]:
    """Check the per-IP sliding window for ``path``.

    Returns ``(allowed, retry_after_sec, limit)``. ``limit`` is 0 when the path has no
    rule (or method is OPTIONS / safe preflight).
    """
    if (method or "").upper() == "OPTIONS":
        return True, 0, 0
    idx = _match_rule(path)
    if idx is None:
        return True, 0, 0
    limit = IP_RULES[idx][1]
    ts = _now(now)
    key = f"{ip or 'unknown'}|{idx}"
    with _lock:
        _forget_idle(ts)
        dq = _ip_hits.get(key)
        if dq is None:
            dq = deque()
            _ip_hits[key] = dq
        cutoff = ts - WINDOW_SEC
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry = max(1, int(WINDOW_SEC - (ts - dq[0])) + 1) if dq else int(WINDOW_SEC)
            return False, retry, limit
        dq.append(ts)
    return True, 0, limit


# --------------------------------------------------------------------------- login lockout
def login_locked_for(email: str, now: float | None = None) -> int:
    """Seconds remaining on an account lockout (0 when not locked)."""
    clean = (email or "").strip().lower()
    if not clean:
        return 0
    ts = _now(now)
    with _lock:
        until = _login_locked.get(clean)
        if until is None:
            return 0
        if until <= ts:
            _login_locked.pop(clean, None)
            return 0
        return int(until - ts) + 1


def login_record_failure(email: str, now: float | None = None) -> int:
    """Record a failed login. Returns seconds of lock if the account just got locked."""
    clean = (email or "").strip().lower()
    if not clean:
        return 0
    ts = _now(now)
    with _lock:
        dq = _login_fails.get(clean)
        if dq is None:
            dq = deque()
            _login_fails[clean] = dq
        cutoff = ts - LOGIN_FAIL_WINDOW
        while dq and dq[0] <= cutoff:
            dq.popleft()
        dq.append(ts)
        if len(dq) >= LOGIN_MAX_FAILS:
            _login_locked[clean] = ts + LOGIN_LOCK_SEC
            dq.clear()
            return int(LOGIN_LOCK_SEC) + 1
    return 0


def login_reset(email: str) -> None:
    """Clear failures + lockout after a successful login."""
    clean = (email or "").strip().lower()
    if not clean:
        return
    with _lock:
        _login_fails.pop(clean, None)
        _login_locked.pop(clean, None)
