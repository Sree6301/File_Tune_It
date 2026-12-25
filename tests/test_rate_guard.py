"""Unit tests for the Vercel-bundle rate limiter / login lockout (rate_guard.py).

The module is intentionally dependency-free and lives in the deploy bundle, so it is
loaded by path here (the monolith backend has its own hacker_defense.py).
"""
import importlib.util
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RG_PATH = ROOT / "kaveri_core" / "rate_guard.py"

_spec = importlib.util.spec_from_file_location("kaveri_rate_guard_bundle", RG_PATH)
rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rg)


def test_ip_rate_limit_login_window():
    rg.reset_all()
    ip = "203.0.113.7"
    allowed = [rg.ip_allow("/api/v3/auth/login", ip, "POST", now=1000.0)[0] for _ in range(12)]
    assert all(allowed), "first 12 requests should pass (limit 12/min)"
    ok, retry, limit = rg.ip_allow("/api/v3/auth/login", ip, "POST", now=1001.0)
    assert ok is False
    assert limit == 12
    assert retry >= 1
    # another IP is unaffected
    assert rg.ip_allow("/api/v3/auth/login", "203.0.113.8", "POST", now=1001.0)[0] is True
    # after the window expires the same IP is allowed again
    assert rg.ip_allow("/api/v3/auth/login", ip, "POST", now=1062.0)[0] is True


def test_ip_rate_limit_ignores_unlisted_paths_and_options():
    rg.reset_all()
    for _ in range(50):
        assert rg.ip_allow("/api/ws/profile", "203.0.113.9", "GET", now=2000.0)[0] is True
        assert rg.ip_allow("/api/v3/auth/login", "203.0.113.9", "OPTIONS", now=2000.0)[0] is True


def test_login_lockout_after_failures_and_reset():
    rg.reset_all()
    email = "user@example.com"
    assert rg.login_locked_for(email, now=3000.0) == 0
    for _ in range(4):
        assert rg.login_record_failure(email, now=3000.0) == 0
    assert rg.login_locked_for(email, now=3000.0) == 0
    locked = rg.login_record_failure(email, now=3000.0)
    assert locked > 0
    assert rg.login_locked_for(email, now=3001.0) > 0
    # a different account is not locked
    assert rg.login_locked_for("other@example.com", now=3001.0) == 0
    # lock expires
    assert rg.login_locked_for(email, now=3000.0 + rg.LOGIN_LOCK_SEC + 2) == 0
    # successful login clears failures
    rg.reset_all()
    for _ in range(4):
        rg.login_record_failure(email, now=4000.0)
    rg.login_reset(email)
    assert rg.login_record_failure(email, now=4000.0) == 0
    assert rg.login_locked_for(email, now=4000.0) == 0


def test_enabled_flag_dynamic(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("KAVERI_RATE_LIMIT_ENABLED", raising=False)
    monkeypatch.delenv("KAVERI_RATE_LIMIT_DISABLED", raising=False)
    assert rg.enabled() is False
    monkeypatch.setenv("KAVERI_RATE_LIMIT_ENABLED", "1")
    assert rg.enabled() is True
    monkeypatch.setenv("KAVERI_RATE_LIMIT_DISABLED", "1")
    assert rg.enabled() is False


def test_rules_cover_sensitive_paths():
    covered = {rx.pattern for rx, _ in rg.IP_RULES}
    for needle in ("auth/login", "auth/register", "auth/google", "admin/session", "feedback"):
        assert any(needle in p for p in covered), f"no IP rule covers {needle}"
