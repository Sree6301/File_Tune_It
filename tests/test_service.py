"""Startup checks, headers, password reset and session renewal of the API service."""
import base64
import os
import pathlib
import subprocess
import sys
import time

import jwt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STANDARD_BASE64_KEY = base64.b64encode(b"\xfb\xff" * 16).decode()  # contains + and /, like Render makes


def run(script: str, tmp_path: pathlib.Path, **env: str) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if "SUPABASE" not in k and not k.startswith("KAVERI_")}
    clean.update({"KAVERI_SKIP_DOTENV": "1", "KAVERI_DATA_DIR": str(tmp_path), "PYTHONIOENCODING": "utf-8"}, **env)
    return subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=clean, capture_output=True, text=True, timeout=60)


HOSTED = {
    "RENDER": "true", "KAVERI_ADMIN_TOKEN": "a" * 40, "KAVERI_VAULT_KEY": STANDARD_BASE64_KEY,
    "KAVERI_FRONTEND_URL": "https://site.example", "KAVERI_PROXY_SECRET": "p" * 40,
}


def test_hosted_start_fails_without_secrets(tmp_path):
    res = run("from app import config; config.prepare()", tmp_path, RENDER="true")
    assert res.returncode != 0
    for name in ("KAVERI_ADMIN_TOKEN", "KAVERI_VAULT_KEY", "KAVERI_PROXY_SECRET", "KAVERI_FRONTEND_URL"):
        assert name in res.stderr


def test_hosted_service_headers_cors_and_key(tmp_path):
    script = '''
from app.main import app
from fastapi.testclient import TestClient
import connectors_vault as v
c = TestClient(app)
r = c.get("/api/health", headers={"Origin": "https://site.example"})
assert r.json()["ok"] and r.headers["access-control-allow-origin"] == "https://site.example"
assert r.headers["cache-control"] == "no-store" and r.headers["x-frame-options"] == "DENY"
assert "access-control-allow-origin" not in c.get("/api/health", headers={"Origin": "https://evil.example"}).headers
assert "access-control-allow-origin" not in c.get("/api/health", headers={"Origin": "http://localhost:3000"}).headers
raw = v.encrypt_cookie_record("a@b.co", "kaggle", {"k": "1"}, {}, "", "verified")
assert v.read_cookie_payload(raw)["s"] == {"k": "1"} and v.read_cookie_payload("junk") is None
assert c.get("/api/ws/assistants").status_code == 401
assert c.get("/api/admin/overview").status_code in (401, 403)
assert c.get("/nope").json()["code"] == "NOT_FOUND"
assert c.head("/api/health").status_code == 200
assert "javascript" in c.get("/api/v1/widget.js").headers["content-type"]
print("ok")
'''
    res = run(script, tmp_path, **HOSTED)
    assert res.stdout.strip().endswith("ok"), res.stderr[-1500:]


def test_reset_password_uses_the_recovery_token(tmp_path):
    script = '''
from app.main import app
from fastapi.testclient import TestClient
import requests
seen = {}
class R:
    def __init__(s, code): s.status_code, s.ok = code, code < 400
    def json(s): return {"email": "a@b.co"}
def put(url, headers, json, timeout):
    seen.update(url=url, auth=headers["Authorization"], json=json); return R(seen.get("code", 200))
requests.put = put
c = TestClient(app)
body = {"recovery_token": "t" * 30, "password": "new-password-1"}
assert c.post("/api/v3/auth/reset-password", json=body).status_code == 200
assert seen["url"] == "https://sb.example/auth/v1/user" and seen["auth"] == "Bearer " + "t" * 30
seen["code"] = 403
assert c.post("/api/v3/auth/reset-password", json=body).status_code == 400
assert c.post("/api/v3/auth/reset-password", json={**body, "password": "short"}).status_code == 422
print("ok")
'''
    res = run(script, tmp_path, KAVERI_SUPABASE_URL="https://sb.example", KAVERI_SUPABASE_PUBLISHABLE_KEY="pk")
    assert res.stdout.strip().endswith("ok"), res.stderr[-1500:]


@pytest.fixture()
def refresh(monkeypatch):
    sys.path.insert(0, str(ROOT / "kaveri_core"))
    monkeypatch.setenv("KAVERI_VAULT_KEY", base64.urlsafe_b64encode(b"k" * 32).decode())
    import session_refresh
    session_refresh._renewed.clear()
    calls = []
    monkeypatch.setattr(session_refresh, "_request_new_session", lambda t: calls.append(t) or {
        "access_token": _token(3600), "refresh_token": "second"})
    return session_refresh, calls


def _token(seconds: int) -> str:
    return jwt.encode({"exp": time.time() + seconds}, "x" * 32, algorithm="HS256")


def _cookie(module, seconds: int, provider: str = "supabase_session") -> str:
    return module.vault.encrypt_cookie_record("a@b.co", provider, {"sb_tok": _token(seconds), "uid": "u", "rt": "first"}, {}, "", "verified")


def test_session_is_renewed_once_for_parallel_requests(refresh):
    module, calls = refresh
    old = _cookie(module, 10)
    first, again = module.renew_cookie(old), module.renew_cookie(old)
    assert first == again and calls == ["first"]
    record = module.vault.read_cookie_payload(first)
    assert record["e"] == "a@b.co" and record["s"]["rt"] == "second" and record["s"]["uid"] == "u"


def test_fresh_foreign_or_broken_cookies_are_left_alone(refresh):
    module, calls = refresh
    assert module.renew_cookie(_cookie(module, 3000)) is None
    assert module.renew_cookie(_cookie(module, 10, "kaggle")) is None
    assert module.renew_cookie("not-a-cookie") is None
    assert calls == []
