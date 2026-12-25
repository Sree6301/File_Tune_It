"""The service as it runs on Render: what strangers can reach, and how limits are counted."""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCRIPT = r'''
import base64, json, os, re, sys, time
root, tmp = sys.argv[1:3]
for k in list(os.environ):
    if "SUPABASE" in k or k.startswith("KAVERI_") or k == "VERCEL": del os.environ[k]
os.environ.update(KAVERI_SKIP_DOTENV="1", RENDER="true", KAVERI_DATA_DIR=tmp, KAVERI_ADMIN_TOKEN="t" * 40, KAVERI_PROXY_SECRET="p" * 40,
                  KAVERI_VAULT_KEY=base64.b64encode(os.urandom(32)).decode(), KAVERI_FRONTEND_URL="https://shop.example.com",
                  KAVERI_ADMIN_EMAILS="owner@example.com")
sys.path.insert(0, root)
from fastapi.testclient import TestClient
from app.main import app
import rate_guard, v3_router, workspace_router as wr, supabase_admin, session_version, db
c, out = TestClient(app, client=("10.0.0.9", 1), raise_server_exceptions=False), {}

# Everything a stranger can call with success
opened = []
for path, methods in app.openapi()["paths"].items():
    for method in methods:
        rate_guard.reset_all()
        r = c.request(method, re.sub(r"\{[^}]+\}", "x", path), headers={"X-Forwarded-For": "203.0.113.5"}, json={} if method != "get" else None)
        if r.status_code < 400: opened.append(f"{method.upper()} {path}")
        if r.status_code >= 500 and r.status_code != 503: opened.append(f"CRASH {r.status_code} {method.upper()} {path}")
out["open"] = sorted(opened)
rate_guard.reset_all()

def register(email): return c.post("/api/v3/auth/register", json={"email": email, "password": "long-enough-1"})
out["owner_signup"] = register("owner@example.com").status_code
user = {"Authorization": "Bearer " + register("a@example.com").json()["token"]}
out["user_is_admin"] = c.post("/api/admin/session", headers=user).status_code

def tries(n, headers): return [c.post("/api/v3/auth/login", json={"email": f"n{i}@example.com", "password": "x"}, headers=headers(i)).status_code for i in range(n)]
out["rotating"] = tries(14, lambda i: {"X-Forwarded-For": f"198.51.100.{i}, 10.9.9.9"})[-1]
rate_guard.reset_all()
out["forged"] = tries(14, lambda i: {"X-Forwarded-For": "10.9.9.9", "X-Kaveri-Visitor": f"198.51.100.{i}", "X-Kaveri-Proxy-Secret": "guess"})[-1]
rate_guard.reset_all()
out["website"] = 429 in tries(14, lambda i: {"X-Forwarded-For": "10.9.9.9", "X-Kaveri-Visitor": f"198.51.100.{i}", "X-Kaveri-Proxy-Secret": "p" * 40})
rate_guard.reset_all()

seen = []
class Reply:
    status_code = 200; ok = True; content = b"{}"; text = ""
    def __init__(self, data=None, status=200): self.data, self.status_code, self.ok = data or {}, status, status < 400
    def json(self): return self.data
wr.requests.get = lambda url, **k: (seen.append(url), Reply({"data": [{"id": "m"}]}))[1]
c.post("/api/ws/providers/connect", headers=user, json={"provider": "openai", "api_key": "k", "base_url": "http://127.0.0.1:9/internal"})
out["provider_urls"] = seen

t = time.time()
try: wr._calc("7^40000000"); out["power"] = "allowed"
except ValueError: out["power"] = "refused"
out["power_ok"], out["power_fast"] = wr._calc("2^10"), time.time() - t < 1

session_version.end_sessions_before(db.get_db, "a@example.com", int(time.time()) + 5)
out["after_reset"] = c.get("/api/v3/auth/me", headers=user).status_code
out["logout_old"] = c.post("/api/v3/auth/logout", headers=user)
out["logout_old"] = [out["logout_old"].status_code, "set-cookie" in out["logout_old"].headers]
out["google_unset"] = c.post("/api/v3/auth/google", json={"token": "x" * 30}).status_code

# Sign-up with Supabase and the service role key: no shared edge function limit
os.environ.update(KAVERI_SUPABASE_URL="https://db.example", KAVERI_SUPABASE_PUBLISHABLE_KEY="pub", KAVERI_SUPABASE_SERVICE_ROLE_KEY="service")
calls = []
def fake(method, url, **k):
    calls.append((method, url.replace("https://db.example", ""), k["headers"]["apikey"]))
    if "taken@" in str(k.get("json")): return Reply({"msg": "A user with this email address has already been registered", "error_code": "email_exists"}, 422)
    return Reply({"id": "u1"})
import requests
supabase_admin.requests.request = fake
requests.post = lambda url, **k: fake("POST", url, **k)
out["signup"], out["signup_taken"] = register("new@example.com").status_code, register("taken@example.com").status_code
out["signup_calls"] = calls
print("RESULT" + json.dumps(out))
'''

PUBLIC = {
    "GET /api/v3/auth/config",
    "POST /api/v3/auth/logout",
    "GET /api/ws/health",
    "GET /api/v1/widget.js",
    "GET /api/billing/plans",
}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(ROOT), str(tmp_path_factory.mktemp("s"))], capture_output=True, text=True, timeout=110)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT")), "")
    assert line, p.stderr[-2500:]
    return json.loads(line[6:])


def test_strangers_reach_only_the_public_routes(result):
    assert set(result["open"]) == PUBLIC


def test_signing_up_never_opens_the_owner_console(result):
    assert result["owner_signup"] == 403
    assert result["user_is_admin"] == 403


def test_rate_limit_cannot_be_avoided_with_invented_addresses(result):
    assert result["rotating"] == 429
    assert result["forged"] == 429


def test_visitors_of_the_website_do_not_share_one_limit(result):
    assert result["website"] is False


def test_caller_cannot_choose_where_provider_requests_go(result):
    assert result["provider_urls"] == ["https://api.openai.com/v1/models"]


def test_calculator_refuses_huge_powers(result):
    assert result["power"] == "refused" and result["power_fast"] and result["power_ok"] == "1024"


def test_password_reset_ends_older_sessions(result):
    assert result["after_reset"] == 401


def test_logout_with_an_ended_session_still_clears_cookies(result):
    assert result["logout_old"] == [200, True]


def test_google_sign_in_is_closed_without_a_client_id(result):
    assert result["google_unset"] == 503


def test_signup_uses_the_service_key_and_reports_existing_accounts(result):
    assert result["signup"] == 201 and result["signup_taken"] == 409
    assert result["signup_calls"][0] == ["POST", "/auth/v1/admin/users", "service"]
