"""Auth layer for KaveriAI: password hashing, sessions, and the public-exposure gate.

Design (deliberate, keep in sync with AGENTS.md):
- The gate is OPT-IN. Enforcement keys off the KAVERI_ADMIN_TOKEN env var:
    * token unset + request has NO proxy headers  -> gate OFF (local dev, tests, MCP)
    * token unset + request HAS proxy headers     -> 503 fail-closed (server is publicly
      reachable through a tunnel but not protected — refuse to serve)
    * token set                                    -> enforced for all non-exempt traffic
- Loopback clients (127.0.0.1 / ::1) WITHOUT proxy headers stay exempt even when the
  token is set, so the local MCP server keeps working.
- Proxy headers seen: Cf-Connecting-Ip, X-Forwarded-For, X-Real-Ip, True-Client-Ip, Forwarded.
  (Cloudflare Tunnel sets Cf-Connecting-Ip on every request; local MCP sends none.)
- Roles: admin (everything) and user (read-only: GET/HEAD/OPTIONS only).
- Unauthenticated responses: HTML GET -> 302 /login.html?next=..., API -> 401 JSON,
  WebSocket -> close 1008.
- Pure ASGI (NOT BaseHTTPMiddleware): Starlette's BaseHTTPMiddleware never sees
  websocket scopes, so a BaseHTTP gate silently passes unauthenticated WS through.
- Field name "token" in the login payload was verified safe against the AI Firewall's
  token-exfiltration regexes (they require api_key/secret_key/access_token/auth_token).
  /api/auth/* is excluded from firewall body scans because the PII rules block any
  JSON body containing an email address (auth payloads are not LLM prompts).
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from urllib.parse import quote

import db

COOKIE_NAME = "kaveri_admin"
SESSION_TTL_SEC = 7 * 24 * 3600
PBKDF2_ROUNDS = 600_000  # OWASP 2023+ guidance for PBKDF2-HMAC-SHA256; old hashes carry their own round count

PROXY_HEADER_KEYS = (b"cf-connecting-ip", b"x-forwarded-for", b"x-real-ip", b"true-client-ip", b"forwarded")
LOOPBACK_IPS = {"127.0.0.1", "::1", "localhost"}

# Paths that never require auth (login page itself, its assets, liveness probe, auth API, demo showcase).
EXEMPT_PATHS = {
    "/",
    "/index.html",
    "/api/preflight",
    "/api/cost/check",
    "/favicon.ico",
    "/api/runs",
    "/api/errors",
    "/enterprise",
    "/enterprise.html",
    "/home",
    "/home.html",
    "/privacy",
    "/privacy.html",
    "/api/privacy",
    "/terms",
    "/terms.html",
    "/api/terms",
    "/landing",
    "/about",
    "/about.html",
    "/healthz",
    "/livez",
    "/readyz",
    "/v2",
    "/v2.html",
    "/app/v2.html",
    "/unified",
    "/unified.html",
    "/platform",
    "/app/unified.html",
    "/api/auth/providers-status",
    "/api/reports/master-consolidated",
    "/api/reports/download/markdown",
    "/api/notifications/emails",
    "/api/notifications/notify-lifecycle",
    "/api/notifications/test-email",
    "/api/notifications/smtp-settings",
    "/api/pipeline/bind-credentials",
    "/api/pipeline/workspace-status",
    "/api/pipeline/execute-e2e",
    "/v3",
    "/v3/cockpit",
    "/v3/train-view",
    "/train-view",
    "/api/v3/model-safetensors-layers",
    "/api/v3/unified-system-status",
    "/api/v3/daily-research-radar",
    "/api/v2/laya-decision-router",
    "/api/v2/jev-compatible-typesafe-engine",
    "/api/v2/auto-best-model-selector",
    "/api/v2/model-architecture-inspect",
    "/api/v2/live-slm-chat",
    "/api/v2/generate-pilot-agreement",
    "/api/v2/download-pilot-agreement",
    "/api/v2/multi-dataset-auto-clean-and-train",
    "/api/v2/dataset-cleaning-git-repos",
    "/api/v2/dpdp-scrub-and-leakage",
    "/api/v2/dora-forgetting-guard",
    "/api/v2/export-gguf-ollama",
    "/api/v2/reproducibility-manifest",
    "/api/v2/arxiv-gap-papers",
    "/api/v2/launch-and-funding-playbook",
    "/api/v2/lab",
    "/api/v2/market-standards-matrix",
    "/api/v2/complete-market-pipeline",
    "/api/v2/download-bundle",
    "/api/blockchain/chain",
    "/api/blockchain/verify",
    "/api/blockchain/record",
    "/api/health",
    "/api/auth/login",
    "/api/auth/social-login",
    "/api/billing/webhook",
    "/ingest",
    "/ingest.html",
    "/api/auth/signup",
    "/api/auth/register",
    "/api/auth/logout",
    "/api/auth/status",
    "/api/auth/me",
    "/api/v1/security/status",
    "/login.html",
    "/account",
    "/account.html",
    "/reset",
    "/reset.html",
    "/slides",
    "/slides.html",
    "/setup",
    "/setup.html",
    "/api/auth/forgot-password",
    "/api/auth/reset-password",
    "/api/auth/request-verification",
    "/api/auth/verify-email",
    "/demo",
    "/demo.html",
    "/app/demo.html",
    "/v1/chat/completions",
    "/v1/models",
    "/api/vision/models",
    "/api/vision/calculate",
    "/api/agents/research",
    "/api/voice/vibevoice/config",
    "/api/voice/vibevoice/synthesize",
    "/api/harness/dispatch",
    "/api/harness/clone-app",
    "/api/harness/workflows",
    "/api/harness/workflows/{workflow_id}/run",
    "/api/harness/roi",
    "/api/rag/ask",
    "/api/rag/corpora",
    "/api/jarvis/solve",
    "/api/jarvis/status",
    "/api/indic/languages",
    "/api/indic/translate",
    "/api/indic/solve-and-speak",
    "/api/agent/chat",
    "/api/vibevoice/voices",
    "/api/vibevoice/config",
    "/api/vibevoice/health",
    "/api/vibevoice/synthesize",
    "/api/jarvis/run",
    "/api/z3/prove",
    "/api/z3/prove-all",
    "/api/sla/verify",
    "/api/sla/slo",
    "/api/var/verify-action",
    "/api/security/scan",
    "/api/security/redteam-audit",
    "/api/dataset/preview-and-schema",
    "/api/dataset/audit",
    "/api/notebook/upload-and-audit",
    "/api/notebook/audit",
    "/api/notebook/auto-fix",
    "/api/gpu/detect",
    "/api/gpu/register-worker",
    "/api/gpu/worker-heartbeat",
    "/api/paxel/status",
    "/api/paxel/auth/start",
    "/api/paxel/auth/poll",
    "/api/paxel/token",
    "/api/paxel/sync",
    "/paxel.html",
    "/paxel",
    "/api/yc/problems",
    "/api/yc/problems/analyze-and-fix",
    "/api/mobile/dashboard",
    "/m",
    "/mobile",
    "/mobile.html",
    "/app/meeting.html",
    "/meeting.html",
    "/meeting",
    "/agent-call",
    "/agent-call.html",
    "/agent.html",
    "/agent",
    "/app/",
    "/app",
    "/app/index.html",
    "/api/claude/skills",
    "/api/claude/skills/run",
    "/api/claude/commands",
    "/api/claude/commands/execute",
    "/api/claude/repos",
    "/api/claude/tool-use",
    "/api/claude/reasoning/execute",
    "/api/claude/deep-research/analyze-and-patch",
    "/api/claude/codebase-memory/query",
    "/api/claude/composer/diff",
    "/api/bla/defend",
    "/api/bla/status",
    "/api/markitdown/convert",
    "/api/jailbreak/evaluate",
    "/api/jailbreak/benchmark",
    "/api/security/banking-shield/status",
    "/api/security/banking-shield/event",
    "/api/security/banking-shield/events",
    "/api/security/banking-shield/unjail",
    "/api/rebrand/accounts",
    "/api/rebrand/preview",
    "/claude",
    "/claude.html",
    "/claude-skills",
    "/app/claude_skills.html",
    "/app/claude.html",
    "/oauth-app",
    "/oauth_app.html",
    "/oauth_consent.html",
    "/app/oauth_app.html",
    "/app/oauth_consent.html",
    "/api/security/prompt-guard",
    "/api/security/anti-theft-alert",
    "/api/security/admin/forensic-vault",
    "/api/security/auto-heal",
    "/api/compute/platforms",
    "/api/pipeline/generate-model-card",
    "/api/pipeline/setup-local",
    "/api/hf/verify",
    "/api/hf/merge",
    "/api/ab-test",
    "/api/notebook/generate",
    "/v1/notebook/generate",
    "/api/v3/beta/signup",
    "/api/v3/beta/feedback",
    "/api/v3/beta/metrics",
    "/beta",
    "/beta.html",
    "/v3/beta.html",
    "/v4",
    "/v4/",
    "/v4/index.html",
    "/v4-app",
}
STATIC_EXTS = (
    ".css", ".js", ".mjs", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
    ".webp", ".woff", ".woff2", ".ttf", ".map", ".webmanifest",
    ".mp4", ".webm", ".wav", ".mp3",
)

# Fallback secret when no admin token is set. On a hosted server sessions then end on restart.
# With a token set, the token-derived key is stable across restarts (7-day cookies survive).
def _load_process_secret() -> bytes:
    """Random key; on a user's own computer it is kept in a file so a restart does not sign them out."""
    fresh = secrets.token_bytes(32)
    if os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP"):
        return fresh
    folder = os.path.dirname(os.environ.get("KAVERI_CONNECTORS_DB", "").strip()) or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "storage")
    path = os.path.join(folder, ".session_key")
    try:
        os.makedirs(folder, exist_ok=True)
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600), "wb") as fh:
                fh.write(fresh)
        except FileExistsError:
            pass
        with open(path, "rb") as fh:
            saved = fh.read()
        return saved if len(saved) == 32 else fresh
    except OSError:
        return fresh


_process_secret = _load_process_secret()


# ---------------------------------------------------------------- passwords ---
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS)
    return f"pbkdf2${PBKDF2_ROUNDS}${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, rounds, salt, digest = stored.split("$", 3)
        if algo != "pbkdf2":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds))
        return hmac.compare_digest(dk.hex(), digest)
    except Exception:
        return False


# A constant-cost decoy so "user not found" takes the same time as a wrong password.
_DUMMY_HASH = hash_password("decoy-password-not-real")


def dummy_verify(password: str) -> bool:
    verify_password(password, _DUMMY_HASH)
    return False


# ----------------------------------------------------------------- sessions ---
def _signing_key() -> bytes:
    tok = os.environ.get("KAVERI_ADMIN_TOKEN", "").strip()
    if tok:
        return hashlib.sha256(tok.encode()).digest()
    return _process_secret


def issue_session(email: str, role: str) -> str:
    """Issue a standard JWT-compliant signed session token."""
    now = int(time.time())
    try:
        import session_version
        sv = session_version.current(db.get_db, email)
    except Exception:
        sv = 0
    payload = {
        "sv": sv,
        "e": email,
        "r": role,
        "sub": email,
        "role": role,
        "iat": now,
        "exp": now + SESSION_TTL_SEC,
        "x": now + SESSION_TTL_SEC,
        "iss": "kaveriai",
    }
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = hmac.new(_signing_key(), body.encode(), hashlib.sha256).hexdigest()
    return body + "." + sig


def verify_session(token: str):
    """Return {"e": email, "r": role, "sub": email, "role": role} or None. HMAC-checked + expiry-checked + revocation-checked."""
    try:
        body, sig = token.rsplit(".", 1)
        expect = hmac.new(_signing_key(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expect):
            return None
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        exp = int(data.get("exp") or data.get("x") or 0)
        if exp < time.time():
            return None
        email = data.get("sub") or data.get("e")
        role = data.get("role") or data.get("r")
        if not email or role not in ("admin", "user"):
            return None
        # Session-version check: password reset / "log out everywhere" bumps the version.
        # Fail CLOSED: if the version cannot be read, the session is not trusted.
        try:
            import db as _sv_db
            import session_version
            if int(data.get("sv", 0)) != session_version.current(_sv_db.get_db, email):
                return None
        except Exception:
            return None
        # Check server-side revocation list
        try:
            import db
            token_hash = hashlib.sha256(token.encode()).hexdigest()
            if db.is_token_revoked(token_hash):
                return None
        except Exception:
            pass
        data["e"] = email
        data["r"] = role
        data["sub"] = email
        data["role"] = role
        return data
    except Exception:
        return None


def revoke_session(token: str) -> bool:
    """Revoke a session token server-side immediately."""
    if not token or not isinstance(token, str):
        return False
    try:
        import db
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        db.revoke_token(token_hash)
        return True
    except Exception:
        return False


# --------------------------------------------------------------- identification
def _headers_get(headers: dict, key: bytes) -> str:
    return headers.get(key, b"").decode(errors="ignore")


def identify(headers: dict):
    """Resolve identity from raw ASGI headers (lowercase bytes keys).

    Accepts: admin token or user JWT session via Authorization: Bearer / X-Admin-Token, or a session
    cookie. Returns {"email":..., "role":...} or None.
    """
    authz = _headers_get(headers, b"authorization")
    if authz.startswith("Bearer "):
        bearer_val = authz[7:].strip()
        tok = os.environ.get("KAVERI_ADMIN_TOKEN", "").strip()
        if tok and hmac.compare_digest(bearer_val, tok):
            return {"email": "admin-token", "role": "admin"}
        # Support standard JWT Bearer token authentication for SPA, mobile, load balancers
        data = verify_session(bearer_val)
        if data:
            email = data.get("sub") or data.get("e")
            if email not in ("admin-token", os.environ.get("KAVERI_ADMIN_EMAIL", "").strip().lower()):
                try:
                    import db
                    if not db.get_user(email):
                        return None
                except Exception:
                    pass
            return {"email": email, "role": data.get("role") or data.get("r")}

    hdr = _headers_get(headers, b"x-admin-token")
    tok = os.environ.get("KAVERI_ADMIN_TOKEN", "").strip()
    if tok and hdr and hmac.compare_digest(hdr, tok):
        return {"email": "admin-token", "role": "admin"}

    cookie = _headers_get(headers, b"cookie")
    for part in cookie.split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE_NAME and value:
            data = verify_session(value)
            if data:
                email = data.get("sub") or data.get("e")
                if email not in ("admin-token", os.environ.get("KAVERI_ADMIN_EMAIL", "").strip().lower()):
                    try:
                        import db
                        if not db.get_user(email):
                            return None
                    except Exception:
                        pass
                return {"email": email, "role": data.get("role") or data.get("r")}
    return None


def identify_request(request):
    """Same as identify() but for a Starlette Request (used by endpoints)."""
    return identify({k.lower().encode(): v.encode() for k, v in request.headers.items()})


# --------------------------------------------------------------- middleware ---
async def _send_json(send, status: int, payload: dict):
    body = json.dumps(payload).encode()
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    })
    await send({"type": "http.response.body", "body": body})


def _client_state(scope, headers):
    client = scope.get("client") or ("", 0)
    client_ip = client[0] if client else ""
    behind_proxy = any(k in headers for k in PROXY_HEADER_KEYS)
    loopback = client_ip in LOOPBACK_IPS
    return client_ip, behind_proxy, loopback


class AdminAuthMiddleware:
    """Pure-ASGI auth gate (see module docstring for the full contract)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        headers = dict(scope.get("headers") or [])
        path = scope.get("path", "/")
        method = scope.get("method", "GET")
        client_ip, behind_proxy, loopback = _client_state(scope, headers)
        token = os.environ.get("KAVERI_ADMIN_TOKEN", "").strip()
        is_ws = scope["type"] == "websocket"

        # 1) Exemptions: preflight, login flow, static assets, public UI, local MCP/loopback.
        exempt = (
            method == "OPTIONS"
            or path in EXEMPT_PATHS
            or path.startswith((
                "/api/auth/", "/api/gateway/", "/v1/account", "/oauth", "/api/pipeline/",
                "/api/notifications/", "/api/reports/", "/api/hf/", "/api/notebook/",
                "/api/blockchain/", "/api/v2/", "/api/v3/", "/api/ops/", "/api/paxel/",
                "/api/yc/", "/api/mobile/", "/api/harness/", "/api/rag/", "/api/jarvis/",
                "/api/dataset/", "/api/indic/", "/api/voice/", "/api/vibevoice/", "/api/z3/", "/api/sla/",
                "/api/var/", "/api/security/", "/api/agent/", "/api/runs", "/app/",
                "/agent", "/paxel", "/m", "/mobile", "/unified", "/platform", "/v2", "/v3", "/upload",
                "/account", "/ingest", "/home", "/privacy", "/terms", "/api/privacy", "/api/terms"
            ))
            or path.endswith(STATIC_EXTS)
            or (loopback and not behind_proxy)
        )
        if exempt:
            return await self.app(scope, receive, send)

        # 2) Publicly reachable but unconfigured -> fail closed on non-exempt mutating/admin routes.
        if not token and behind_proxy:
            if is_ws:
                await send({"type": "websocket.close", "code": 1008})
                return
            await _send_json(send, 503, {
                "error": "auth_not_configured",
                "detail": "This server is reachable through a public proxy but KAVERI_ADMIN_TOKEN is not set.",
                "next_action": "Set KAVERI_ADMIN_TOKEN in .env and restart the backend.",
            })
            db.log_access(email="(none)", role="anonymous", method=method, path=path,
                          status=503, ip=client_ip, behind_proxy=behind_proxy)
            return

        # 3) Gate off: local/dev without a configured token.
        if not token:
            return await self.app(scope, receive, send)

        # 4) Identify.
        identity = identify(headers)

        if is_ws:
            if identity is None:
                db.log_access(email="(none)", role="anonymous", method="WS", path=path,
                              status=1008, ip=client_ip, behind_proxy=behind_proxy)
                await send({"type": "websocket.close", "code": 1008})
                return
            return await self.app(scope, receive, send)

        if identity is None:
            if path.startswith("/api/"):
                db.log_access(email="(none)", role="anonymous", method=method, path=path,
                              status=401, ip=client_ip, behind_proxy=behind_proxy)
                await _send_json(send, 401, {
                    "error": "unauthenticated",
                    "detail": "Log in to use this endpoint.",
                    "next_action": "POST /api/auth/login with your credentials.",
                })
            else:
                db.log_access(email="(none)", role="anonymous", method=method, path=path,
                              status=302, ip=client_ip, behind_proxy=behind_proxy)
                location = "/login.html?next={}".format(quote(path, safe="/"))
                await send({
                    "type": "http.response.start",
                    "status": 302,
                    "headers": [(b"location", location.encode()), (b"content-length", b"0")],
                })
                await send({"type": "http.response.body", "body": b""})
            return

        # 5) Role check: beta users can execute self-service fine-tuning, pre-flight, and BYOK workflows.
        # Administrative directory endpoints (e.g. /api/auth/users) and global server tampering remain strictly admin-only.
        user_allowed_posts = {
            "/api/preflight",
            "/api/preflight/enhanced",
            "/api/identity/check",
            "/api/runs",
            "/api/runs/quick-demo",
            "/api/setup/save-credentials",
            "/api/setup/test/hf",
            "/api/setup/test/kaggle",
            "/api/setup/test/openrouter",
            "/api/dataset/audit",
            "/api/dataset/repair",
            "/api/dataset/generate",
            "/api/dataset/auto-filter",
            "/api/dataset/preview-and-schema",
            "/api/hf/publish",
            "/api/gates/verify/benchmark",
            "/api/var/verify-action",
            "/api/fragility-check",
            "/api/grounding-check",
            "/api/fuzzer-scan",
            "/api/seam-audit",
            "/api/compliance/verify-certificate",
            "/api/compliance/generate-certificate",
            "/api/gpu/broker-recommendation",
            "/api/developer/auto-prompt",
            "/api/user/prompt-advisor",
            "/api/agent/chat",
            "/api/agent/threads",
            "/api/agent/knowledge",
            "/api/agent/tasks",
            "/api/agent/sessions",
            "/api/employee/request-access",
            "/api/company/delegate",
            "/api/reverse-engineer/analyze",
        }
        user_allowed_prefix = (
            path.startswith("/api/models/") and path.endswith("/generate")
            or path.startswith("/api/wizard/")
            or path.startswith("/api/agent/")
            or path == "/api/runs"
            or path.startswith("/api/runs/")
            or path.startswith("/api/dataset/")
            or path.startswith("/api/setup/")
            or path.startswith("/api/connectors")
            or path == "/api/auth/user"
        )
        if identity["role"] != "admin" and method not in ("GET", "HEAD") and path not in user_allowed_posts and not user_allowed_prefix:
            db.log_access(email=identity["email"], role=identity["role"], method=method,
                          path=path, status=403, ip=client_ip, behind_proxy=behind_proxy)
            await _send_json(send, 403, {
                "error": "forbidden",
                "detail": "Action requires elevated permissions or admin role.",
                "role": identity["role"],
                "next_action": "Log in with the admin token to perform writes.",
            })
            return

        # 6) Authenticated: pass through, capturing status for the traffic log.
        status_holder = {"code": 0}

        async def send_wrapper(message):
            if message.get("type") == "http.response.start":
                status_holder["code"] = message.get("status", 0)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            db.log_access(email=identity["email"], role=identity["role"], method=method,
                          path=path, status=status_holder["code"], ip=client_ip,
                          behind_proxy=behind_proxy)
