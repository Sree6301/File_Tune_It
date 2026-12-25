"""Owner CRM (/admin, /api/admin/*) and user profile (/api/ws/profile) tests."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import sys

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
V4_APP_PATH = ROOT / "app" / "main.py"
V4_PUB = ROOT / "public"
ADMIN_TOKEN = "crm-test-admin-token-777"
ADMIN_EMAIL = "owner@kaveri.test"

for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME",
           "KAVERI_SUPABASE_URL", "KAVERI_SUPABASE_PUBLISHABLE_KEY", "KAVERI_SUPABASE_ANON_KEY"):
    os.environ.pop(_k, None)


def _env_for(tmp_dir: pathlib.Path) -> dict[str, str]:
    return {
        "KAVERI_SERVERLESS_TMP": "1",
        "KAVERI_DB_PATH": str(tmp_dir / "crm.db"),
        "KAVERI_CONNECTORS_DB": str(tmp_dir / "crm_conn.db"),
        "KAVERI_WORKSPACE_DB": str(tmp_dir / "crm_ws.db"),
        "KAVERI_USERS_WORKSPACE_ROOT": str(tmp_dir / "users_ws"),
        "KAVERI_V3_OUTPUTS_DIR": str(tmp_dir / "outputs"),
        "KAVERI_LOCAL_SETUP_ROOT": str(tmp_dir / "local_setup"),
        "KAVERI_VAULT_KEY": Fernet.generate_key().decode("ascii"),
        "KAVERI_ADMIN_TOKEN": ADMIN_TOKEN,
        "KAVERI_ADMIN_EMAIL": ADMIN_EMAIL,
        "KAVERI_ADMIN_EMAILS": ADMIN_EMAIL,
    }


def _load_app(tmp_dir: pathlib.Path):
    for modname in ("connectors_vault", "db", "v3_autopilot", "v3_router", "v3_enduser_service",
                    "v4_cloud_store", "workspace_store", "admin_crm_router", "crm_test_app"):
        sys.modules.pop(modname, None)
    spec = importlib.util.spec_from_file_location("crm_test_app", str(V4_APP_PATH))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app, sys.modules["db"], sys.modules["v3_autopilot"], tmp_dir


@pytest.fixture()
def crm(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # monkeypatch restores every variable after the test, so later test modules see a clean env.
    for key, val in _env_for(tmp_path).items():
        monkeypatch.setenv(key, val)
    app, db_mod, ap_mod, tdir = _load_app(tmp_path)
    ap_mod.ensure_tables()
    return TestClient(app, client=("127.0.0.1", 50023)), db_mod, tdir


def _register(client: TestClient, email: str, org: str = "") -> str:
    # An owner makes the account first and is added to the list afterwards; listed addresses cannot sign up.
    listed = os.environ.pop("KAVERI_ADMIN_EMAILS", None)
    r = client.post("/api/v3/auth/register", json={"email": email, "password": "Password123!", "org": org})
    if listed is not None:
        os.environ["KAVERI_ADMIN_EMAILS"] = listed
    assert r.status_code in (200, 201), r.text
    tok = r.json().get("token")
    assert tok
    return tok


def _seed(db_mod, owner: str, mod_id: str, name: str, status: str = "ready", base: str = "Qwen/Qwen2.5-0.5B-Instruct",
          with_run: bool = True, rows: int = 12) -> None:
    db_mod.init_db()
    art_dir = pathlib.Path(db_mod.DB_PATH).parent / "artifacts" / mod_id
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "README.md").write_text("# model card\n", encoding="utf-8")
    (art_dir / "model.safetensors").write_bytes(b"weights" * 50)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(art_dir.iterdir()) if p.is_file()}
    ts = "2026-12-18T00:00:00+00:00"
    with db_mod.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_models (id, owner_email, project_id, run_id, name, base_model_id, hf_repo_id, artifact_dir, model_card_md, sha256_manifest_json, published_url, status, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (mod_id, owner.lower(), "", ("run-" + mod_id) if with_run else "", name, base, "", str(art_dir), "# card", json.dumps(manifest), "", status, ts, ts),
        )
        if with_run:
            arts = {"files": [{"name": "model.safetensors", "bytes": 350}], "weights": ["model.safetensors"], "model_id": mod_id, "artifact_dir": str(art_dir)}
            conn.execute(
                "INSERT INTO v3_training_runs (id, owner_email, project_id, dataset_id, base_model_id, output_model_name, preset, config_json, compute_target, kaggle_kernel_ref, status, progress, error_message, logs_json, artifacts_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("run-" + mod_id, owner.lower(), "", "ds-" + mod_id, base, name, "quick", "{}", "kaggle_t4", f"kuser/{mod_id}", "completed", 100, "", "[]", json.dumps(arts), ts, ts),
            )
            conn.execute(
                "INSERT INTO v3_user_datasets (id, owner_email, project_id, name, source, source_ref, file_path, cleaned_path, row_count, size_bytes, duplicates_removed, status, report_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("ds-" + mod_id, owner.lower(), "", f"{name}.jsonl", "upload", f"{name}.jsonl", "", "", rows, 2048, 0, "cleaned", "{}", ts, ts),
            )


def _admin_headers() -> dict[str, str]:
    return {"X-Admin-Token": ADMIN_TOKEN}


def test_admin_access_control(crm):
    client, _db, _tdir = crm
    assert client.get("/api/admin/overview").status_code == 401
    assert client.get("/api/admin/overview", headers={"X-Admin-Token": "wrong"}).status_code in (401, 403)
    ok = client.get("/api/admin/overview", headers=_admin_headers())
    assert ok.status_code == 200 and ok.json()["ok"] is True
    # ordinary account is rejected
    user_tok = _register(client, "plain@example.com", "Plain")
    r = client.get("/api/admin/overview", headers={"Authorization": f"Bearer {user_tok}"})
    assert r.status_code == 403
    # admin email account is accepted
    owner_tok = _register(client, ADMIN_EMAIL, "Owner")
    r = client.get("/api/admin/overview", headers={"Authorization": f"Bearer {owner_tok}"})
    assert r.status_code == 200


def test_admin_crm_aggregates(crm):
    client, db_mod, tdir = crm
    alice_tok = _register(client, "alice@example.com", "Alice Co")
    bob_tok = _register(client, "bob@example.com", "Bob Co")
    _seed(db_mod, "alice@example.com", "mod-alice-ready", "alice-bot", status="ready")
    _seed(db_mod, "alice@example.com", "mod-alice-train", "alice-bot-2", status="training", with_run=False)
    _seed(db_mod, "bob@example.com", "mod-bob-ready", "bob-bot", status="ready")
    ah = {"Authorization": f"Bearer {alice_tok}"}
    bh = {"Authorization": f"Bearer {bob_tok}"}
    r = client.post("/api/ws/kb", headers=ah, json={"name": "Alice KB", "description": "docs"})
    assert r.status_code == 200, r.text
    f = client.post("/api/ws/feedback", headers=ah, json={"kind": "idea", "message": "Add dark mode please", "page": "home"})
    assert f.status_code in (200, 201), f.text

    H = _admin_headers()
    o = client.get("/api/admin/overview", headers=H).json()
    k = o["kpis"]
    assert k["users_total"] == 2
    assert k["models_total"] == 3 and k["models_trained"] == 2
    assert k["runs_total"] == 2 and k["runs_completed"] == 2
    assert k["datasets_total"] == 2 and k["datasets_cleaned"] == 2 and k["dataset_rows"] == 24
    assert k["knowledge_bases"] == 1 and k["feedback_total"] == 1
    assert o["viewer"] == ADMIN_EMAIL
    assert len(o["signups_14d"]) == 14 and len(o["runs_14d"]) == 14
    assert any(m["name"] == "alice-bot" and m["weights"] == 1 for m in o["recent_models"])

    users = client.get("/api/admin/users", headers=H).json()
    assert users["total"] == 2
    by_email = {u["email"]: u for u in users["users"]}
    assert by_email["alice@example.com"]["counts"]["models_trained"] == 1
    assert by_email["alice@example.com"]["counts"]["models"] == 2
    assert by_email["alice@example.com"]["counts"]["knowledge_bases"] == 1
    assert by_email["alice@example.com"]["counts"]["feedback"] == 1
    assert by_email["bob@example.com"]["counts"]["models_trained"] == 1
    assert by_email["alice@example.com"]["org"] == "Alice Co"
    assert by_email["alice@example.com"]["status"] in ("new", "active")
    # search
    assert client.get("/api/admin/users?q=bob", headers=H).json()["total"] == 1

    prof = client.get("/api/admin/users/alice@example.com", headers=H)
    assert prof.status_code == 200
    pj = prof.json()
    assert pj["user"]["email"] == "alice@example.com"
    assert pj["counts"]["models_trained"] == 1 and pj["counts"]["training_runs"] == 1
    assert len(pj["models"]) == 2 and len(pj["training_runs"]) == 1
    assert pj["training_runs"][0]["model_id"] == "mod-alice-ready"
    assert pj["training_runs"][0]["weights"] == 1
    assert len(pj["datasets"]) == 1 and len(pj["knowledge_bases"]) == 1
    assert pj["knowledge_bases"][0]["name"] == "Alice KB"
    assert len(pj["feedback"]) == 1 and "dark mode" in pj["feedback"][0]["message"]
    assert len(pj["activity"]) >= 4
    assert client.get("/api/admin/users/nobody@example.com", headers=H).status_code == 404

    models = client.get("/api/admin/models", headers=H).json()
    assert models["total"] == 3
    assert client.get("/api/admin/models?q=alice", headers=H).json()["total"] == 2
    assert client.get("/api/admin/models?status=training", headers=H).json()["total"] == 1
    runs = client.get("/api/admin/runs", headers=H).json()
    assert runs["total"] == 2 and runs["runs"][0]["status"] == "completed"
    datasets = client.get("/api/admin/datasets", headers=H).json()
    assert datasets["total"] == 2
    feedback = client.get("/api/admin/feedback", headers=H).json()
    assert feedback["total"] == 1 and feedback["feedback"][0]["owner_email"] == "alice@example.com"
    act = client.get("/api/admin/activity?email=alice@example.com", headers=H).json()
    assert act["total"] >= 5
    assert all(e["email"] == "alice@example.com" for e in act["activity"])
    act_cat = client.get("/api/admin/activity?category=feedback", headers=H).json()
    assert act_cat["total"] == 1

    # exports
    for kind, needle in (("users", "alice@example.com"), ("models", "alice-bot"), ("runs", "mod-alice-ready"),
                         ("datasets", "alice-bot"), ("feedback", "dark mode")):
        r = client.get(f"/api/admin/export?type={kind}", headers=H)
        assert r.status_code == 200, kind
        assert r.headers["content-type"].startswith("text/csv")
        assert needle.encode() in r.content
        assert 'attachment; filename="kaveri-' in r.headers["content-disposition"]
    assert client.get("/api/admin/export?type=nope", headers=H).status_code == 422
    # private model weight download intentionally disabled in Admin CRM (DPDP data minimization)
    dl = client.get("/api/admin/models/mod-alice-ready/download", headers=H)
    assert dl.status_code == 403
    assert client.get("/api/admin/models/mod-alice-ready/download").status_code == 401
    assert client.get("/api/admin/models/no-such-model/download", headers=H).status_code == 403
    # secret-free database diagnostic endpoint
    assert client.get("/api/admin/diagnostics").status_code == 401
    diag = client.get("/api/admin/diagnostics", headers=H)
    assert diag.status_code == 200
    dj = diag.json()["db_diagnostic"]
    assert dj["status"] == "status_unavailable" and bool(dj["last_checked_at"])


def test_workspace_profile_endpoint(crm):
    client, db_mod, _tdir = crm
    alice_tok = _register(client, "carol@example.com", "Carol Co")
    bob_tok = _register(client, "dave@example.com", "Dave Co")
    _seed(db_mod, "carol@example.com", "mod-carol", "carol-bot", status="ready")
    # direct local callers may use the workspace token-free (dev mode); remote callers must authenticate
    remote = TestClient(client.app, client=("203.0.113.9", 50001))
    assert remote.get("/api/ws/profile").status_code == 401
    ah = {"Authorization": f"Bearer {alice_tok}"}
    bh = {"Authorization": f"Bearer {bob_tok}"}
    p1 = client.get("/api/ws/profile", headers=ah)
    assert p1.status_code == 200, p1.text
    d = p1.json()
    assert d["user"]["email"] == "carol@example.com"
    assert d["user"]["org"] == "Carol Co"
    assert d["counts"]["models_trained"] == 1
    assert d["counts"]["training_runs"] == 1
    assert len(d["models"]) == 1
    m = d["models"][0]
    assert m["name"] == "carol-bot" and m["weights"] == 1 and m["files"] == 2 and m["artifact_present"] is True
    assert d["training_runs"][0]["status"] == "completed" and d["training_runs"][0]["model_id"] == "mod-carol"
    assert len(d["datasets"]) == 1
    # bob must not see carol's model
    d2 = client.get("/api/ws/profile", headers=bh).json()
    assert d2["user"]["email"] == "dave@example.com"
    assert d2["models"] == [] and d2["counts"]["models_trained"] == 0
    # feedback count in profile
    fb = client.post("/api/ws/feedback", headers=ah, json={"kind": "idea", "message": "Profile feedback count", "page": "profile"})
    assert fb.status_code in (200, 201), fb.text
    d3 = client.get("/api/ws/profile", headers=ah).json()
    assert d3["counts"]["feedback"] == 1 and len(d3["feedback"]) == 1




def test_admin_session_tokens_are_fresh_and_short_lived(crm):
    """Every sign-in mints a new signed admin session token; base token never leaks; expiry enforced."""
    client, _db, _tdir = crm
    # no credential -> cannot mint
    assert client.post("/api/admin/session").status_code == 401
    assert client.post("/api/admin/session", headers={"X-Admin-Token": "wrong"}).status_code in (401, 403)
    # bootstrap token -> fresh temp token #1
    s1 = client.post("/api/admin/session", headers=_admin_headers())
    assert s1.status_code == 200, s1.text
    j1 = s1.json()
    assert j1["ok"] is True and j1["token_type"] == "admin_session"
    assert j1["token"].startswith("kavadm.v1.")
    assert j1["viewer"] == ADMIN_EMAIL
    assert j1["expires_in"] == 8 * 3600
    assert j1["expires_at"]
    assert ADMIN_TOKEN not in s1.text, "bootstrap token must never be echoed back"
    # a second login gets a different token (new jti) with its own expiry
    j2 = client.post("/api/admin/session", headers=_admin_headers()).json()
    assert j2["token"] != j1["token"] and j2["jti"] != j1["jti"]
    # temp token authenticates everything, including downloads
    th = {"Authorization": "Bearer " + j1["token"]}
    assert client.get("/api/admin/overview", headers=th).status_code == 200
    info = client.get("/api/admin/session", headers=th).json()
    assert info["via"] == "admin_session" and info["expires_at"] and info["bootstrap"] is False
    assert client.get("/api/admin/users", headers=th).status_code == 200
    # tampered token is rejected
    bad = j1["token"][:-4] + ("aaaa" if not j1["token"].endswith("aaaa") else "bbbb")
    assert client.get("/api/admin/overview", headers={"Authorization": "Bearer " + bad}).status_code == 401
    # expired token is rejected
    adm = sys.modules["admin_crm_router"]
    expired = adm.mint_admin_session(ADMIN_EMAIL, ttl_seconds=-10)
    assert client.get("/api/admin/overview", headers={"Authorization": "Bearer " + expired["token"]}).status_code == 401
    # the static bootstrap token still works for CLI/API compatibility
    assert client.get("/api/admin/overview", headers=_admin_headers()).status_code == 200
    # admin account -> exchange its login JWT for a fresh temporary admin session
    owner_tok = _register(client, ADMIN_EMAIL, "Owner")
    s3 = client.post("/api/admin/session", headers={"Authorization": f"Bearer {owner_tok}"})
    assert s3.status_code == 200, s3.text
    assert client.get("/api/admin/overview", headers={"Authorization": "Bearer " + s3.json()["token"]}).status_code == 200
    # ordinary account cannot mint an admin session
    plain = _register(client, "plain-mint@example.com", "Plain")
    assert client.post("/api/admin/session", headers={"Authorization": f"Bearer {plain}"}).status_code == 403


def test_admin_crm_supabase_merge_and_dpdp_privacy(crm, monkeypatch: pytest.MonkeyPatch):
    client, _db, _tdir = crm
    adm = sys.modules["admin_crm_router"]
    monkeypatch.setenv("KAVERI_SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("KAVERI_SUPABASE_SERVICE_ROLE_KEY", "srv-test-key")

    fake_tables = {
        "profiles": [
            {"id": "uid-1", "email": "remote@example.com", "full_name": "Remote Org", "onboarding_done": True, "created_at": "2026-12-18T10:00:00Z", "updated_at": "2026-12-19T06:00:00Z"}
        ],
        "projects": [
            {"id": "proj-sb-1", "owner_id": "uid-1", "name": "Cloud Bot", "status": "active", "created_at": "2026-12-18T10:05:00Z"}
        ],
        "datasets": [
            {"id": "ds-sb-1", "owner_id": "uid-1", "project_id": "proj-sb-1", "name": "faq.csv", "source": "upload", "hf_dataset_id": "custom/faq.csv", "row_count": 42, "size_bytes": 4096, "created_at": "2026-12-18T10:10:00Z"}
        ],
        "training_jobs": [
            {"id": "job-sb-1", "owner_id": "uid-1", "project_id": "proj-sb-1", "config_id": "cfg-sb-1", "dataset_id": "ds-sb-1", "status": "succeeded", "error": None, "gate_results": {"base_model_id": "Qwen/Qwen2.5-0.5B-Instruct", "method": "QLORA", "kaggle_ref": "rem/k-1"}, "started_at": "2026-12-18T10:20:00Z", "finished_at": "2026-12-18T10:40:00Z", "created_at": "2026-12-18T10:20:00Z"}
        ],
        "model_configurations": [
            {"id": "cfg-sb-1", "owner_id": "uid-1", "project_id": "proj-sb-1", "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct", "method": "qlora", "epochs": 3, "extra": {"custom_model_name": "remote-faq-bot", "hf_repo_id": "rem/remote-faq-bot"}, "created_at": "2026-12-18T10:15:00Z"}
        ],
        "evaluation_results": [
            {"id": "eval-sb-1", "owner_id": "uid-1", "job_id": "job-sb-1", "created_at": "2026-12-18T10:45:00Z"}
        ],
        "user_credentials": [
            {"owner_id": "uid-1", "hf_username": "remhf", "kaggle_username": "remkg", "updated_at": "2026-12-18T10:02:00Z", "hf_secret_id": "hf_secret_SHOULD_NOT_LEAK"}
        ],
        "audit_records": [
            {"id": "aud-1", "owner_id": None, "action": "BETA_FEEDBACK", "entity": "beta_feedback", "entity_id": "fb-1", "meta": {"rating": 5, "role": "founder", "feature_request": "Love the flow", "display_name": "Riya", "raw_prompt_secret": "SHOULD_NOT_LEAK"}, "created_at": "2026-12-19T05:00:00Z"},
            {"id": "aud-2", "owner_id": "uid-1", "action": "VAULT_DISCONNECT", "entity": "vault", "entity_id": "v-1", "meta": {"provider": "kaggle", "password_hash": "HASH_SHOULD_NOT_LEAK"}, "created_at": "2026-12-19T05:10:00Z"},
        ],
    }

    requested_selects = []

    def fake_get_rows(_url, _key, table, select, order="", limit=500):
        requested_selects.append((table, select))
        return fake_tables.get(table, []), True, ""

    monkeypatch.setattr(adm, "_sb_get_rows", fake_get_rows)
    monkeypatch.setattr(adm, "_sb_beta_metrics", lambda _u: {"ok": True, "zero_fabricated_counts": True, "total_beta_signups": 1, "total_feedback_submissions": 1, "avg_rating": 5.0, "bug_reports_count": 0})

    H = _admin_headers()
    ov = client.get("/api/admin/overview", headers=H)
    assert ov.status_code == 200
    oj = ov.json()
    assert oj["storage_mode"] == "supabase_postgres_durable"
    assert oj["db_diagnostic"]["status"] == "connected"
    assert bool(oj["db_diagnostic"]["last_checked_at"])
    assert oj["dpdp_compliance"]["vault_encrypted"] is True
    assert oj["cloud_beta"]["total_beta_signups"] == 1
    assert oj["kpis"]["users_total"] == 1
    assert oj["kpis"]["datasets_total"] == 1 and oj["kpis"]["dataset_rows"] == 42
    assert oj["kpis"]["runs_completed"] == 1
    assert oj["kpis"]["feedback_total"] == 1
    assert oj["providers_connected"].get("huggingface") == 1
    assert oj["providers_connected"].get("kaggle") == 1

    # Verify strict non-secret projection on user_credentials
    cred_sel = next(s for t, s in requested_selects if t == "user_credentials")
    assert "secret" not in cred_sel and "token" not in cred_sel

    for ep in ("/api/admin/overview", "/api/admin/users", "/api/admin/datasets", "/api/admin/runs", "/api/admin/feedback", "/api/admin/activity", "/api/admin/export?type=users"):
        txt = client.get(ep, headers=H).text
        for forbidden in ("hf_secret_", "password_hash", "raw_prompt_secret", "SHOULD_NOT_LEAK"):
            assert forbidden not in txt, f"{forbidden} leaked in {ep}"
