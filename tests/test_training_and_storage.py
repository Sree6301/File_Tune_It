"""Verification suite for Kaveri AI V4 3-Move End-User Studio & Serverless API Vault."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import uuid
import zipfile

import nbformat
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
V4_APP_PATH = ROOT / "app" / "main.py"
V4_PUB = ROOT / "public"
V4_BACKEND = ROOT / "kaveri_core"

for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME",
           "KAVERI_SUPABASE_URL", "KAVERI_SUPABASE_PUBLISHABLE_KEY", "KAVERI_SUPABASE_ANON_KEY"):
    os.environ.pop(_k, None)


def _load_v4_app(tmp_dir: pathlib.Path):
    os.environ["KAVERI_SERVERLESS_TMP"] = "1"
    os.environ["KAVERI_DB_PATH"] = str(tmp_dir / "v4_test.db")
    os.environ["KAVERI_CONNECTORS_DB"] = str(tmp_dir / "v4_conn.db")
    os.environ["KAVERI_USERS_WORKSPACE_ROOT"] = str(tmp_dir / "users_ws")
    os.environ["KAVERI_V3_OUTPUTS_DIR"] = str(tmp_dir / "outputs")
    os.environ["KAVERI_LOCAL_SETUP_ROOT"] = str(tmp_dir / "local_setup")
    os.environ["KAVERI_VAULT_KEY"] = Fernet.generate_key().decode("ascii")

    for modname in ("app.middleware", "session_refresh", "connectors_vault", "db", "v3_autopilot", "v3_router", "v3_enduser_service", "v4_cloud_store", "v4_clean_app_mod"):
        sys.modules.pop(modname, None)

    spec = importlib.util.spec_from_file_location("v4_clean_app_mod", str(V4_APP_PATH))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app, mod.db, mod.v3_autopilot, sys.modules["connectors_vault"], mod.v3_router.v3_enduser_service if hasattr(mod.v3_router, "v3_enduser_service") else sys.modules["v3_enduser_service"], sys.modules["v4_cloud_store"]


@pytest.fixture()
def v4_client(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KAVERI_ADMIN_TOKEN", "v4-test-admin-secret-9999")
    monkeypatch.delenv("KAVERI_ADMIN_EMAILS", raising=False)
    app, db_mod, ap_mod, vault_mod, svc_mod, cloud_mod = _load_v4_app(tmp_path)
    ap_mod.ensure_tables()
    app.include_router(sys.modules["v3_router"].router)  # these tests also cover storage behind unserved routes
    return TestClient(app, client=("127.0.0.1", 50022)), db_mod, ap_mod, vault_mod, svc_mod, cloud_mod, tmp_path


def test_v4_serverless_vault_cookie_isolation_and_recovery(v4_client, monkeypatch: pytest.MonkeyPatch):
    _client, _db, _ap, vault_mod, _svc, _cloud, tmp_path = v4_client
    alice = "alice@example.com"
    bob = "bob@example.com"

    # Save encrypted record and build HttpOnly fallback cookie
    vault_mod.save(alice, "huggingface", {"token": "hf_alice_token_123456"}, {"username": "alice_hf"}, "hf_a...3456", "verified", "ok")
    cookie_blob = vault_mod.encrypt_cookie_record(
        alice,
        "huggingface",
        {"token": "hf_alice_token_123456"},
        {"username": "alice_hf"},
        "hf_a...3456",
        "verified",
        "Connected as @alice_hf",
    )

    # Simulate fresh serverless container with an empty SQLite connectors DB
    monkeypatch.setenv("KAVERI_CONNECTORS_DB", str(tmp_path / "v4_conn_fresh_container.db"))
    assert vault_mod.get_secret(alice, "huggingface") is None

    # Cookie restores Alice's encrypted credentials on the new container
    tok = vault_mod.set_request_cookies({vault_mod.COOKIE_NAMES["huggingface"]: cookie_blob})
    try:
        rec_alice = vault_mod.get_secret(alice, "huggingface")
        assert rec_alice == {"token": "hf_alice_token_123456"}
        listed = vault_mod.list_for(alice)
        assert len(listed) == 1 and listed[0]["meta"]["username"] == "alice_hf"
        assert "token" not in json.dumps(listed[0])

        # Tenant isolation: Bob MUST NEVER decrypt Alice's cookie
        assert vault_mod.get_secret(bob, "huggingface") is None
        assert vault_mod.list_for(bob) == []
    finally:
        vault_mod.reset_request_cookies(tok)


def test_v4_full_3move_api_workflow_and_erasure(v4_client):
    client, db_mod, _ap, _vault, _svc, _cloud, _tmp = v4_client
    tag = uuid.uuid4().hex[:6]
    email = f"v4studio_{tag}@example.com"

    reg = client.post("/api/v3/auth/register", json={"email": email, "password": "Password123!", "org": "Priya"})
    assert reg.status_code == 201, reg.text
    hdr = {"Authorization": f"Bearer {reg.json()['token']}"}

    # Negative vault checks reject invalid inputs cleanly (422)
    assert client.post("/api/v3/vault/huggingface", headers=hdr, json={"token": "bad_tok"}).status_code == 422
    assert client.post("/api/v3/vault/kaggle", headers=hdr, json={"username": "", "key": "short"}).status_code == 422

    # Move 1A: Starter models discovery
    sm = client.get("/api/v3/models/starter", headers=hdr)
    assert sm.status_code == 200 and len(sm.json()["models"]) >= 3
    chosen_base = "Qwen/Qwen2.5-1.5B-Instruct"

    # Project creation
    pr = client.post("/api/v3/projects", headers=hdr, json={"name": f"Support {tag}", "task_type": "customer_support"})
    assert pr.status_code == 201
    proj_id = pr.json()["project"]["id"]

    # Move 1B: Dataset upload + preview + PII cleaning
    csv_bytes = (
        "instruction,output\n"
        "Where is support?,Email help@merchant-example.com or call 555-202-3344.\n"
        "Store hours?,Open daily 9 AM to 8 PM.\n"
        "Shipping time?,Ships within 2 business days.\n"
        "Refund policy?,14-day easy returns.\n"
    ).encode("utf-8")
    up = client.post(
        "/api/v3/datasets/upload",
        headers=hdr,
        files={"file": ("store.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"project_id": proj_id},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["dataset"]["id"]

    cl = client.post(f"/api/v3/datasets/{ds_id}/validate-clean", headers=hdr)
    assert cl.status_code == 200
    assert cl.json()["dataset"]["status"] == "cleaned"
    assert cl.json()["dataset"]["pii_redacted"] >= 1

    pv = client.get(f"/api/v3/datasets/{ds_id}/preview?limit=5", headers=hdr)
    assert pv.status_code == 200 and len(pv.json()["preview_rows"]) >= 3

    # Move 2: Gate 1 preflight & AST-validated notebook export
    pf = client.post(
        "/api/v3/training/preflight",
        headers=hdr,
        json={"project_id": proj_id, "dataset_id": ds_id, "base_model_id": chosen_base, "output_model_name": f"helper-{tag}", "preset": "balanced"},
    )
    assert pf.status_code == 200 and pf.json()["fits_free_t4"] is True

    nb = client.post(
        "/api/v3/training/notebook",
        headers=hdr,
        json={"project_id": proj_id, "dataset_id": ds_id, "base_model_id": chosen_base, "output_model_name": f"helper-{tag}", "developer_name": f"Org{tag}", "preset": "balanced", "kind": "auto"},
    )
    assert nb.status_code == 200
    nb_obj = nbformat.reads(nb.text, as_version=4)
    assert len(nb_obj.cells) >= 3
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb_obj.cells)
    assert f"CUSTOM_MODEL_NAME = 'helper-{tag}'" in nb_src
    assert f"DEVELOPER_NAME = 'Org{tag}'" in nb_src

    # Move 2 -> Move 3: Auto Build honors chosen base_model_id and asks permission when cloud keys absent
    ab = client.post(
        "/api/v3/autopilot/auto-build",
        headers=hdr,
        data={"dataset_id": ds_id, "base_model_id": chosen_base, "output_name": f"My Helper {tag}", "style": "balanced", "project_id": proj_id},
    )
    assert ab.status_code == 201, ab.text
    run_obj = ab.json()["run"]
    assert run_obj["base_model_id"] == chosen_base
    assert run_obj["status"] == "needs_user_action"

    # Move 3C: Register model, fetch Model Card, download SHA-256 verified ZIP
    mr = client.post(
        "/api/v3/models/register",
        headers=hdr,
        json={"name": f"helper-{tag}", "base_model_id": chosen_base, "project_id": proj_id},
    )
    assert mr.status_code == 201
    mod_id = mr.json()["model"]["id"]
    assert client.get(f"/api/v3/models/{mod_id}/card", headers=hdr).status_code == 200
    zp = client.get(f"/api/v3/models/{mod_id}/download", headers=hdr)
    assert zp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zp.content)) as zf:
        names = set(zf.namelist())
        assert {"README.md", "Modelfile", "sha256_manifest.json"}.issubset(names)

    # Activity tracking recorded operations
    act = client.get("/api/v3/activity", headers=hdr)
    assert act.status_code == 200 and len(act.json()["events"]) >= 3

    # Account deletion clears user records + vault cookies
    del_res = client.delete("/api/v3/auth/account", headers=hdr)
    assert del_res.status_code == 200
    assert "kaveri_v4_vhf=" in (del_res.headers.get("set-cookie") or "")
    with db_mod.get_db() as conn:
        for tbl, col in (("v3_activity", "owner_email"), ("v3_autopilot_runs", "owner_email"), ("v3_models", "owner_email")):
            assert conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE {col}=?", (email,)).fetchone()[0] == 0


def test_v4_cloud_store_cross_container_hydration(v4_client, monkeypatch: pytest.MonkeyPatch):
    client, db_mod, ap_mod, _vault, svc_mod, cloud_mod, tmp_path = v4_client
    tag = uuid.uuid4().hex[:6]
    email = f"v4cloud_{tag}@example.com"

    # In-memory cloud store keyed by (email, bucket, item_id) simulating Supabase Storage RLS
    mem_store: dict[tuple[str, str, str], dict] = {}
    monkeypatch.setattr(cloud_mod, "is_active", lambda em: True)
    monkeypatch.setattr(
        cloud_mod,
        "put",
        lambda em, bucket, item_id, payload: mem_store.__setitem__((em.strip().lower(), bucket, item_id), json.loads(json.dumps(payload))) or True,
    )
    monkeypatch.setattr(
        cloud_mod,
        "get",
        lambda em, bucket, item_id: json.loads(json.dumps(mem_store[(em.strip().lower(), bucket, item_id)]))
        if (em.strip().lower(), bucket, item_id) in mem_store
        else None,
    )
    monkeypatch.setattr(
        cloud_mod,
        "list_bucket",
        lambda em, bucket, limit=30: [
            json.loads(json.dumps(v)) for (e, b, _i), v in mem_store.items() if e == em.strip().lower() and b == bucket
        ][:limit],
    )

    def _fake_delete(em: str, bucket: str = "", item_id: str = "") -> bool:
        e_low = em.strip().lower()
        for k in [k for k in mem_store if k[0] == e_low and (not bucket or k[1] == bucket) and (not item_id or k[2] == item_id)]:
            mem_store.pop(k, None)
        return True

    monkeypatch.setattr(cloud_mod, "delete", _fake_delete)

    # Container 1: register user, create project, upload CSV & clean PII
    reg = client.post("/api/v3/auth/register", json={"email": email, "password": "Password123!", "org": "Priya"})
    assert reg.status_code == 201
    hdr = {"Authorization": f"Bearer {reg.json()['token']}"}

    pr = client.post("/api/v3/projects", headers=hdr, json={"name": f"Cloud Proj {tag}", "task_type": "qa_assistant"})
    assert pr.status_code == 201
    proj_id = pr.json()["project"]["id"]

    csv_bytes = (
        "instruction,output\n"
        "Support contact?,Email help@merchant-example.com.\n"
        "Hours?,Open 9 AM to 5 PM.\n"
        "Refunds?,14 days.\n"
    ).encode("utf-8")
    up = client.post(
        "/api/v3/datasets/upload",
        headers=hdr,
        files={"file": ("store.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"project_id": proj_id},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset"]["id"]
    cl = client.post(f"/api/v3/datasets/{ds_id}/validate-clean", headers=hdr)
    assert cl.status_code == 200 and cl.json()["dataset"]["status"] == "cleaned"

    # Simulate Container 2: wipe/swap DB_PATH + USERS_WORKSPACE_ROOT to brand-new empty storage
    c2_dir = tmp_path / "container_2"
    c2_dir.mkdir(parents=True, exist_ok=True)
    c2_db = str(c2_dir / "v4_c2.db")
    c2_ws = c2_dir / "users_ws"
    monkeypatch.setenv("KAVERI_DB_PATH", c2_db)
    monkeypatch.setenv("KAVERI_USERS_WORKSPACE_ROOT", str(c2_ws))
    db_mod.DB_PATH = c2_db
    svc_mod.USERS_WORKSPACE_ROOT = c2_ws
    ap_mod._ready_key = ""
    db_mod.init_db()
    ap_mod.ensure_tables()

    chosen_base = "Qwen/Qwen2.5-1.5B-Instruct"

    # Container 2 must seamlessly hydrate Project + Dataset and return 200/201 (zero 404s!)
    pf = client.post(
        "/api/v3/training/preflight",
        headers=hdr,
        json={"project_id": proj_id, "dataset_id": ds_id, "base_model_id": chosen_base, "output_model_name": f"c2-ai-{tag}", "preset": "balanced"},
    )
    assert pf.status_code == 200 and pf.json()["dataset_cleaned"] is True

    nb = client.post(
        "/api/v3/training/notebook",
        headers=hdr,
        json={"project_id": proj_id, "dataset_id": ds_id, "base_model_id": chosen_base, "output_model_name": f"c2-ai-{tag}", "preset": "balanced", "kind": "auto"},
    )
    assert nb.status_code == 200
    assert len(nbformat.reads(nb.text, as_version=4).cells) >= 3

    ab = client.post(
        "/api/v3/autopilot/auto-build",
        headers=hdr,
        data={"dataset_id": ds_id, "base_model_id": chosen_base, "output_name": f"C2 AI {tag}", "style": "balanced", "project_id": proj_id},
    )
    assert ab.status_code == 201 and ab.json()["run"]["base_model_id"] == chosen_base

    mr = client.post(
        "/api/v3/models/register",
        headers=hdr,
        json={"name": f"c2-ai-{tag}", "base_model_id": chosen_base, "project_id": proj_id},
    )
    assert mr.status_code == 201
    mod_id = mr.json()["model"]["id"]

    # Simulate Container 3 empty workspace when downloading verified SHA-256 ZIP
    c3_dir = tmp_path / "container_3"
    c3_dir.mkdir(parents=True, exist_ok=True)
    c3_db = str(c3_dir / "v4_c3.db")
    c3_ws = c3_dir / "users_ws"
    db_mod.DB_PATH = c3_db
    svc_mod.USERS_WORKSPACE_ROOT = c3_ws
    ap_mod._ready_key = ""
    db_mod.init_db()
    ap_mod.ensure_tables()

    zp = client.get(f"/api/v3/models/{mod_id}/download", headers=hdr)
    assert zp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zp.content)) as zf:
        assert {"README.md", "Modelfile", "sha256_manifest.json"}.issubset(set(zf.namelist()))

    # Account deletion erases cloud blobs cleanly
    assert client.delete("/api/v3/auth/account", headers=hdr).status_code == 200
    assert not [k for k in mem_store if k[0] == email]


# ---------------------------------------------------------------------------
# Regression tests for defects found in the deployed Vercel bundle.
# They live here (rather than in their own module) so they reuse this file's
# app loader: a second loader would re-import the bundle app, and that module
# permanently strips HF_TOKEN / KAGGLE_* from os.environ, which broke unrelated
# tests when the whole suite ran together.
# ---------------------------------------------------------------------------


def test_bundle_blocks_unknown_paths_and_traversal(v4_client):
    client = v4_client[0]
    assert client.get("/definitely-not-here.html").status_code == 404
    for candidate in ("/../etc/passwd", "/..%2f..%2fetc%2fpasswd", "/.env"):
        assert client.get(candidate).status_code in (400, 404), candidate


def test_bundle_health_hides_host_details(v4_client):
    client = v4_client[0]
    r = client.get("/api/v3/health")
    assert r.status_code == 200
    body = r.json()
    assert "active_run_dir" not in body
    ollama = body.get("ollama") or {}
    assert "executable" not in ollama
    assert "installed_models" not in ollama
    assert "endpoint" not in ollama
    assert isinstance(ollama.get("model_count"), int)


def test_bundle_uploads_accept_advertised_formats(v4_client):
    """The file input lists pdf/xlsx/tsv; the API used to reject them with 422."""
    client = v4_client[0]
    email = f"bundle.formats.{uuid.uuid4().hex[:8]}@example.com"
    r = client.post("/api/v3/auth/register",
                    json={"email": email, "password": "BundleFormats!2026", "org": "Test"})
    assert r.status_code == 201, r.text[:200]
    hdr = {"Authorization": f"Bearer {r.json()['token']}"}

    tsv = b"question\tanswer\nDo you ship abroad\tYes, to twelve countries.\nIs there a warranty\tTwelve months from delivery.\n"
    r = client.post("/api/v3/datasets/upload", headers=hdr,
                    files={"file": ("sample.tsv", tsv)}, data={"project_id": ""})
    assert r.status_code == 201, r.text[:200]
    assert (r.json().get("dataset") or {}).get("row_count") == 2

    r = client.post("/api/v3/datasets/upload", headers=hdr,
                    files={"file": ("evil.exe", b"MZ\x90\x00bogus")}, data={"project_id": ""})
    assert r.status_code == 422

    client.delete("/api/v3/auth/account", headers=hdr)


def test_notebooks_use_the_names_the_user_chose(v4_client):
    import v3_notebooks as nb

    for generate in (nb.generate_auto_notebook, nb.generate_manual_notebook):
        book = generate({"output_model_name": "KaveriAuditBot", "developer_name": "KaveriTester"})
        source = "\n".join("".join(c.get("source", [])) for c in book.get("cells", []))
        assert "CUSTOM_MODEL_NAME = 'KaveriAuditBot'" in source
        assert "DEVELOPER_NAME = 'KaveriTester'" in source


# ---------------------------------------------------------------------------
# V4 last-mile: embedded dataset rows (G1) + Kaggle outputs / model (G2)
# ---------------------------------------------------------------------------
def _insert_run(db_mod, owner, run_id, status="completed", kref="kuser/kaveri-demo-slug"):
    db_mod.init_db()
    with db_mod.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_training_runs (id, owner_email, project_id, dataset_id, base_model_id, output_model_name, preset, config_json, compute_target, kaggle_kernel_ref, status, progress, error_message, logs_json, artifacts_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, owner, "", "ds-x", "Qwen/Qwen2.5-0.5B-Instruct", "DemoModel", "quick", "{}", "kaggle_t4", kref, status, 45 if status == "running" else 100, "", "[]", "{}", "2026-12-18T00:00:00Z", "2026-12-18T00:00:00Z"),
        )


def _fake_kaggle(svc_mod, monkeypatch, calls):
    class _Resp:
        def __init__(self, code, body):
            self.status_code = code
            self.content = body if isinstance(body, bytes) else body.encode("utf-8")
            self._json = None if isinstance(body, bytes) else json.loads(body)

        def json(self):
            return self._json

    def fake_get(url, **kw):
        calls.append(url)
        if "kernels/status" in url:
            return _Resp(200, json.dumps({"status": "complete"}))
        if "kernels/output" in url:
            return _Resp(200, json.dumps({
                "files": [
                    {"fileName": "output/model.safetensors", "url": "https://storage.example/w"},
                    {"fileName": "metrics.json", "url": "https://storage.example/m"},
                ],
                "log": "Epoch 1/1 done\nSaved merged weights to ./kaveri_final",
                "nextPageToken": "",
            }))
        if url.endswith("/w"):
            return _Resp(200, b"WEIGHTS" * 600)
        if url.endswith("/m"):
            return _Resp(200, b'{"eval_loss": 0.42}')
        return _Resp(404, b"missing")

    monkeypatch.setattr(svc_mod, "_user_kaggle_creds", lambda o: ("kuser", "fake-key"))
    monkeypatch.setattr(svc_mod, "_kaggle_auth", lambda u, k: ({"Authorization": "Bearer x"}, None))
    monkeypatch.setattr(svc_mod.requests, "get", fake_get)


def test_auto_notebook_embeds_uploaded_dataset_rows(v4_client, tmp_path):
    pytest.importorskip("datasets")  # the generated notebook imports it
    _client, _db, _ap, _vault, svc_mod, _cloud, _tdir = v4_client
    nb_mod = sys.modules["v3_notebooks"]
    rows = [{"instruction": f"Question {i}: what is item {i}?", "input": "", "output": f"Item {i} is the detailed answer."} for i in range(25)]
    nb = nb_mod.generate_auto_notebook({"custom_rows": rows, "output_model_name": "DemoModel", "base_model": "Qwen/Qwen2.5-0.5B-Instruct"})
    embedded = ["".join(c.get("source") or []) for c in nb["cells"] if "Embedded dataset from Kaveri Studio" in "".join(c.get("source") or [])]
    assert embedded, "uploaded rows must be embedded in the notebook"
    work = tmp_path / "kernel"
    work.mkdir()
    (work / "step4.py").write_text(embedded[0], encoding="utf-8")
    res = subprocess.run([sys.executable, "step4.py"], cwd=work, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr[-500:]
    train_rows = [l for l in (work / "kaveri_data" / "kaveri_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [l for l in (work / "kaveri_data" / "kaveri_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train_rows) + len(val_rows) == 25
    assert len(train_rows) >= 1 and len(val_rows) >= 1
    assert "Loaded embedded Kaveri dataset" in res.stdout
    plain = nb_mod.generate_auto_notebook({"output_model_name": "Plain", "base_model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert not any("Embedded dataset from Kaveri Studio" in "".join(c.get("source") or []) for c in plain["cells"])


def test_dataset_rows_for_training_extracts_cleaned_jsonl(v4_client, tmp_path):
    _client, _db, _ap, _vault, svc_mod, _cloud, _tdir = v4_client
    f = tmp_path / "cleaned.jsonl"
    f.write_text(
        json.dumps({"instruction": "Q1 prompt long enough", "input": "extra context", "output": "A1 detailed answer"}) + "\n"
        + "not-json\n"
        + json.dumps({"instruction": "short", "output": ""}) + "\n",
        encoding="utf-8",
    )
    rows = svc_mod._dataset_rows_for_training("x@example.com", {"cleaned_path": str(f)})
    assert rows == [{"instruction": "Q1 prompt long enough\n\nextra context", "input": "", "output": "A1 detailed answer"}]


def test_kaggle_outputs_fetched_and_model_registered(v4_client, monkeypatch):
    _client, db_mod, _ap, _vault, svc_mod, _cloud, _tdir = v4_client
    owner = "lastmile@example.com"
    run_id = "run-lastmile0001"
    _insert_run(db_mod, owner, run_id)
    calls = []
    _fake_kaggle(svc_mod, monkeypatch, calls)
    rec = svc_mod._fetch_run_outputs_and_register(owner, run_id)
    arts = rec["artifacts"]
    assert arts["weights"] == ["output/model.safetensors"]
    assert sorted(f["name"] for f in arts["files"]) == ["metrics.json", "output/model.safetensors"]
    assert arts["model_id"], "trained model must be auto-registered"
    out_dir = pathlib.Path(arts["artifact_dir"])
    assert (out_dir / "output" / "model.safetensors").read_bytes() == b"WEIGHTS" * 600
    assert (out_dir / "kaggle_kernel.log").is_file()
    assert any("Fetched 2 Kaggle output file(s)" in (l.get("message") or "") for l in rec["logs"])
    model = svc_mod.get_model_record(owner, arts["model_id"])
    manifest = model.get("sha256_manifest") or {}
    assert "output/model.safetensors" in manifest and "README.md" in manifest and "Modelfile" in manifest
    n = len(calls)
    svc_mod._fetch_run_outputs_and_register(owner, run_id)
    assert len(calls) == n, "second fetch must be idempotent"
    assert len(svc_mod.list_models(owner)) == 1, "must not register duplicate models"


def test_poll_completed_run_fetches_outputs(v4_client, monkeypatch):
    _client, db_mod, _ap, _vault, svc_mod, _cloud, _tdir = v4_client
    owner = "poll@example.com"
    run_id = "run-poll00000001"
    _insert_run(db_mod, owner, run_id, status="running")
    calls = []
    _fake_kaggle(svc_mod, monkeypatch, calls)
    rec = svc_mod.poll_training_run(owner, run_id)
    assert rec["status"] == "completed"
    assert rec["artifacts"].get("files"), "completed poll must fetch outputs"
    assert rec["artifacts"].get("model_id"), "completed poll must auto-register the model"
