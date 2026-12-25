"""Keys, plans, payments and training runs, with Hugging Face, Kaggle and Razorpay replaced by stand-ins."""
import hashlib
import hmac
import importlib
import json
import pathlib
import re
import sys
import time

import nbformat
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

BACKEND = pathlib.Path(__file__).resolve().parents[1]
HF = "hf_" + "a" * 30
KG = "KGAT_" + "b" * 30
MODEL = {"id": "org/small-1B", "downloads": 10, "likes": 2, "params": 1_000_000_000, "license": "apache-2.0", "gated": False, "chat": True, "trainable": True, "problem": ""}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    for name in ("KAVERI_SUPABASE_URL", "KAVERI_SUPABASE_SERVICE_ROLE_KEY", "RENDER", "KAVERI_API_URL", "RENDER_EXTERNAL_URL", "KAVERI_PLAN_MONTHLY_LIMIT", "KAVERI_SUPABASE_PUBLISHABLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "KAVERI_ADMIN_TOKEN": "x" * 30, "KAVERI_VAULT_KEY": Fernet.generate_key().decode(), "KAVERI_DB_PATH": str(tmp_path / "k.db"), "KAVERI_WORKSPACE_DB": str(tmp_path / "w.db"),
        "KAVERI_CONNECTORS_DB": str(tmp_path / "c.db"), "KAVERI_USERS_WORKSPACE_ROOT": str(tmp_path / "u"), "OLLAMA_HOST": "http://127.0.0.1:9",
        "KAVERI_RAZORPAY_KEY_ID": "rzp_test_x", "KAVERI_RAZORPAY_KEY_SECRET": "pay-secret", "KAVERI_RAZORPAY_WEBHOOK_SECRET": "hook-secret",
    }.items():
        monkeypatch.setenv(name, value)
    core = str(BACKEND / "kaveri_core")
    for name, mod in list(sys.modules.items()):
        if name.startswith("app") and (name == "app" or name.startswith("app.")) or str(getattr(mod, "__file__", "") or "").startswith(core):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(core)
    app = importlib.import_module("app.main").app
    m = {n: importlib.import_module(n) for n in ("billing", "billing_store", "hf_account", "hf_models", "kaggle_account", "kaggle_jobs", "plans", "server_store", "training", "connectors_vault", "workspace_router")}
    monkeypatch.setattr(m["hf_account"], "check_token", lambda t: ("asha", True))
    monkeypatch.setattr(m["kaggle_account"], "identify", lambda key, username="": ("asha-k", key.strip()))
    monkeypatch.setattr(m["kaggle_account"], "gpu_quota", lambda u, k: {"available": True, "used_hours": 2.0, "total_hours": 30.0, "left_hours": 28.0, "resets_at": ""})
    monkeypatch.setattr(m["hf_models"], "details", lambda ref, token="": dict(MODEL))
    monkeypatch.setattr(m["hf_models"], "published", lambda repo, token: None)
    c = TestClient(app)

    def user(email, connect=True):
        head = {"Authorization": "Bearer " + c.post("/api/v3/auth/register", json={"email": email, "password": "long-enough-1"}).json()["token"]}
        if connect:
            assert c.post("/api/v3/vault/huggingface", json={"token": HF}, headers=head).status_code == 200
            assert c.post("/api/v3/vault/kaggle", json={"key": KG}, headers=head).json()["kaggle"]["username"] == "asha-k"
        return head

    def data(head, rows=40):
        text = "Customer Query,Agent Reply\n" + "".join(f"What does item {i} cost?,Item {i} costs {i * 10} rupees.\n" for i in range(rows))
        made = c.post("/api/v3/datasets/upload", files={"file": ("shop.csv", text.encode())}, headers=head)
        ds = made.json()["dataset"]["id"]
        done = c.post(f"/api/v3/datasets/{ds}/validate-clean", headers=head).json()
        assert done["dataset"]["row_count"] == rows and done["preview_rows"][0]["output"] == "Item 0 costs 0 rupees."
        return ds

    return type("World", (), {"c": c, "m": m, "user": staticmethod(user), "data": staticmethod(data), "patch": monkeypatch})


# ── keys and language models ────────────────────────────────────────────────
def test_hugging_face_runs_language_models_until_it_is_switched_off(world):
    w, head = world, world.user("a@example.com")
    ws = w.m["workspace_router"]
    w.patch.setattr(ws, "_cloud_models", lambda provider, base, key, timeout=20: ["openai/gpt-oss-20b"] if key == HF else [])
    rows = lambda: w.c.get("/api/ws/providers", headers=head).json()["providers"]["hf"]  # noqa: E731
    assert rows()["connected"] and ws._default_model("a@example.com") == "hf:openai/gpt-oss-20b"
    assert w.c.delete("/api/ws/providers/hf", headers=head).status_code == 200
    assert not rows()["connected"] and w.c.get("/api/v3/vault/status", headers=head).json()["huggingface"]["connected"]
    assert w.c.post("/api/ws/providers/hf/use-account", headers=head).status_code == 200 and rows()["connected"]


@pytest.mark.parametrize("status,body,words", [
    (403, "This authentication method does not have sufficient permissions to call Inference Providers", "Inference Providers"), (402, "exceeded your monthly included credits", "credit"),
    (429, "", "too many"), (404, "", "another model"),
])
def test_a_refusal_by_hugging_face_is_explained(world, status, body, words):
    assert words in world.m["hf_account"].explain_error(status, body)


def test_only_tokens_with_the_needed_rights_are_accepted(world):
    missing = world.m["hf_account"].missing_rights
    token = lambda **kw: {"auth": {"accessToken": kw}}  # noqa: E731
    assert not missing(token(role="write")) and missing(token(role="read"))
    assert missing(token(role="fineGrained", fineGrained={"global": ["inference.serverless.write"], "scoped": [{"permissions": ["repo.write"]}]})) == set()
    assert "repo.write" in missing(token(role="fineGrained", fineGrained={"scoped": [{"permissions": ["repo.read"]}]}))
    assert missing(token(role="fineGrained", fineGrained={"scoped": [{"permissions": ["repo.write"]}]})) == {"inference.serverless.write"}


def test_a_token_without_language_models_connects_and_can_be_checked_again(world):
    w = world
    w.patch.setattr(w.m["workspace_router"], "_cloud_models", lambda provider, base, key, timeout=20: ["openai/gpt-oss-20b"] if key == HF else [])
    w.patch.setattr(w.m["hf_account"], "check_token", lambda t: ("asha", False))
    head = w.user("b@example.com")
    chat_on = lambda: w.c.get("/api/ws/providers", headers=head).json()["providers"]["hf"]["connected"]  # noqa: E731
    entry = w.c.get("/api/v3/vault/status", headers=head).json()["huggingface"]
    assert entry["connected"] and entry["can_chat"] is False and not chat_on()
    refused = w.c.post("/api/ws/providers/hf/use-account", headers=head)
    assert refused.status_code == 422 and "Inference Providers" in refused.json()["detail"]
    w.patch.setattr(w.m["hf_account"], "check_token", lambda t: ("asha", True) if t == HF else ("", False))
    again = w.c.post("/api/v3/vault/huggingface", json={}, headers=head).json()["huggingface"]
    assert again["can_chat"] and again["username"] == "asha" and chat_on()


# ── training ────────────────────────────────────────────────────────────────
def body(ds, **kw):
    return {"base_model": "org/small-1B", "dataset_id": ds, "name": "shop-helper", "questions": ["What's \"new\"?"], **kw}


def test_plan_shows_memory_time_and_kaggle_hours(world):
    head = world.user("a@example.com")
    r = world.c.post("/api/train/plan", json=body(world.data(head)), headers=head).json()
    assert r["estimate"]["fits"] and r["estimate"]["memory_gb"] < 5 and r["kaggle"]["left_hours"] == 28.0 and r["rows_used"] == 40
    assert r["settings"]["epochs"] == 3 and r["settings"]["max_seq_len"] == 256
    bad = world.c.post("/api/train/plan", json=body(world.data(head), method="full", quantization="4bit"), headers=head)
    assert bad.status_code == 422 and "16-bit" in bad.json()["detail"]


def test_kaggle_run_from_start_to_checks(world):
    w, head = world, world.user("a@example.com")
    ds, sent = w.data(head), {}
    w.patch.setenv("RENDER_EXTERNAL_URL", "https://api.example.com")
    w.patch.setattr(w.m["kaggle_jobs"], "start", lambda u, k, slug, nb: sent.update(nb=nb) or f"{u}/{slug}")
    run = w.c.post("/api/train/runs", json=body(ds), headers=head).json()["run"]
    assert run["status"] == "queued" and run["repo"] == "asha/shop-helper" and run["settings"]["private"] is True

    book = nbformat.reads(sent["nb"], 4)
    nbformat.validate(book)
    code = [c.source for c in book.cells if c.cell_type == "code"]
    for source in code:
        compile(source, "cell", "exec")
    assert HF not in sent["nb"] and KG not in sent["nb"]
    space = {}
    exec(code[0], space)
    assert space["JOB"]["questions"] == ["What's \"new\"?"] and len(space["ROWS"]) == 40 and space["JOB"]["api_url"] == "https://api.example.com"

    ticket = space["JOB"]["ticket"]
    assert w.c.post("/api/train/token", json={"ticket": ticket}).json() == {"token": HF}
    assert w.c.post("/api/train/token", json={"ticket": ticket}).status_code == 403  # once only
    assert w.c.post("/api/train/token", json={"ticket": Fernet(Fernet.generate_key()).encrypt(b"{}").decode()}).status_code == 403

    live = {"status": "running", "phase": "training", "step": 4, "steps": 10, "points": [[1, 2.0], [4, 1.0]], "started": time.time() - 60, "elapsed": 60}
    w.patch.setattr(w.m["training"], "_progress", lambda repo, rid, token: dict(live))
    w.patch.setattr(w.m["kaggle_jobs"], "status", lambda u, k, ref: ("running", ""))
    seen = w.c.get(f"/api/train/runs/{run['id']}", headers=head).json()["run"]
    assert seen["status"] == "running" and seen["live"]["step"] == 4

    live.update(status="done", report={"test_loss_before": 2.0, "test_loss_after": 1.0, "rows_cut": 0, "samples": []})
    hub = {"repo": "asha/shop-helper", "url": "u", "private": True, "files": [{"name": "model.safetensors", "bytes": 5_000_000}], "has_weights": True}
    w.patch.setattr(w.m["hf_models"], "published", lambda repo, token: dict(hub))
    w.patch.setattr(w.m["hf_models"], "card_text", lambda repo, token: "# x\n## Limits\n")
    done = w.c.get(f"/api/train/runs/{run['id']}", headers=head).json()["run"]
    assert done["status"] == "done" and all(c["ok"] for c in done["checks"])
    changed = []
    w.patch.setattr(w.m["hf_models"], "set_private", lambda repo, token, private: changed.append((repo, private)))
    assert w.c.post(f"/api/train/runs/{run['id']}/sharing", json={"private": False}, headers=head).status_code == 200 and changed == [("asha/shop-helper", False)]
    w.patch.setattr(w.m["hf_models"], "card_text", lambda repo, token: "key " + HF)
    assert w.c.post(f"/api/train/runs/{run['id']}/sharing", json={"private": False}, headers=head).status_code == 422

    other = w.user("b@example.com")
    assert w.c.get(f"/api/train/runs/{run['id']}", headers=other).status_code in (403, 404)
    assert w.c.get(f"/api/train/runs/{run['id']}/file/notebook", headers=other).status_code in (403, 404)


def test_colab_run_gives_files_without_keys(world):
    head = world.user("a@example.com")
    run = world.c.post("/api/train/runs", json=body(world.data(head), target="colab"), headers=head).json()["run"]
    assert run["status"] == "waiting"
    for kind in ("notebook", "python", "compare"):
        r = world.c.get(f"/api/train/runs/{run['id']}/file/{kind}", headers=head)
        assert r.status_code == 200 and "shop-helper" in r.headers["content-disposition"] and HF not in r.text and "ticket\": \"g" not in r.text
        if kind == "python":
            compile(r.text, "train.py", "exec")


def test_a_failed_kaggle_run_says_why(world):
    w, head = world, world.user("a@example.com")
    w.patch.setattr(w.m["kaggle_jobs"], "start", lambda u, k, slug, nb: f"{u}/{slug}")
    run = w.c.post("/api/train/runs", json=body(w.data(head)), headers=head).json()["run"]
    w.patch.setattr(w.m["training"], "_progress", lambda *a: None)
    w.patch.setattr(w.m["kaggle_jobs"], "status", lambda *a: ("failed", ""))
    w.patch.setattr(w.m["kaggle_jobs"], "error_from_log", lambda *a: "ImportError: x")
    got = w.c.get(f"/api/train/runs/{run['id']}", headers=head).json()["run"]
    assert (got["status"], got["error"]) == ("failed", "ImportError: x")


def test_starting_is_refused_with_a_reason(world):
    w, head = world, world.user("a@example.com")
    ds = w.data(head)
    go = lambda **kw: w.c.post("/api/train/runs", json=body(ds, target="colab", **kw), headers=head)  # noqa: E731
    assert go(name="bad name!").status_code == 422 and go(name="a--b").status_code == 422
    w.patch.setattr(w.m["hf_models"], "published", lambda repo, token: {"files": []})
    assert go().status_code == 409
    w.patch.setattr(w.m["hf_models"], "details", lambda ref, token="": {**MODEL, "params": 8_000_000_000})
    assert "GB" in go(method="lora", quantization="16bit").json()["detail"]
    nobody = w.user("n@example.com", connect=False)
    assert "Connect your Hugging Face" in w.c.post("/api/train/runs", json=body(ds), headers=nobody).json()["detail"]


def test_kaggle_files_cannot_leave_their_folder(world, tmp_path):
    with pytest.raises(RuntimeError):
        world.m["kaggle_jobs"]._safe_path(tmp_path, "../../evil.txt")


# ── plans and payments ──────────────────────────────────────────────────────
class Razorpay:
    def __init__(self):
        self.payments = {}
        self.orders = 0

    def __call__(self, method, path, body=None):
        if path == "orders":
            self.orders += 1
            self.last = {"id": f"order_{self.orders:06d}", **body}
            return self.last
        return self.payments[path.split("/")[1]]

    def pay(self, order, number="pay_000001", **changes):
        self.payments[number] = {"id": number, "order_id": order["order_id"], "amount": order["amount"], "currency": "INR", "status": "captured", **changes}
        sign = hmac.new(b"pay-secret", f"{order['order_id']}|{number}".encode(), hashlib.sha256).hexdigest()
        return {"order_id": order["order_id"], "payment_id": number, "signature": sign}


@pytest.fixture()
def shop(world):
    bank = Razorpay()
    world.patch.setattr(world.m["billing"], "_call", bank)
    head = world.user("a@example.com", connect=False)
    world.bank, world.head = bank, head
    world.order = lambda plan: world.c.post("/api/billing/order", json={"plan": plan}, headers=head)
    world.verify = lambda p, h=head: world.c.post("/api/billing/verify", json=p, headers=h)
    world.me = lambda: world.c.get("/api/billing/me", headers=head).json()
    return world


def test_free_limits_are_enforced_and_paying_lifts_them(shop):
    make = lambda: shop.c.post("/api/ws/assistants", json={"name": "Shop"}, headers=shop.head).status_code  # noqa: E731
    assert [make() for _ in range(4)] == [200, 200, 200, 402]
    order = shop.order("plus").json()
    assert order["amount"] == 49_900
    paid = shop.verify(shop.bank.pay(order))
    assert paid.json()["plan"]["id"] == "plus" and make() == 200
    left = shop.me()["until"] - time.time()
    assert 29.9 * 86400 < left < 30.1 * 86400


def test_forged_wrong_and_foreign_payments_start_nothing(shop):
    order = shop.order("pro").json()
    good = shop.bank.pay(order)
    assert shop.verify({**good, "signature": "0" * 64}).status_code == 422
    assert shop.verify(shop.bank.pay(order, amount=100)).status_code == 422
    assert shop.verify(shop.bank.pay(order, status="failed")).status_code == 402
    assert shop.verify(shop.bank.pay(order), shop.user("b@example.com", connect=False)).status_code == 404
    assert shop.me()["plan"]["id"] == "free"
    assert shop.c.post("/api/billing/order", json={"plan": "free"}, headers=shop.head).status_code == 422


def test_a_payment_counts_once_even_if_reported_twice(shop):
    order = shop.order("plus").json()
    paid = shop.bank.pay(order)
    shop.verify(paid)
    first = shop.me()["until"]
    event = json.dumps({"event": "payment.captured", "payload": {"payment": {"entity": {"id": paid["payment_id"], "order_id": order["order_id"]}}}}).encode()
    sign = hmac.new(b"hook-secret", event, hashlib.sha256).hexdigest()
    assert shop.c.post("/api/billing/webhook", content=event, headers={"X-Razorpay-Signature": sign}).status_code == 200
    assert shop.verify(paid).status_code == 200 and shop.me()["until"] == first and len(shop.me()["payments"]) == 1
    assert shop.c.post("/api/billing/webhook", content=event, headers={"X-Razorpay-Signature": "0" * 64}).status_code == 400


def test_upgrade_keeps_the_value_of_unused_days_and_refund_ends_the_plan(shop):
    shop.verify(shop.bank.pay(shop.order("plus").json()))
    paid = shop.bank.pay(shop.order("pro").json(), "pay_000002")
    shop.verify(paid)
    days = (shop.me()["until"] - time.time()) / 86400
    assert 39.8 < days < 40.1  # 30 days, and 30 unused Plus days worth a third each
    assert shop.order("plus").status_code == 409
    shop.bank.payments["pay_000002"]["amount_refunded"] = shop.bank.payments["pay_000002"]["amount"]
    event = json.dumps({"event": "refund.processed", "payload": {"payment": {"entity": {"id": "pay_000002"}}}}).encode()
    head = {"X-Razorpay-Signature": hmac.new(b"hook-secret", event, hashlib.sha256).hexdigest()}
    for _ in range(2):
        assert shop.c.post("/api/billing/webhook", content=event, headers=head).status_code == 200
    assert 9 < (shop.me()["until"] - time.time()) / 86400 < 11


def test_no_money_is_taken_on_a_server_that_would_forget_it(shop):
    shop.patch.setenv("RENDER", "true")
    assert shop.order("plus").status_code == 503 and not shop.me()["can_pay"]


def test_monthly_trainings_are_limited(world):
    head = world.user("a@example.com")
    ds = world.data(head)
    codes = [world.c.post("/api/train/runs", json=body(ds, target="colab", name=f"m{i}"), headers=head).status_code for i in range(4)]
    assert codes == [201, 201, 201, 402]


def test_connected_keys_survive_a_restart(world, tmp_path):
    w, store = world, {}
    s = w.m["server_store"]
    w.patch.setattr(s, "durable", lambda: True)
    w.patch.setattr(s, "put", lambda kind, i, owner, b: store.__setitem__((kind, i), (s.owner_id(owner), b)))
    w.patch.setattr(s, "list_owned", lambda kind, owner: [{"id": k[1], **v[1]} for k, v in store.items() if k[0] == kind and v[0] == s.owner_id(owner)])
    w.patch.setattr(s, "delete", lambda kind, i: store.pop((kind, i), None))
    vault = w.m["connectors_vault"]
    vault.save("a@example.com", "huggingface", {"token": HF}, {"username": "asha"}, "hf_a", "verified")
    assert HF not in json.dumps(list(store.values())) and "a@example.com" not in str(store)
    w.patch.setenv("KAVERI_CONNECTORS_DB", str(tmp_path / "fresh.db"))
    assert vault.get_secret("a@example.com", "huggingface") == {"token": HF} and vault.get_secret("b@example.com", "huggingface") is None
    vault.delete("a@example.com", "huggingface")
    w.patch.setenv("KAVERI_CONNECTORS_DB", str(tmp_path / "fresh2.db"))
    assert vault.get_secret("a@example.com", "huggingface") is None


def test_a_model_that_also_offers_onnx_files_can_be_trained(world):
    m = world.m["hf_models"]
    page = {"id": "org/small", "tags": ["onnx", "safetensors", "conversational"], "pipeline_tag": "text-generation", "safetensors": {"total": 1000}, "config": {"architectures": ["LlamaForCausalLM"]}}
    assert m.view(page)["trainable"]
    assert not m.view({**page, "safetensors": None})["trainable"]
    assert not m.view({**page, "tags": ["awq"]})["trainable"]


def test_kaggle_hours_are_read_in_both_of_its_formats(world):
    hours = world.m["kaggle_account"]._hours
    assert hours({"seconds": 108000, "nanos": 0}) == 30.0 and hours("5400s") == 1.5 and hours({}) == 0.0 and hours(None) == 0.0


def test_a_kaggle_run_without_internet_names_the_phone_check(world):
    jobs = world.m["kaggle_jobs"]
    pip = [{"stream_name": "stderr", "data": "Failed to resolve 'pypi.org' ([Errno -3] Temporary failure in name resolution)\n"},
           {"stream_name": "stderr", "data": "CalledProcessError: Command 'pip' returned non-zero exit status 1.\n"}]
    world.patch.setattr(jobs, "_outputs", lambda *a: ([], json.dumps(pip)))
    assert "phone number" in jobs.error_from_log("u", "k", "u/x")
    world.patch.setattr(jobs, "_outputs", lambda *a: ([], json.dumps(pip[1:])))
    assert jobs.error_from_log("u", "k", "u/x").startswith("CalledProcessError")
