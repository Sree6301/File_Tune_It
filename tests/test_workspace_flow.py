"""The /app screens: every list and number must come from real stored data."""
import json
import pathlib
import re
import subprocess
import sys

import pytest

V4 = pathlib.Path(__file__).resolve().parents[1]

# Runs in its own process: backend/ and backend_src/ contain modules with the same names.
SCRIPT = r'''
import json, os, sys
root, tmp = sys.argv[1:3]
for k in list(os.environ):
    if "SUPABASE" in k: del os.environ[k]
os.environ.update(KAVERI_WORKSPACE_DB=tmp + "/w.db", KAVERI_DB_PATH=tmp + "/k.db", KAVERI_CONNECTORS_DB=tmp + "/c.db", OLLAMA_HOST="http://127.0.0.1:9")
sys.path.insert(0, root)
from fastapi.testclient import TestClient
from app.main import app
c, out = TestClient(app), {}
def user(email):
    t = c.post("/api/v3/auth/register", json={"email": email, "password": "long-enough-1"}).json()["token"]
    return {"Authorization": "Bearer " + t}
a, b = user("a@example.com"), user("b@example.com")
out["closed"] = [c.get(p).status_code for p in ("/api/ws/questions", "/api/ws/documents")]
out["empty"] = [c.get("/api/ws/questions", headers=a).json(), c.get("/api/ws/documents", headers=a).json()]
kb = c.post("/api/ws/kb", json={"name": "k"}, headers=a).json()["knowledge_base"]["id"]
c.post(f"/api/ws/kb/{kb}/documents", files={"file": ("prices.csv", b"Item,Price\nCleaning,Rs 800\nFilling,Rs 1200\n")}, headers=a)
c.post(f"/api/ws/kb/{kb}/documents", files={"file": ("bad.exe", b"x")}, headers=a)
aid = c.post("/api/ws/assistants", json={"name": "Desk", "kb_id": kb}, headers=a).json()["assistant"]["id"]
test = lambda q: c.post(f"/api/ws/assistants/{aid}/test", json={"message": q}, headers=a).json()
out["refused"] = test("Do you have parking?").get("refused")
out["quote"] = test("How much is filling?")["citations"][0]["quote"]
dep = c.post("/api/ws/deploys", json={"assistant_id": aid}, headers=a).json()
for q in ("How much is cleaning?", "Do you have parking?"):
    assert c.post("/api/v1/chat", json={"message": q}, headers={"X-API-Key": dep["api_key"]}).status_code == 200
get = lambda h: c.get("/api/ws/questions", headers=h).json()
out["asked"] = {q["question"]: q["status"] for q in get(a)["questions"]}
out["month"], out["other"] = get(a)["month"], get(b)["questions"]
out["docs"] = {d["name"]: [d["status"], [x["name"] for x in d["assistants"]]] for d in c.get("/api/ws/documents", headers=a).json()["documents"]}
fix = c.post("/api/ws/corrections/propose", json={"kb_id": kb, "question": "Do you have parking?", "suggested_answer": "Yes, behind the shop."}, headers=a).json()["correction"]["id"]
c.post(f"/api/ws/corrections/{fix}/approve", json={"approved": True, "approved_answer": "Yes, behind the shop."}, headers=a)
out["after_fix"] = {q["question"]: q["status"] for q in get(a)["questions"]}
out["fixed_reply"] = test("Do you have parking?").get("reply")
sample = lambda q: c.post("/api/public/sample-answer", json={"message": q}).json()
out["sample"] = [sample("How much is teeth cleaning?"), sample("Do you have parking?")]

# The shared question table: used with the server key, silent when it is missing or down.
import public_deploy_pg as pg, workspace_store as st
calls = []
class R:
    ok = True
    def json(self): return [{"id": "s1", "deploy_id": dep["deployment"]["id"], "question": "Shared?", "answer": "x", "ms": 1, "ok": 1, "created_at": "2020-01-01T00:00:00+00:00"}]
class S:
    def request(self, method, url, **k): calls.append([method, url, k["params"], k["json"]]); return R()
real, pg._http_session = pg._http_session, lambda base: S()
os.environ.update(KAVERI_SUPABASE_URL="http://db.invalid", KAVERI_SUPABASE_SERVICE_ROLE_KEY="srv")
out["shared"] = [q["question"] for q in st.list_questions("a@example.com")]
pg.save_question("a@example.com", {"id": "z", "question": "q"}); pg.delete_questions("a@example.com", "app1")
out["calls"] = list(calls)
R.ok = False
out["fallback"] = len(st.list_questions("a@example.com"))
print("RESULT" + json.dumps(out))
'''


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(V4), str(tmp_path_factory.mktemp("app"))], capture_output=True, text=True, timeout=180)
    assert "RESULT" in r.stdout, r.stderr[-3000:]
    return json.loads(r.stdout.split("RESULT", 1)[1])


def test_data_needs_sign_in(result):
    assert result["closed"] == [401, 401]


def test_new_account_has_no_numbers(result):
    questions, documents = result["empty"]
    assert questions == {"questions": [], "month": {"asked": 0, "answered": 0, "no_answer": 0, "failed": 0}}
    assert documents == {"documents": []}


def test_questions_show_what_visitors_really_asked(result):
    assert result["asked"] == {"How much is cleaning?": "answered", "Do you have parking?": "no_answer"}
    assert result["month"] == {"asked": 2, "answered": 1, "no_answer": 1, "failed": 0}
    assert result["other"] == []
    assert result["refused"] is True


def test_correcting_a_question_clears_it_and_changes_the_answer(result):
    assert result["after_fix"]["Do you have parking?"] == "corrected"
    assert result["fixed_reply"] == "Yes, behind the shop."


def test_documents_list_shows_failures_and_use(result):
    assert result["docs"] == {"prices.csv": ["indexed", ["Desk"]], "bad.exe": ["failed", ["Desk"]]}


def test_source_shows_only_the_matching_row(result):
    assert "1200" in result["quote"] and "800" not in result["quote"]


def test_home_page_sample_is_answered_by_the_engine(result):
    known, unknown = result["sample"]
    assert "800" in known["reply"] and known["source"]
    assert unknown["refused"] is True and unknown["source"] == ""


def test_shared_question_table(result):
    assert result["shared"] == ["Shared?"]
    assert [c[0] for c in result["calls"]] == ["GET", "POST", "DELETE"]
    assert "a@example.com" not in json.dumps(result["calls"])
    assert result["calls"][2][2]["deploy_id"] == "eq.app1"
    assert result["fallback"] == 2


