"""Local studio: automatic setup, website reading, training guards and the handoff to an assistant."""
import json
import pathlib
import subprocess
import sys

import pytest

V4 = pathlib.Path(__file__).resolve().parents[1]

# Runs in its own process: backend/ and backend_src/ contain modules with the same names.
SCRIPT = r'''
import json, os, sys, pathlib
root, tmp = sys.argv[1:3]
for k in list(os.environ):
    if "SUPABASE" in k or k == "VERCEL": del os.environ[k]
os.environ.update(KAVERI_WORKSPACE_DB=tmp + "/w.db", KAVERI_DB_PATH=tmp + "/k.db", KAVERI_CONNECTORS_DB=tmp + "/c.db", OLLAMA_HOST="http://127.0.0.1:9",
                  KAVERI_USERS_WORKSPACE_ROOT=tmp + "/u", KAVERI_TRAINER_DIR=tmp + "/trainer")
sys.path.insert(0, root)
from fastapi.testclient import TestClient
from app.main import app
import local_studio as ls, website_source as site
c, out = TestClient(app), {}
def user(email):
    return {"Authorization": "Bearer " + c.post("/api/v3/auth/register", json={"email": email, "password": "long-enough-1"}).json()["token"]}
a, b = user("a@example.com"), user("b@example.com")

# Who may use the local routes
out["no_login"] = c.get("/api/local/status").status_code
st = c.get("/api/local/status", headers=a).json()
out["status"] = [st["local"], st["ram_total_gb"] > 0, st["ollama"]["running"], st["trainer"]["ready"]]
bad = {"rebinding": {**a, "Host": "evil.example"}, "proxied": {**a, "X-Forwarded-For": "1.2.3.4"}}
out["refused"] = {k: [c.get("/api/local/status", headers=h).json(), c.post("/api/local/trainer/install", headers=h).status_code] for k, h in bad.items()}
os.environ["VERCEL"] = "1"
out["cloud"] = [c.get("/api/local/status", headers=a).json(), c.post("/api/local/ollama/pull", json={"model": "x1"}, headers=a).status_code]
del os.environ["VERCEL"]

rows = [(f"Question {i} about parcels?", f"Answer number {i}.") for i in range(12)]
qa = ("question,answer\n" + "".join(f"{q},{r}\n" for q, r in rows)).encode()
# Training guards, then the same data becomes an assistant
ds = c.post("/api/v3/datasets/upload", files={"file": ("qa.csv", qa)}, headers=a).json()["dataset"]["id"]
train = lambda h=a, **k: c.post("/api/local/train", json={"dataset_id": ds, "base_model": ls.TRAINABLE[0]["id"], "name": "Parcel help", **k}, headers=h)
out["no_tools"] = train().json()["detail"]
ls._trainer = lambda: {"ready": True}
out["bad_model"] = train(base_model="evil/model").status_code
out["other_owner"] = train(h=b).status_code
ls.memory_gb = lambda: (8.0, 0.5)
out["low_memory"] = train().json()["detail"]
made = c.post("/api/ws/assistants/from-dataset", json={"dataset_id": ds}, headers=a).json()
out["handoff"] = [made["rows"], c.post("/api/ws/assistants/" + made["assistant"]["id"] + "/test", json={"message": rows[7][0]}, headers=a).json().get("reply")]
out["handoff_other"] = c.post("/api/ws/assistants/from-dataset", json={"dataset_id": ds}, headers=b).status_code

# A run whose trainer is replaced by a script that writes the same kind of progress lines
ls.memory_gb = lambda: (8.0, 6.0)
ls._python = lambda: pathlib.Path(sys.executable)
fake = pathlib.Path(tmp) / "local_trainer.py"
fake.write_text("""
import json, pathlib, sys, os, time
r = pathlib.Path(sys.argv[1]); mode = json.loads((r/'job.json').read_text())['epochs']
f = open(r/'progress.jsonl', 'a')
say = lambda e, **k: (f.write(json.dumps({'event': e, 't': time.time(), **k}) + chr(10)), f.flush())
say('env', keys=[k for k, v in os.environ.items() if v == 'secret-value'])
if mode == 2: sys.exit(1)
if mode == 3: say('failed', error='out of memory'); sys.exit(1)
if mode == 4:
    while not (r/'stop').exists(): time.sleep(.05)
    say('stopped'); sys.exit(0)
d = r/'out'/'kaveri_final_model'; d.mkdir(parents=True); (d/'config.json').write_text('{}')
say('ready', steps=1, train_rows=12, test_rows=0); say('step', step=1, total=1, loss=1.5)
say('report', report={'steps': 1}); say('done')
""")
ls.__file__ = str(fake)
os.environ["HF_TOKEN"] = "secret-value"
import time
def finish(rid):
    for _ in range(200):
        r = c.get("/api/local/train/" + rid, headers=a).json()["run"]
        if r["status"] != "running": return r
        time.sleep(.05)
runs = {}
for mode in (1, 2, 3, 4):
    rid = train(epochs=mode).json()["run"]["id"]
    if mode == 4:
        out["one_at_a_time"] = train(epochs=1).status_code
        out["stop_other"] = c.post(f"/api/local/train/{rid}/stop", headers=b).status_code
        c.post(f"/api/local/train/{rid}/stop", headers=a)
    runs[mode] = finish(rid)
out["runs"] = {m: [r["status"], r["error"]] for m, r in runs.items()}
out["no_ollama"] = [runs[1]["artifacts"]["ollama_name"], c.post("/api/local/train/" + runs[1]["id"] + "/ollama", headers=a).json()["detail"]]
out["saved_model"] = [bool(runs[1]["artifacts"].get("model_id")), len(ls.svc.list_models("a@example.com"))]
out["env"] = json.loads((ls._run_dir("a@example.com", runs[1]["id"]) / "progress.jsonl").read_text().splitlines()[0])["keys"]

# Websites: internal addresses are refused, before and after a redirect
def refuse(url):
    try: site.read_site(url); return "read"
    except site.SiteError as e: return str(e)
out["ssrf"] = [refuse(u) for u in ("http://127.0.0.1/", "http://169.254.169.254/latest", "http://[::1]/", "http://10.0.0.1", "http://localhost", "http://[::ffff:127.0.0.1]/", "http://2130706433/")]
out["odd"] = [refuse(u) for u in ("file:///etc/passwd", "http://example.com:22/", "http://user:pw@example.com/", "https://")]
pages = {
 "https://shop.test/": (200, "text/html", '<title>Shop</title><nav>menu</nav><script>bad()</script><p>We open at <b>9 am</b> every day except Sunday.</p><a href="/a">a</a><a href="/private">p</a><a href="https://other.test/">x</a><a href="/f.pdf">f</a>'),
 "https://shop.test/a": (200, "text/html", "<p>Delivery inside the city costs Rs 40 for each order.</p>"),
 "https://shop.test/private": (200, "text/html", "<p>This page must never be read by a robot at all.</p>"),
 "https://shop.test/robots.txt": (200, "text/plain", "User-agent: *\nDisallow: /private"),
}
seen = []
def fake_get(u): seen.append(u); s, k, t = pages[u]; return s, u, k, t.encode()
site._get = fake_get
kb = c.post("/api/ws/kb", json={"name": "k"}, headers=a).json()["knowledge_base"]["id"]
r = c.post(f"/api/ws/kb/{kb}/website", json={"url": "https://shop.test/"}, headers=a).json()
out["site"] = [p["name"] for p in r["pages"]]
out["site_seen"] = seen
out["site_text"] = site.read_site("https://shop.test/")[0]["text"]
c.post(f"/api/ws/kb/{kb}/website", json={"url": "https://shop.test/"}, headers=a)
out["site_again"] = len(c.get(f"/api/ws/kb/{kb}/documents", headers=a).json()["documents"])
out["site_answer"] = c.post(f"/api/ws/kb/{kb}/answer", json={"question": "How much is delivery inside the city?"}, headers=a).json().get("answer")
out["site_other"] = c.post(f"/api/ws/kb/{kb}/website", json={"url": "https://shop.test/"}, headers=b).status_code
print("RESULT" + json.dumps(out))
'''


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("local")
    (tmp / "s.py").write_text(SCRIPT, encoding="utf-8")
    r = subprocess.run([sys.executable, str(tmp / "s.py"), str(V4), str(tmp)], capture_output=True, text=True, encoding="utf-8", timeout=100)
    assert "RESULT" in r.stdout, r.stderr[-3000:]
    return json.loads(r.stdout.split("RESULT")[1])


def test_local_routes_answer_only_this_computer(out):
    assert out["no_login"] == 401
    assert out["status"] == [True, True, False, False]
    assert out["refused"] == {"rebinding": [{"local": False}, 403], "proxied": [{"local": False}, 403]}
    assert out["cloud"] == [{"local": False}, 403]





def test_training_is_refused_with_a_reason_and_data_is_still_useful(out):
    assert "Install the training tools" in out["no_tools"]
    assert out["bad_model"] == 422 and out["other_owner"] in (403, 404)
    assert "0.5 GB free now" in out["low_memory"]
    assert out["handoff"][0] == 12 and "Answer number 7" in out["handoff"][1]
    assert out["handoff_other"] in (403, 404)


def test_run_states_come_from_the_trainer(out):
    assert out["runs"]["1"] == ["completed", ""]
    assert out["runs"]["2"][0] == "failed" and "before it finished" in out["runs"]["2"][1]
    assert out["runs"]["3"] == ["failed", "out of memory"]
    assert out["runs"]["4"] == ["stopped", ""]
    assert out["saved_model"] == [True, 1]
    assert out["no_ollama"] == ["", "The model could not be changed into the format Ollama needs."]
    assert out["one_at_a_time"] == 409 and out["stop_other"] in (403, 404)
    assert out["env"] == [], "secrets must not reach the trainer"


def test_websites_are_read_safely(out):
    assert set(out["ssrf"]) <= {"This address is not a public website.", "This website was not found. Check the spelling of the address."}
    assert out["ssrf"][:5] == ["This address is not a public website."] * 5
    assert all(m.startswith("Write a full website address") for m in out["odd"])
    assert out["site"] == ["shop.test.txt", "shop.test/a.txt"]
    assert not any("private" in u or "other.test" in u or ".pdf" in u for u in out["site_seen"])
    assert "9 am every day" in out["site_text"] and "menu" not in out["site_text"] and "bad()" not in out["site_text"]
    assert out["site_again"] == 2 and "Rs 40" in out["site_answer"] and out["site_other"] == 404


