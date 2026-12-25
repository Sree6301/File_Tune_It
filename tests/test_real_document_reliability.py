"""Regression tests for faults found on 22 Dec 2026 by uploading real public documents."""
import json
import pathlib
import subprocess
import sys

SRC = pathlib.Path(__file__).resolve().parents[1] / "kaveri_core"

# Runs in its own process: backend/ and backend_src/ contain modules with the same names.
SCRIPT = r'''
import json, os, sys
src, tmp = sys.argv[1:3]
os.environ.update(KAVERI_WORKSPACE_DB=tmp + "/w.db", KAVERI_DB_PATH=tmp + "/k.db", KAVERI_CONNECTORS_DB=tmp + "/c.db")
sys.path[:0] = [src, os.path.dirname(src)]
import workspace_router as wr, workspace_store as st
files, state = {}, {"puts": 0, "fail": False}
class Cloud:  # in-memory stand-in for Supabase Storage
    @staticmethod
    def is_active(o): return True
    @staticmethod
    def put(o, b, k, v):
        state["puts"] += 1
        if state["fail"]: return False
        files[(b, k)] = json.loads(json.dumps(v)); return True
    @staticmethod
    def get(o, b, k): return files.get((b, k))
    @staticmethod
    def list_bucket(o, b, limit=50): return [v for (x, _), v in list(files.items()) if x == b]
    @staticmethod
    def delete(o, b="", k=""): files.pop((b, k), None); return True
st._cloud, st._pub_pg = Cloud, None
o, out = "owner@example.com", {}
csv = "Country Name,Year,Value\n" + "\n".join(f"Country{i} Republic of Testing,2023,{7000000000 + i}" for i in range(9000))
kb = st.create_kb(o, "k")["id"]
state["puts"] = 0
res = wr._index_bytes_into_kb(o, kb, "population.csv", csv.encode())
out.update(chunks=res["chunks"], puts=state["puts"], saved=res["cloud_saved"], redacted=res["pii_redacted"])
def cold():
    con = st.connect()
    for t in ("ws_chunk", "ws_doc", "ws_kb"): con.execute(f"DELETE FROM {t}")
    con.commit(); con.close()
cold(); out["after_cold_start"] = len(st.chunks_for_kb(o, kb))
g = wr._grounded(o, "What was the population of Country8999 in 2023?", kb, "")
out["last_row"] = g.get("answer") or ""
state["fail"] = True
out["failed_save"] = wr._index_bytes_into_kb(o, kb, "extra.txt", b"The office opens at 9 am on weekdays.")["cloud_saved"]
state["fail"] = False
cold(); out["old_copy_intact"] = len(st.chunks_for_kb(o, kb))
st.delete_kb(o, kb); out["left_after_delete"] = len(files)
out["phone"] = wr._scrub_text("Name: Asha | Phone: 9876543210\nCall 9876543210")[0]
out["amount"] = wr._scrub_text("Item: A | Amount: 9876543210")[0]
print("RESULT" + json.dumps(out))
'''


def test_large_documents_survive_and_data_is_not_redacted(tmp_path):
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(SRC), str(tmp_path)], capture_output=True, text=True, timeout=110)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT")), "")
    assert line, p.stderr[-1500:]
    r = json.loads(line[6:])
    assert r["chunks"] > 400 and r["after_cold_start"] == r["chunks"] == r["old_copy_intact"]
    assert r["puts"] <= r["chunks"] // 400 + 2  # was one full upload per chunk
    assert r["saved"] is True and r["failed_save"] is False
    assert r["redacted"] == 0 and "7000008999" in r["last_row"]
    assert r["left_after_delete"] == 0
    assert "9876543210" not in r["phone"] and "9876543210" in r["amount"]


def test_sentence_is_read_with_its_neighbours():
    sys.path.insert(0, str(SRC))
    try:
        import answer_matcher as am
    finally:
        sys.path.remove(str(SRC))
    text = ("Enhanced deduction for seniors. This applies to taxpayers age 65 or older. "
            "The maximum amount of the deduction is $6,000 per person.")
    reply, _ = am.answer("What is the maximum enhanced deduction for seniors?", [{"n": 1, "text": text}])
    assert "$6,000" in reply


DEFAULT_MODEL_SCRIPT = r'''
import json, os, sys
src, tmp = sys.argv[1:3]
os.environ.update(KAVERI_WORKSPACE_DB=tmp + "/w.db", KAVERI_DB_PATH=tmp + "/k.db", KAVERI_CONNECTORS_DB=tmp + "/c.db")
sys.path[:0] = [src, os.path.dirname(src)]
import workspace_router as wr, workspace_store as st
st._cloud = st._pub_pg = None
wr._ollama_models = lambda *a, **k: ["qwen2.5vl:3b"]
o = "owner@example.com"
out = {"with_docs": wr._answer_model(o, "kb-1"), "no_docs": wr._answer_model(o, "")}
st.set_setting(o, default_model="ollama:chosen")
out["user_choice"] = wr._answer_model(o, "kb-1")
print("RESULT" + json.dumps(out))
'''


def test_first_installed_ollama_model_is_not_used_for_documents_unless_chosen(tmp_path):
    p = subprocess.run([sys.executable, "-c", DEFAULT_MODEL_SCRIPT, str(SRC), str(tmp_path)], capture_output=True, text=True, timeout=60)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT")), "")
    assert line, p.stderr[-1500:]
    r = json.loads(line[6:])
    assert r == {"with_docs": "builtin:extractive-rag", "no_docs": "ollama:qwen2.5vl:3b", "user_choice": "ollama:chosen"}
