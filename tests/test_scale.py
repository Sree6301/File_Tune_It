"""Usage limits, caching under load, and pages that must never invent a result."""
import json
import pathlib
import subprocess
import sys

import pytest

V4 = pathlib.Path(__file__).resolve().parents[1]
SRC = V4 / "kaveri_core"

# Runs in its own process: backend/ and backend_src/ contain modules with the same names.
SCRIPT = r'''
import json, os, sys, threading
src, tmp = sys.argv[1:3]
os.environ.update(KAVERI_WORKSPACE_DB=tmp + "/w.db", KAVERI_DB_PATH=tmp + "/k.db", KAVERI_CONNECTORS_DB=tmp + "/c.db",
                  KAVERI_SUPABASE_URL="http://stand-in.invalid", KAVERI_SUPABASE_PUBLISHABLE_KEY="pub")
os.environ.pop("KAVERI_SUPABASE_SERVICE_ROLE_KEY", None)
sys.path[:0] = [src, os.path.dirname(src)]
import workspace_router as wr, workspace_store as st, public_deploy_pg as pg, rate_guard as rg
st._cloud = None
o, out = "owner@example.com", {}

# 1. A changed file is used by the very next question.
real_pg, st._pub_pg = st._pub_pg, None
kb = st.create_kb(o, "k")["id"]
wr._index_bytes_into_kb(o, kb, "a.txt", b"The consultation fee is 500 rupees.")
out["before"] = wr._grounded(o, "What is the consultation fee?", kb, "").get("answer") or ""
wr._index_bytes_into_kb(o, kb, "b.txt", b"The parking charge is 40 rupees per hour.")
out["after"] = wr._grounded(o, "What is the parking charge?", kb, "").get("answer") or ""

# 2. Many questions at once never pass the monthly limit.
ok = []
def ask(): ok.append(st.check_and_increment_quota(o, 25)[0])
ts = [threading.Thread(target=ask) for _ in range(40)]
[t.start() for t in ts]; [t.join() for t in ts]
out["allowed"], out["used"] = sum(ok), st.get_monthly_usage(o)["used"]

# 3. The shared count wins when it is available; without it the local count is used.
class Shared:
    @staticmethod
    def consume_query(owner, ym, cap): return False, cap
    @staticmethod
    def read_usage(owner, ym): return 77
st._pub_pg = Shared
out["shared_allowed"], out["shared_used"] = st.check_and_increment_quota("b@example.com", 25)[0], st.get_monthly_usage("b@example.com")["used"]
st._pub_pg = real_pg
out["fallback_allowed"] = st.check_and_increment_quota("c@example.com", 25)[0]

# 4. A deployment lookup is remembered, and forgotten when the deployment changes.
k = pg._cache_key("id", "app_1", "http://x", st)
pg._cache_put(k, {"id": "app_1"}); out["cached"] = bool(pg._cache_get(k))
pg.clear_resolve_cache(); out["cleared"] = pg._cache_get(k) is None

# 5. One visitor cannot spend the whole monthly allowance.
rg.reset_all(); os.environ["KAVERI_RATE_GUARD"] = "1"
out["rule"] = [rg.IP_RULES[rg._match_rule(p)][1] for p in ("/api/v1/chat", "/api/ws/apps/abc/chat")]
print("RESULT" + json.dumps(out))
'''


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("scale")
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(SRC), str(tmp)], capture_output=True, text=True, timeout=110)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT")), "")
    assert line, p.stderr[-2000:]
    return json.loads(line[6:])


def test_changed_document_is_used_at_once(result):
    assert "500" in result["before"]
    assert "40" in result["after"]


def test_monthly_limit_holds_under_parallel_questions(result):
    assert result["allowed"] == 25 and result["used"] == 25


def test_shared_usage_is_preferred_and_falls_back(result):
    assert result["shared_allowed"] is False and result["shared_used"] == 77
    assert result["fallback_allowed"] is True


def test_deployment_lookup_cache_can_be_cleared(result):
    assert result["cached"] is True and result["cleared"] is True


def test_public_chat_has_a_rate_limit(result):
    assert result["rule"] == [120, 120]




