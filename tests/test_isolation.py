"""One account must not reach into another, and one upload must not stop the server."""
import json
import pathlib
import sqlite3
import sys
import time

import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "kaveri_core"))
sys.path.insert(0, str(BACKEND))
import dataset_reader  # noqa: E402
import dataset_rows  # noqa: E402
import row_guard  # noqa: E402
import server_store  # noqa: E402
import session_version  # noqa: E402
import v4_cloud_store  # noqa: E402


def test_a_stored_record_cannot_name_another_owner(monkeypatch):
    blobs = {"mine": {"id": "1", "owner_email": "me@example.com"}, "theirs": {"id": "2", "owner_email": "victim@example.com"},
             "nested": {"row": {"id": "3", "owner_email": "victim@example.com"}}, "kb": {"kb": {"id": "4", "owner": "victim@example.com"}}}
    monkeypatch.setattr(v4_cloud_store, "_session", lambda owner: ("u", "k", "t", "uid"))
    monkeypatch.setattr(v4_cloud_store, "_list_paths_for_session", lambda *a, **k: list(blobs))
    monkeypatch.setattr(v4_cloud_store, "_fetch_object", lambda u, k, t, path: blobs.get(path) or blobs.get(path.rsplit("/", 1)[-1][:-5]))
    assert v4_cloud_store.list_bucket("Me@example.com", "runs") == [blobs["mine"]]
    assert v4_cloud_store.get("me@example.com", "runs", "theirs") is None
    assert v4_cloud_store.get("me@example.com", "runs", "mine") == blobs["mine"]


def test_a_row_can_be_replaced_only_by_its_owner():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, owner_email TEXT, body TEXT)")
    row_guard.protect(con)
    row_guard.protect(con)
    save = "INSERT OR REPLACE INTO runs VALUES (?,?,?)"
    con.execute(save, ("1", "victim@example.com", "original"))
    con.execute(save, ("1", "attacker@example.com", "forged"))
    assert con.execute("SELECT * FROM runs").fetchall() == [("1", "victim@example.com", "original")]
    con.execute(save, ("1", "Victim@example.com", "newer"))
    assert con.execute("SELECT body FROM runs").fetchall() == [("newer",)]


@pytest.fixture
def remote(monkeypatch):
    kept: dict = {}
    monkeypatch.setattr(server_store, "durable", lambda: True)
    monkeypatch.setattr(server_store, "put", lambda kind, i, owner, body: kept.__setitem__((kind, i), json.loads(json.dumps(body))))
    monkeypatch.setattr(server_store, "get", lambda kind, i: kept.get((kind, i)))
    session_version.clear_cache()
    yield kept
    session_version.clear_cache()


def test_ended_sessions_stay_ended_after_a_restart(remote, tmp_path):
    def disk(name):
        return lambda: sqlite3.connect(tmp_path / name)
    session_version.end_sessions_before(disk("a"), "me@example.com", 1000)
    session_version.end_one("me@example.com", "signed-out")
    session_version.clear_cache()  # a new server with an empty disk
    assert session_version.ended(disk("b"), "me@example.com", 999)
    assert session_version.ended(disk("b"), "Me@Example.com", 1500, "signed-out")
    assert not session_version.ended(disk("b"), "me@example.com", 1000, "another")


def test_a_session_is_not_trusted_when_the_database_is_silent(remote, tmp_path, monkeypatch):
    def fail(*_):
        raise server_store.StoreError("down")
    monkeypatch.setattr(server_store, "get", fail)
    with pytest.raises(server_store.StoreError):
        session_version.ended(lambda: sqlite3.connect(tmp_path / "c"), "me@example.com", 2000)


def test_repeated_marks_are_read_quickly():
    began = time.monotonic()
    dataset_rows.parse("a.txt", b"q:x\n" * 250_000 + b"a: y\n")
    dataset_rows.parse("b.txt", b"q" + b" " * 1_000_000 + b"x, and enough words to be kept as a passage")
    assert time.monotonic() - began < 15


def test_yaml_references_are_refused():
    bomb = b"a: &a [x,x]\nb: &b [*a,*a]\nc: [*b,*b]\n"
    with pytest.raises(dataset_rows.UnreadableFile, match="references"):
        dataset_rows.parse("a.yaml", bomb)


def test_files_are_read_in_a_separate_process_without_the_servers_keys(monkeypatch):
    monkeypatch.setenv("KAVERI_VAULT_KEY", "secret")
    seen = {}
    run = dataset_reader.subprocess.run
    monkeypatch.setattr(dataset_reader.subprocess, "run", lambda *a, **k: (seen.update(k), run(*a, **k))[1])
    parsed = dataset_reader.parse("é.csv", "question,answer\nWhat is it?,काम\n".encode())
    assert parsed.rows == [{"question": "What is it?", "answer": "काम"}] and parsed.layout.kind == "pairs"
    assert not [k for k in seen["env"] if k.startswith("KAVERI")]
    with pytest.raises(dataset_rows.UnreadableFile, match="empty"):
        dataset_reader.parse("a.csv", b"")


def test_a_file_that_takes_too_long_is_stopped(monkeypatch):
    monkeypatch.setattr(dataset_reader, "TIME_LIMIT_SEC", 0.01)
    with pytest.raises(dataset_rows.UnreadableFile, match="too long"):
        dataset_reader.parse("a.csv", b"question,answer\na,b\n")


def test_oversized_requests_are_refused_early():
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from app import config
    config.prepare()
    from app.middleware import BodySizeMiddleware
    api = FastAPI()
    api.add_middleware(BodySizeMiddleware)

    @api.post("/hook")
    async def hook(request: Request):
        return len(await request.body())
    c = TestClient(api)
    big = 3 * 1024 * 1024
    assert c.post("/hook", content=b"x" * 10).json() == 10
    assert c.post("/hook", content=b"x" * big).status_code == 413
    assert c.post("/hook", content=iter([b"x" * big])).status_code == 413  # no length announced
