"""Opens uploaded files in a separate process.

A file from outside can be made to keep a reader busy for hours or fill the memory. In its own process it
can be stopped, it cannot slow down other visitors, and it never sees the server's keys.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading

if __name__ == "__main__":  # "-I" leaves this folder out of the import path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import dataset_rows as rows  # noqa: E402

TIME_LIMIT_SEC = 60
MEMORY_LIMIT_BYTES = 450 * 1024 * 1024
WAIT_FOR_TURN_SEC = 20
_SAFE_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LD_LIBRARY_PATH")
_turns = threading.BoundedSemaphore(2)
TOO_HARD = "This file takes too long to open. Use a smaller part of it, or save it as CSV."


def parse(filename: str, data: bytes) -> rows.Parsed:
    if not _turns.acquire(timeout=WAIT_FOR_TURN_SEC):
        raise rows.UnreadableFile("Many files are being opened right now. Please try again in a minute.")
    try:
        done = subprocess.run(  # noqa: S603 - our own file; the name of the upload is only an argument
            [sys.executable, "-I", str(pathlib.Path(__file__).resolve()), filename],
            input=data, capture_output=True, timeout=TIME_LIMIT_SEC, env={k: os.environ[k] for k in _SAFE_ENV if k in os.environ},
        )
    except subprocess.TimeoutExpired as exc:
        raise rows.UnreadableFile(TOO_HARD) from exc
    finally:
        _turns.release()
    try:
        out = json.loads(done.stdout)
    except ValueError as exc:  # stopped by the memory limit, or a crash inside a library
        raise rows.UnreadableFile(TOO_HARD) from exc
    if "error" in out:
        raise rows.UnreadableFile(out["error"])
    return rows.Parsed(out["rows"], rows.Layout(**out["layout"]), out["columns"])


def _limit_this_process() -> None:
    try:
        import resource
    except ImportError:  # Windows, a developer's computer
        return
    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (TIME_LIMIT_SEC, TIME_LIMIT_SEC))


def _main() -> None:
    _limit_this_process()
    try:
        parsed = rows.parse(sys.argv[1], sys.stdin.buffer.read())
        out = {"rows": parsed.rows, "layout": parsed.layout.as_dict(), "columns": parsed.columns}
    except rows.UnreadableFile as exc:
        out = {"error": str(exc)}
    except MemoryError:
        out = {"error": TOO_HARD}
    sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False, default=rows.text_of).encode("utf-8", "replace"))


if __name__ == "__main__":
    _main()
