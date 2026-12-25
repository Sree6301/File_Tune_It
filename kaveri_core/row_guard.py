"""Stops one account from replacing a row that belongs to another.

Records are restored with INSERT OR REPLACE, which would also replace a stranger's row with the same id.
A trigger in the database covers every place that does so.
"""
from __future__ import annotations

import sqlite3

_OWNER_COLUMNS = ("owner_email", "owner")


def protect(con: sqlite3.Connection) -> None:
    """Add the guard to each table that has an id and an owner. Safe to run again."""
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        columns = {r[1] for r in con.execute(f'PRAGMA table_info("{table}")').fetchall()}
        owner = next((c for c in _OWNER_COLUMNS if c in columns), "")
        if not owner or "id" not in columns:
            continue
        con.execute(
            f'CREATE TRIGGER IF NOT EXISTS "keep_owner_{table}" BEFORE INSERT ON "{table}" '
            f'WHEN EXISTS (SELECT 1 FROM "{table}" WHERE id = NEW.id AND lower({owner}) <> lower(NEW.{owner})) '
            "BEGIN SELECT RAISE(IGNORE); END"
        )
