"""Orders, payments and plans: in Supabase on a hosted server, in the local database otherwise.

The steps that must not run twice or half are one transaction each. In Supabase they are the
functions billing_apply and billing_refund (see supabase/setup.sql); the code below does the same.
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime
from typing import Any

import server_store
import workspace_store

DAYS = 30
_DAY = 86_400
_TABLES = """
CREATE TABLE IF NOT EXISTS billing_orders (order_id TEXT PRIMARY KEY, owner_sha256 TEXT NOT NULL, plan TEXT NOT NULL, amount INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS billing_payments (payment_id TEXT PRIMARY KEY, order_id TEXT NOT NULL UNIQUE, owner_sha256 TEXT NOT NULL, plan TEXT NOT NULL, amount INTEGER NOT NULL,
  status TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS billing_plans (owner_sha256 TEXT PRIMARY KEY, plan TEXT NOT NULL, until REAL NOT NULL);
CREATE TABLE IF NOT EXISTS billing_trainings (owner_sha256 TEXT NOT NULL, month TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (owner_sha256, month));
"""


def _local() -> sqlite3.Connection:
    con = workspace_store.connect()
    con.executescript(_TABLES)
    return con


def _query(sql: str, *values: Any) -> list[tuple]:
    con = _local()
    try:
        rows = [tuple(r) for r in con.execute(sql, values).fetchall()]
        con.commit()
        return rows
    finally:
        con.close()


def _seconds(value: Any) -> float:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def plan_of(owner: str) -> dict[str, Any] | None:
    who = server_store.owner_id(owner)
    if server_store.durable():
        rows = server_store.request("GET", "billing_plans", params={"owner_sha256": f"eq.{who}", "select": "plan,until"})
        return {"plan": rows[0]["plan"], "until": _seconds(rows[0]["until"])} if rows else None
    rows = _query("SELECT plan, until FROM billing_plans WHERE owner_sha256=?", who)
    return {"plan": rows[0][0], "until": rows[0][1]} if rows else None


def add_order(order_id: str, owner: str, plan: str, amount: int) -> None:
    who = server_store.owner_id(owner)
    if server_store.durable():
        server_store.request("POST", "billing_orders", prefer="return=minimal", body={"order_id": order_id, "owner_sha256": who, "plan": plan, "amount": amount})
    else:
        _query("INSERT INTO billing_orders VALUES (?,?,?,?,?)", order_id, who, plan, amount, time.time())


def order(order_id: str) -> dict[str, Any] | None:
    if server_store.durable():
        rows = server_store.request("GET", "billing_orders", params={"order_id": f"eq.{order_id}", "select": "owner_sha256,plan,amount"})
        return rows[0] if rows else None
    rows = _query("SELECT owner_sha256, plan, amount FROM billing_orders WHERE order_id=?", order_id)
    return dict(zip(("owner_sha256", "plan", "amount"), rows[0])) if rows else None


def apply(payment_id: str, order_id: str, credit_ratio: float) -> None:
    """Start or extend a plan for a confirmed payment. Doing it again for the same payment changes nothing.

    credit_ratio is what a day of the old, cheaper plan is worth in days of the new one.
    """
    if server_store.durable():
        server_store.request("POST", "rpc/billing_apply", body={"p_payment": payment_id, "p_order": order_id, "p_days": DAYS, "p_credit": credit_ratio})
        return
    con = _local()
    try:
        con.isolation_level = None
        con.execute("BEGIN IMMEDIATE")
        found = con.execute("SELECT owner_sha256, plan, amount FROM billing_orders WHERE order_id=?", (order_id,)).fetchone()
        if not found:
            raise server_store.StoreError("This order is unknown.")
        who, plan, amount = tuple(found)
        now = time.time()
        added = con.execute("INSERT OR IGNORE INTO billing_payments VALUES (?,?,?,?,?,'paid',?)", (payment_id, order_id, who, plan, amount, now)).rowcount
        if added:
            old = con.execute("SELECT plan, until FROM billing_plans WHERE owner_sha256=?", (who,)).fetchone()
            left = max(0.0, old[1] - now) if old else 0.0
            until = now + DAYS * _DAY + (left if old and old[0] == plan else left * credit_ratio)
            con.execute("INSERT INTO billing_plans VALUES (?,?,?) ON CONFLICT(owner_sha256) DO UPDATE SET plan=excluded.plan, until=excluded.until", (who, plan, until))
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def refund(payment_id: str) -> None:
    """Take back the days of a payment that was returned in full."""
    if server_store.durable():
        server_store.request("POST", "rpc/billing_refund", body={"p_payment": payment_id, "p_days": DAYS})
        return
    con = _local()
    try:
        row = con.execute("UPDATE billing_payments SET status='refunded' WHERE payment_id=? AND status='paid' RETURNING owner_sha256, plan", (payment_id,)).fetchone()
        if row:
            con.execute("UPDATE billing_plans SET until = until - ? WHERE owner_sha256=? AND plan=?", (DAYS * _DAY, row[0], row[1]))
        con.commit()
    finally:
        con.close()


def payments(owner: str) -> list[dict[str, Any]]:
    who = server_store.owner_id(owner)
    if server_store.durable():
        rows = server_store.request("GET", "billing_payments", params={"owner_sha256": f"eq.{who}", "select": "payment_id,plan,amount,status,created_at", "order": "created_at.desc", "limit": "50"})
        return [{**r, "created_at": _seconds(r["created_at"])} for r in rows or []]
    rows = _query("SELECT payment_id, plan, amount, status, created_at FROM billing_payments WHERE owner_sha256=? ORDER BY created_at DESC LIMIT 50", who)
    return [dict(zip(("payment_id", "plan", "amount", "status", "created_at"), r)) for r in rows]


def trainings(owner: str, month: str) -> int:
    who = server_store.owner_id(owner)
    if server_store.durable():
        rows = server_store.request("GET", "billing_trainings", params={"owner_sha256": f"eq.{who}", "month": f"eq.{month}", "select": "count"})
        return int(rows[0]["count"]) if rows else 0
    rows = _query("SELECT count FROM billing_trainings WHERE owner_sha256=? AND month=?", who, month)
    return int(rows[0][0]) if rows else 0


def add_training(owner: str, month: str) -> None:
    who = server_store.owner_id(owner)
    if server_store.durable():
        server_store.request("POST", "rpc/billing_add_training", body={"p_owner": who, "p_month": month})
    else:
        _query("INSERT INTO billing_trainings VALUES (?,?,1) ON CONFLICT(owner_sha256, month) DO UPDATE SET count = count + 1", who, month)
