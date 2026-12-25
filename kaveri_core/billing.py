"""Paying for Plus and Pro with Razorpay. One payment buys 30 days; nothing is charged again by itself.

The price comes from plans.py, never from the browser. A plan starts only after Razorpay's own
server confirms the payment, and one payment can start it only once.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import uuid
from dataclasses import asdict
from typing import Any, Literal

import requests
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

import billing_store
import plans
import server_store
from workspace_router import _owner

log = logging.getLogger("kaveri.billing")
router = APIRouter(prefix="/api/billing", tags=["billing"])
API = "https://api.razorpay.com/v1"
TIMEOUT_SEC = 15
RAZORPAY_ID = r"^[A-Za-z0-9_]{6,40}$"


def _keys() -> tuple[str, str]:
    return os.environ.get("KAVERI_RAZORPAY_KEY_ID", "").strip(), os.environ.get("KAVERI_RAZORPAY_KEY_SECRET", "").strip()


def _ready() -> bool:
    # A hosted server without the database would forget who paid at its next restart.
    hosted = bool(os.environ.get("RENDER") or os.environ.get("KAVERI_ENV", "").lower() == "production")
    return all(_keys()) and (server_store.durable() or not hosted)


def _call(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        res = requests.request(method, f"{API}/{path}", json=body, auth=_keys(), timeout=TIMEOUT_SEC)
        data = res.json()
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Razorpay could not be reached. Please try again.") from exc
    if res.status_code != 200:
        log.error("razorpay %s %s answered %s: %s", method, path.split("/")[0], res.status_code, (data.get("error") or {}).get("description"))
        raise HTTPException(status_code=502, detail="Razorpay did not accept the request. No money was taken. Please try again later.")
    return data


@router.get("/plans")
def list_plans():
    return {"plans": [asdict(p) for p in plans.PLANS.values()], "days": billing_store.DAYS}


@router.get("/me")
def my_plan(request: Request):
    owner = _owner(request)
    return {**plans.overview(owner), "payments": billing_store.payments(owner), "can_pay": _ready()}


class OrderIn(BaseModel):
    plan: Literal["plus", "pro"]


@router.post("/order")
def create_order(req: OrderIn, request: Request):
    owner = _owner(request)
    if not _ready():
        raise HTTPException(status_code=503, detail="Payments are not open yet. Please try again later.")
    plans.forget(owner)
    now, _ = plans.current(owner)
    if plans.RANK[req.plan] < plans.RANK[now.id]:
        raise HTTPException(status_code=409, detail=f"Your {now.name} plan is still active and includes everything in {plans.PLANS[req.plan].name}.")
    amount = plans.PLANS[req.plan].rupees * 100
    order = _call("POST", "orders", {"amount": amount, "currency": "INR", "receipt": uuid.uuid4().hex, "notes": {"plan": req.plan}})
    billing_store.add_order(order["id"], owner, req.plan, amount)
    return {"order_id": order["id"], "amount": amount, "currency": "INR", "key_id": _keys()[0], "plan": req.plan}


class PaymentIn(BaseModel):
    order_id: str = Field(pattern=RAZORPAY_ID)
    payment_id: str = Field(pattern=RAZORPAY_ID)
    signature: str = Field(min_length=20, max_length=200)


def _signed(secret: str, message: bytes, signature: str) -> bool:
    good = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return bool(secret) and hmac.compare_digest(good.encode(), signature.encode())


def _settle(payment_id: str, order_id: str) -> str:
    """Ask Razorpay about the payment, then start the plan. Returns the plan."""
    order = billing_store.order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="This order is unknown.")
    paid = _call("GET", f"payments/{payment_id}")
    if paid.get("order_id") != order_id or paid.get("currency") != "INR" or int(paid.get("amount") or 0) != int(order["amount"]):
        raise HTTPException(status_code=422, detail="This payment does not belong to this order.")
    if paid.get("status") == "authorized":  # accepted by the bank, but not collected yet
        paid = _call("POST", f"payments/{payment_id}/capture", {"amount": int(order["amount"]), "currency": "INR"})
    if paid.get("status") != "captured":
        raise HTTPException(status_code=402, detail="Razorpay has not received this payment yet. If money left your account, the plan starts by itself when it arrives.")
    lower = plans.PLANS["plus"].rupees / plans.PLANS["pro"].rupees
    billing_store.apply(payment_id, order_id, lower if order["plan"] == "pro" else 1 / lower)
    return str(order["plan"])


@router.post("/verify")
def verify(req: PaymentIn, request: Request):
    owner = _owner(request)
    if not _signed(_keys()[1], f"{req.order_id}|{req.payment_id}".encode(), req.signature):
        raise HTTPException(status_code=422, detail="This payment could not be confirmed.")
    order = billing_store.order(req.order_id)
    if not order or order["owner_sha256"] != server_store.owner_id(owner):
        raise HTTPException(status_code=404, detail="This order is unknown.")
    _settle(req.payment_id, req.order_id)
    plans.forget(owner)
    return {"ok": True, **plans.overview(owner)}


@router.post("/webhook")
async def webhook(request: Request):
    """Razorpay reports payments here too, so a plan starts even if the customer closed the page."""
    raw = await request.body()
    secret = os.environ.get("KAVERI_RAZORPAY_WEBHOOK_SECRET", "").strip()
    if not _signed(secret, raw, request.headers.get("x-razorpay-signature", "")):
        raise HTTPException(status_code=400, detail="Wrong signature.")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_handle_event, json.loads(raw))


def _handle_event(event: dict[str, Any]) -> dict[str, bool]:
    kind = event.get("event")
    payment = ((event.get("payload") or {}).get("payment") or {}).get("entity") or {}
    if kind in ("payment.captured", "order.paid") and payment.get("order_id"):
        if not billing_store.order(payment["order_id"]):
            return {"ok": True}  # a payment of another product in the same Razorpay account
        _settle(payment["id"], payment["order_id"])
        plans.forget_all()
    elif kind == "refund.processed" and payment.get("id"):
        now = _call("GET", f"payments/{payment['id']}")
        if int(now.get("amount_refunded") or 0) >= int(now.get("amount") or 1):
            billing_store.refund(payment["id"])
            plans.forget_all()
    return {"ok": True}
