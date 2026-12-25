"""What each plan includes, and how much of it a user has used."""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from fastapi import HTTPException

import billing_store
import server_store
import workspace_store

log = logging.getLogger("kaveri.plans")
UNLIMITED = 0
CACHE_SEC = 60  # every question checks the plan


@dataclass(frozen=True)
class Plan:
    id: str
    name: str
    rupees: int  # for 30 days
    questions: int  # a month, over all assistants
    assistants: int
    agents: int
    trainings: int  # a month
    rows: int  # in one training


PLANS = {
    "free": Plan("free", "Free", 0, 1_000, 3, 3, 3, 500),
    "plus": Plan("plus", "Plus", 499, 10_000, 15, 15, 20, 3_000),
    "pro": Plan("pro", "Pro", 1_499, 50_000, UNLIMITED, UNLIMITED, 100, 10_000),
}
RANK = {"free": 0, "plus": 1, "pro": 2}
_NEXT = {"free": "Plus", "plus": "Pro"}


_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}


def forget(owner: str) -> None:
    _cache.pop(owner, None)


def _record(owner: str) -> dict[str, Any] | None:
    checked, record = _cache.get(owner, (0.0, None))
    if time.monotonic() - checked < CACHE_SEC and checked:
        return record
    try:
        record = billing_store.plan_of(owner)
    except server_store.StoreError as exc:
        log.warning("the plan could not be read, using the last known one: %s", exc)
        return record
    if len(_cache) > 5000:
        _cache.clear()
    _cache[owner] = (time.monotonic(), record)
    return record


def current(owner: str) -> tuple[Plan, float]:
    """The user's plan and when it ends, as seconds since 1970. A paid plan simply ends; nothing is charged again."""
    record = _record(owner)
    if record and record["plan"] in PLANS and record["until"] > time.time():
        return PLANS[record["plan"]], record["until"]
    return PLANS["free"], 0.0


def _refuse(plan: Plan, what: str) -> None:
    more = _NEXT.get(plan.id)
    advice = f" {more} includes more." if more else ""
    raise HTTPException(status_code=402, detail=f"Your {plan.name} plan includes {what}.{advice}")


def check_count(owner: str, kind: str) -> None:
    """Before an assistant or an agent is made."""
    plan, _ = current(owner)
    limit = getattr(plan, kind)
    if limit != UNLIMITED and workspace_store.counts(owner)[kind] >= limit:
        _refuse(plan, f"{limit} {kind}")


def month() -> str:
    return time.strftime("%Y-%m", time.gmtime())


def check_training(owner: str) -> Plan:
    plan, _ = current(owner)
    if billing_store.trainings(owner, month()) >= plan.trainings:
        _refuse(plan, f"{plan.trainings} trainings a month")
    return plan


def add_training(owner: str) -> None:
    billing_store.add_training(owner, month())


def question_limit(owner: str) -> int:
    return current(owner)[0].questions


def overview(owner: str) -> dict[str, Any]:
    plan, until = current(owner)
    counts = workspace_store.counts(owner)
    return {
        "plan": asdict(plan),
        "until": until,
        "used": {
            "questions": workspace_store.get_monthly_usage(owner)["used"],
            "assistants": counts["assistants"],
            "agents": counts["agents"],
            "trainings": billing_store.trainings(owner, month()),
        },
    }


def forget_all() -> None:
    _cache.clear()
