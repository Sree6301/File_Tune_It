"""The user's own Hugging Face token: what it may do, and plain messages when it may not."""
from __future__ import annotations

from typing import Any

import requests
from fastapi import HTTPException

TIMEOUT_SEC = 12
WHOAMI_URL = "https://huggingface.co/api/whoami-v2"
ROUTER_URL = "https://router.huggingface.co/v1"
FIX_TOKEN = "Create a new token with the type Write and connect it in Settings."
# A token's rights can be changed on Hugging Face without making a new one.
ALLOW_CHAT = "On Hugging Face, open your access tokens, choose Edit permissions for this token, tick \"Make calls to Inference Providers\" and save. Then press Check again in Kaveri, under Settings."
SAVE_RIGHT, CHAT_RIGHT = "repo.write", "inference.serverless.write"

# Tried in this order when the user has not chosen a model. All are small, so the free credit lasts longer.
PREFERRED_CHAT_MODELS = (
    "openai/gpt-oss-20b", "Qwen/Qwen3.5-9B", "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-4-31B-it", "openai/gpt-oss-120b",
)


def _fine_grained(token: dict[str, Any]) -> set[str]:
    rules = token.get("fineGrained") or {}
    allowed = {str(p) for p in rules.get("global") or []}
    for scope in rules.get("scoped") or []:
        allowed |= {str(p) for p in scope.get("permissions") or []}
    return allowed


def missing_rights(whoami: dict[str, Any]) -> set[str]:
    """Rights Kaveri uses that this token does not have. Empty when it can do everything."""
    token = ((whoami.get("auth") or {}).get("accessToken")) or {}
    role = str(token.get("role") or "")
    if role == "read":
        return {SAVE_RIGHT}
    if role != "fineGrained":
        return set()  # a write token, which may do both
    return {SAVE_RIGHT, CHAT_RIGHT} - _fine_grained(token)


def check_token(token: str) -> tuple[str, bool]:
    """The username, and whether this token may run language models. Raises when it cannot be used at all."""
    if len(token) < 10 or not token.startswith("hf_"):
        raise HTTPException(status_code=422, detail="A Hugging Face token starts with hf_. Copy it again.")
    try:
        res = requests.get(WHOAMI_URL, headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc
    if res.status_code != 200:
        raise HTTPException(status_code=422, detail="Hugging Face did not accept this token. It may have been deleted. Create a new one.")
    data = res.json()
    name = str(data.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="Hugging Face did not say whose token this is. Create a new one.")
    missing = missing_rights(data)
    if SAVE_RIGHT in missing:
        raise HTTPException(status_code=422, detail=f"This token is not allowed to save your trained models. {FIX_TOKEN}")
    return name, CHAT_RIGHT not in missing


def explain_error(status: int, body: str) -> str:
    """Turn a reply from Hugging Face's model service into something the user can act on."""
    low = body.lower()
    if status in (401, 403) and ("permission" in low or "authentication" in low or "token" in low or status == 401):
        return f"Your Hugging Face token is not allowed to run language models. {ALLOW_CHAT}"
    if status == 403:
        return "Hugging Face does not let your account use this model. Choose another model for this agent."
    if status == 402 or "credit" in low:
        return "Your free Hugging Face credit for this month is used up. Add credit on Hugging Face, or connect OpenAI or Anthropic in Settings."
    if status == 429:
        return "Hugging Face is receiving too many requests from your account. Wait a minute and try again."
    if status in (400, 404):
        return "This model is not available on Hugging Face right now. Choose another model for this agent."
    return "Hugging Face could not run the model just now. Please try again."


def order_chat_models(available: list[str]) -> list[str]:
    first = [m for m in PREFERRED_CHAT_MODELS if m in available]
    return first + [m for m in available if m not in first]
