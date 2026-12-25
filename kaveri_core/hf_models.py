"""Base models from Hugging Face: the popular ones, search, and one model by name or link."""
from __future__ import annotations

import re
import threading
import time
from typing import Any
from urllib.parse import urlparse

import requests
from fastapi import HTTPException

API = "https://huggingface.co/api/models"
TIMEOUT_SEC = 12
LIST_SIZE = 24
CACHE_SEC = 600
T4_MAX_PARAMS = 9_000_000_000  # about the largest that 4-bit training fits on a free 15 GB card

REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
_FIELDS = ("downloads", "likes", "safetensors", "gated", "tags", "pipeline_tag", "config")
# Copies squeezed for running a model. They cannot be trained further. "onnx" and "gguf" are not here:
# many original models offer such files as well, and a page with nothing else has no safetensors.
_COMPRESSED_TAGS = {"awq", "gptq", "mlx", "4-bit", "8-bit", "exl2", "fp8", "compressed-tensors", "bitsandbytes"}
_COMPRESSED_NAME = re.compile(r"(gguf|awq|gptq|mlx|fp8|fp4|int4|int8|bnb|[-_](4|8|1)bit)", re.I)
_TEST_NAME = re.compile(r"(tiny-random|internal-testing|(^|/)tiny-)", re.I)
SORTS = {"downloads": "downloads", "likes": "likes", "trending": "trendingScore"}

_cache: dict[tuple, tuple[float, list[dict[str, Any]]]] = {}
_lock = threading.Lock()


def _fetch(url: str, params: list[tuple[str, Any]], token: str) -> requests.Response:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        return requests.get(url, params=[*params, *(("expand[]", f) for f in _FIELDS)], headers=headers, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc


def _why_not(model: dict[str, Any], tags: set[str], params: int) -> str:
    """The reason a model cannot be trained here, or an empty string."""
    config = model.get("config") or {}
    kinds = [str(a) for a in config.get("architectures") or []]
    if tags & _COMPRESSED_TAGS or config.get("quantization_config") or _COMPRESSED_NAME.search(str(model.get("id"))):
        return "This is a compressed copy, which cannot be trained. Choose the original model."
    if kinds and not any(k.endswith(("ForCausalLM", "LMHeadModel")) for k in kinds):
        return "This is not a text model that answers questions."
    if model.get("pipeline_tag") not in (None, "text-generation"):
        return "This is not a text model that answers questions."
    if "custom_code" in tags:
        return "This model runs its own program code, which Kaveri does not allow."
    if not params:
        return "This model has no safetensors files, so it cannot be loaded safely."
    if params > T4_MAX_PARAMS:
        return "This model is too large for a free Kaggle or Colab GPU."
    return ""


def view(model: dict[str, Any]) -> dict[str, Any]:
    tags = {str(t) for t in model.get("tags") or []}
    params = int((model.get("safetensors") or {}).get("total") or 0)
    problem = _why_not(model, tags, params)
    return {
        "id": model.get("id") or "",
        "downloads": int(model.get("downloads") or 0),
        "likes": int(model.get("likes") or 0),
        "params": params,
        "license": next((t.split(":", 1)[1] for t in sorted(tags) if t.startswith("license:")), ""),
        "gated": bool(model.get("gated")),
        "chat": "conversational" in tags,
        "trainable": not problem,
        "problem": problem,
    }


def search(query: str = "", sort: str = "downloads", token: str = "") -> list[dict[str, Any]]:
    """Trainable text models, best first. The popular lists are the same for everyone, so they are kept for a while."""
    query, order = query.strip()[:100], SORTS.get(sort, "downloads")
    key = (query.lower(), order)
    with _lock:
        hit = _cache.get(key)
    if hit and hit[0] > time.monotonic():
        return hit[1]
    params: list[tuple[str, Any]] = [("pipeline_tag", "text-generation"), ("sort", order), ("direction", -1), ("limit", 100)]
    params.append(("search", query) if query else ("num_parameters", "min:0,max:9B"))
    res = _fetch(API, params, token)
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="Hugging Face did not return its model list. Please try again.")
    found = [view(m) for m in res.json()]
    good = [m for m in found if m["trainable"] and not _TEST_NAME.search(m["id"])]
    if not query:  # models that already know how to answer come before raw ones
        good.sort(key=lambda m: not m["chat"])
    good = good[:LIST_SIZE]
    with _lock:
        if len(_cache) > 300:
            _cache.clear()
        _cache[key] = (time.monotonic() + CACHE_SEC, good)
    return good


def parse_id(text: str) -> str:
    """Accepts owner/name, or any link to a model page on huggingface.co."""
    text = (text or "").strip()
    if "huggingface.co" in text or "hf.co" in text:
        link = urlparse(text if "://" in text else f"https://{text}")
        if link.hostname not in ("huggingface.co", "www.huggingface.co", "hf.co"):
            return ""
        parts = [p for p in link.path.split("/") if p]
        if parts and parts[0] in ("datasets", "spaces"):
            return ""
        text = "/".join(parts[:2])
    return text if REPO_ID.match(text) and ".." not in text else ""


def details(text: str, token: str = "") -> dict[str, Any]:
    repo = parse_id(text)
    if not repo:
        raise HTTPException(status_code=422, detail="Paste a Hugging Face model link, for example https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct")
    res = _fetch(f"{API}/{repo}", [], token)
    if res.status_code in (401, 403, 404):
        raise HTTPException(status_code=404, detail=f"{repo} was not found on Hugging Face. Check the name, or whether it is private.")
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="Hugging Face did not answer. Please try again.")
    return view(res.json())


def published(repo: str, token: str) -> dict[str, Any] | None:
    """What is really in a model repository right now. None when it does not exist yet."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        res = requests.get(f"{API}/{repo}", params={"blobs": "true"}, headers=headers, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc
    if res.status_code in (401, 403, 404):
        return None
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="Hugging Face did not answer. Please try again.")
    data = res.json()
    card = data.get("cardData") or {}
    files = [{"name": f.get("rfilename", ""), "bytes": int(f.get("size") or 0)} for f in data.get("siblings") or []]
    return {
        "repo": data.get("id") or repo,
        "url": f"https://huggingface.co/{repo}",
        "private": bool(data.get("private")),
        "downloads": int(data.get("downloads") or 0),
        "likes": int(data.get("likes") or 0),
        "updated_at": data.get("lastModified") or "",
        "license": str(card.get("license") or ""),
        "base_model": card.get("base_model") if isinstance(card.get("base_model"), str) else "",
        "files": files,
        "has_weights": any(f["name"].endswith(".safetensors") and f["bytes"] > 0 for f in files),
    }


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def can_open(repo: str, token: str) -> bool:
    """Whether this account was given access to a model that asks people to accept its terms."""
    try:
        res = requests.head(f"https://huggingface.co/{repo}/resolve/main/config.json", headers=_headers(token), timeout=TIMEOUT_SEC, allow_redirects=True)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc
    return res.status_code == 200


def card_text(repo: str, token: str) -> str:
    try:
        res = requests.get(f"https://huggingface.co/{repo}/resolve/main/README.md", headers=_headers(token), timeout=TIMEOUT_SEC)
    except requests.RequestException:
        return ""
    return res.text[:200_000] if res.status_code == 200 else ""


def set_private(repo: str, token: str, private: bool) -> None:
    try:
        res = requests.put(f"{API}/{repo}/settings", json={"private": private}, headers=_headers(token), timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Hugging Face could not be reached. Please try again.") from exc
    if res.status_code != 200:
        raise HTTPException(status_code=502, detail="Hugging Face did not change this setting. You can change it on the model page there, under Settings.")
