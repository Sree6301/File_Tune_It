"""The user's own Kaggle account: who a key belongs to, and how many free GPU hours are left."""
from __future__ import annotations

import json
import re
from typing import Any

import requests
from fastapi import HTTPException

API = "https://www.kaggle.com/api/v1"
INTROSPECT_URL = "https://api.kaggle.com/v1/security.OAuthService/IntrospectToken"
TIMEOUT_SEC = 12
_OLD_KEY = re.compile(r"^[0-9a-f]{32}$", re.I)


def auth(username: str, key: str) -> tuple[dict[str, str], tuple[str, str] | None]:
    """Old 32-character keys use the username as well; every newer token is sent on its own."""
    if _OLD_KEY.match(key) and username:
        return {}, (username, key)
    return {"Authorization": f"Bearer {key}"}, None


def get(path: str, username: str, key: str, params: dict[str, Any] | None = None, timeout: int = TIMEOUT_SEC) -> requests.Response:
    headers, basic = auth(username, key)
    try:
        return requests.get(f"{API}/{path}", params=params, headers=headers, auth=basic, timeout=timeout)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Kaggle could not be reached. Please try again.") from exc


def _token_owner(token: str) -> str:
    try:
        res = requests.post(INTROSPECT_URL, json={"token": token}, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Kaggle could not be reached. Please try again.") from exc
    if res.status_code != 200:
        return ""
    data = res.json() if res.content else {}
    return str(data.get("username") or "").strip() if data.get("active") else ""


def identify(pasted: str, username: str = "") -> tuple[str, str]:
    """Find the account behind a pasted API token or the text of a kaggle.json file.

    A new token (it starts with KGAT_) names its owner. The old 32-character key does not, and
    Kaggle offers no way to ask, so for that one the whole kaggle.json text is needed.
    """
    text = (pasted or "").strip()
    name, key = username.strip(), text
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            raise HTTPException(status_code=422, detail="This is not the full text of a kaggle.json file. Copy it again.")
        name, key = str(data.get("username") or name).strip(), str(data.get("key") or "").strip()
    if len(key) < 10:
        raise HTTPException(status_code=422, detail="Paste your Kaggle API token.")
    if _OLD_KEY.match(key):
        if not name:
            raise HTTPException(
                status_code=422,
                detail="This is an old Kaggle key, which does not say whose it is. Create a new API token (it starts with KGAT_), or paste the whole text of your kaggle.json file.",
            )
    else:
        name = _token_owner(key)
        if not name:
            raise HTTPException(status_code=422, detail="Kaggle did not accept this token. Create a new one and paste it here.")
    if get("competitions/list", name, key, {"group": "entered", "page": 1}).status_code != 200:
        raise HTTPException(status_code=422, detail="Kaggle did not accept this key. Create a new API token and paste it here.")
    return name, key


def _hours(value: Any) -> float:
    """Kaggle writes a length of time as {"seconds": 5400}, and in some places as "5400s"."""
    if isinstance(value, dict):
        value = value.get("seconds")
    match = re.match(r"^(-?\d+(?:\.\d+)?)s?$", str(value or "0"))
    return round(float(match.group(1)) / 3600, 1) if match else 0.0


def gpu_quota(username: str, key: str) -> dict[str, Any]:
    res = get("kernels/quota", username, key)
    if res.status_code != 200:
        return {"available": False}
    data = res.json() if res.content else {}
    gpu = data.get("gpuQuota") or {}
    total = _hours(gpu.get("totalTimeAllowed"))
    if not total:
        return {"available": False}
    used = _hours(gpu.get("timeUsed"))
    return {"available": True, "used_hours": used, "total_hours": total, "left_hours": round(max(0.0, total - used), 1),
            "resets_at": str(data.get("quotaRefreshTime") or "")}
