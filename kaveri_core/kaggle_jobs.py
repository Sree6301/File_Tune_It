"""Runs a notebook in the user's own Kaggle account and collects what it made."""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import requests
from fastapi import HTTPException

import kaggle_account

MAX_OUTPUT_BYTES = 25_000_000_000
_CHUNK = 1024 * 1024


def _friendly(message: str) -> str:
    low = message.lower()
    if "phone" in low or "verif" in low:
        return "Kaggle asks you to verify your phone number before it gives GPUs. Do that on kaggle.com under Settings, then try again."
    if "quota" in low:
        return "Your free Kaggle GPU hours for this week are used up. Wait for the reset, or use Google Colab."
    if "maximum" in low and ("session" in low or "batch" in low):
        return "Kaggle is already running as many notebooks for you as it allows. Wait until one finishes."
    return f"Kaggle did not start the training: {message[:200]}"


def start(username: str, key: str, slug: str, notebook: str) -> str:
    """Send the notebook to Kaggle and return its reference, such as name/kaveri-shop-helper-1a2b3c."""
    headers, basic = kaggle_account.auth(username, key)
    body = {
        "slug": f"{username}/{slug}", "newTitle": slug.replace("-", " "), "text": notebook, "language": "python", "kernelType": "notebook",
        "isPrivate": True, "enableGpu": True, "enableInternet": True, "machineShape": "NvidiaTeslaT4",
    }
    try:
        res = requests.post(f"{kaggle_account.API}/kernels/push", json=body, headers=headers, auth=basic, timeout=40)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Kaggle could not be reached. Please try again.") from exc
    try:
        data = res.json()
    except ValueError:
        data = {}
    problem = str(data.get("error") or data.get("message") or "")
    if res.status_code == 401:
        raise HTTPException(status_code=422, detail="Kaggle no longer accepts your key. Connect it again in Settings.")
    if res.status_code not in (200, 201) or problem:
        raise HTTPException(status_code=422, detail=_friendly(problem or f"error {res.status_code}"))
    ref = str(data.get("ref") or body["slug"]).strip("/")
    return re.sub(r"^code/", "", ref)


def status(username: str, key: str, ref: str) -> tuple[str, str]:
    """One of queued, running, done, failed or unknown, and Kaggle's message if it failed."""
    owner, slug = ref.split("/", 1)
    res = kaggle_account.get("kernels/status", username, key, {"userName": owner, "kernelSlug": slug})
    if res.status_code != 200:
        return "unknown", ""
    data = res.json() if res.content else {}
    word = str(data.get("status") or "").lower()
    if "complete" in word:
        return "done", ""
    if "error" in word or "cancel" in word:
        message = str(data.get("failureMessage") or "").strip()
        return "failed", message or ("The run was cancelled on Kaggle." if "cancel" in word else "")
    return ("running" if "running" in word else "queued"), ""


def _outputs(username: str, key: str, ref: str) -> tuple[list[dict[str, Any]], str]:
    owner, slug = ref.split("/", 1)
    files: list[dict[str, Any]] = []
    log = token = ""
    for _ in range(20):
        params = {"userName": owner, "kernelSlug": slug, "pageSize": 50, **({"pageToken": token} if token else {})}
        res = kaggle_account.get("kernels/output", username, key, params, timeout=30)
        if res.status_code != 200:
            raise RuntimeError(f"Kaggle did not list the finished files (error {res.status_code}).")
        data = res.json()
        files.extend(f for f in data.get("files") or [] if f.get("url") and f.get("fileName"))
        log = log or str(data.get("log") or "")
        token = str(data.get("nextPageToken") or "")
        if not token:
            break
    return files, log


NO_INTERNET = ("Kaggle ran this notebook without internet. It does that until the phone number of the account is verified. "
               "Open kaggle.com/settings, choose Phone verification, then start the training again.")


def error_from_log(username: str, key: str, ref: str) -> str:
    """The last error in the log of a failed run."""
    try:
        _, log = _outputs(username, key, ref)
        if log.lstrip().startswith("["):
            log = "".join(str(part.get("data") or "") for part in json.loads(log) if isinstance(part, dict))
    except (RuntimeError, HTTPException, ValueError):
        return ""
    if "Temporary failure in name resolution" in log:
        return NO_INTERNET
    lines = [re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", ln).strip() for ln in log.splitlines()]
    return next((ln for ln in reversed(lines) if re.match(r"^[\w.]*(Error|Exception|Interrupt|Exit)\b", ln)), "")[:300]


def _safe_path(folder: pathlib.Path, name: str) -> pathlib.Path:
    target = (folder / name.replace("\\", "/")).resolve()
    if not target.is_relative_to(folder.resolve()):
        raise RuntimeError("Kaggle returned a file with an unsafe name.")
    return target


def download(username: str, key: str, ref: str, wanted: re.Pattern[str], folder: pathlib.Path) -> list[pathlib.Path]:
    """Copy the finished files to disk a piece at a time, because weights are larger than the memory."""
    saved: list[pathlib.Path] = []
    total = 0
    files, _ = _outputs(username, key, ref)
    headers, _ = kaggle_account.auth(username, key)
    for item in files:
        name = str(item["fileName"])
        if not wanted.search(name):
            continue
        target = _safe_path(folder, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        host = requests.utils.urlparse(item["url"]).hostname or ""
        own = host == "kaggle.com" or host.endswith(".kaggle.com")  # storage links are already signed and refuse a second key
        with requests.get(item["url"], headers=headers if own else {}, stream=True, timeout=60) as res:
            res.raise_for_status()
            with target.open("wb") as handle:
                for chunk in res.iter_content(_CHUNK):
                    total += len(chunk)
                    if total > MAX_OUTPUT_BYTES:
                        raise RuntimeError("The finished files are too large to collect.")
                    handle.write(chunk)
        saved.append(target)
    return saved
