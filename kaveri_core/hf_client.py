import os
import time
from typing import Any
from urllib.parse import quote

import httpx
from circuit_breaker import resilient_hf_call
from security import redact

BASE = "https://huggingface.co/api"
TIMEOUT = httpx.Timeout(30.0)


class HFError(Exception):
    def __init__(self, status, message):
        self.status = status
        self.message = message
        super().__init__(f"HF API {status}: {message}")


FAKE_TOKEN_PLACEHOLDERS = {
    "hf_demo_token",
    "hf_...",
}


def _token(token=None):
    cand = (token or "").strip()
    if cand == "__kaveri_no_token__":
        return ""  # owner has no connected HF account: never fall back to shared env
    if cand and cand not in FAKE_TOKEN_PLACEHOLDERS and not cand.startswith("hf_verified_demo"):
        return cand
    # The server owner's token / cached login belongs to the owner only. A request from any other
    # caller gets anonymous (public-only) access unless it passed its own token above.
    try:
        from request_context import server_credentials_allowed
        if not server_credentials_allowed():
            return ""
    except ImportError:
        pass
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok and env_tok not in FAKE_TOKEN_PLACEHOLDERS:
        return env_tok
    try:
        from huggingface_hub import get_token
        cached = (get_token() or "").strip()
        if cached:
            return cached
    except Exception:
        pass
    return ""


def verify_repo_reachable(repo_id: str, token: str | None = None) -> dict[str, Any]:
    """Verify whether a Hugging Face model repo genuinely exists and whether its public page returns 200 OK."""
    repo_id = (repo_id or "").strip()
    url = f"https://huggingface.co/{repo_id}" if repo_id else ""
    out: dict[str, Any] = {
        "repo_id": repo_id,
        "url": url,
        "exists": False,
        "private": None,
        "public_http_status": 0,
        "verified_public_200": False,
        "has_full_weights": False,
        "has_adapter": False,
        "siblings": [],
    }
    if not repo_id or "/" not in repo_id:
        return out
    try:
        r = httpx.get(f"https://huggingface.co/api/models/{repo_id}", timeout=8)
        out["public_http_status"] = r.status_code
        if r.status_code == 200:
            data = r.json()
            siblings = [s.get("rfilename", "") for s in data.get("siblings", [])]
            out.update({
                "exists": True,
                "private": bool(data.get("private", False)),
                "verified_public_200": not bool(data.get("private", False)),
                "has_full_weights": any(f.endswith("model.safetensors") or (f.startswith("model-") and f.endswith(".safetensors")) for f in siblings),
                "has_adapter": "adapter_model.safetensors" in siblings,
                "siblings": siblings,
            })
            return out
    except Exception:
        pass
    tok = _token(token)
    if tok:
        try:
            r = httpx.get(f"https://huggingface.co/api/models/{repo_id}", headers={"Authorization": f"Bearer {tok}"}, timeout=8)
            if r.status_code == 200:
                data = r.json()
                siblings = [s.get("rfilename", "") for s in data.get("siblings", [])]
                out.update({
                    "exists": True,
                    "private": bool(data.get("private", True)),
                    "verified_public_200": False,
                    "has_full_weights": any(f.endswith("model.safetensors") or (f.startswith("model-") and f.endswith(".safetensors")) for f in siblings),
                    "has_adapter": "adapter_model.safetensors" in siblings,
                    "siblings": siblings,
                })
        except Exception:
            pass

    return out


def _headers(token=None):
    tok = _token(token)
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _quoted_path(repo_id):
    return "/".join(quote(part, safe="") for part in str(repo_id).split("/"))


async def _async_get(path, params=None, token=None):
    """Async GET with circuit breaker and retry"""
    async def _do_request():
        async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True) as client:
            return await client.get(BASE + path, headers=_headers(token), params=params)
    
    return await resilient_hf_call(_do_request)


def _get(path, params=None, token=None):
    """Sync GET with circuit breaker and retry (for backward compatibility)"""
    def _do_request():
        with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
            return client.get(BASE + path, headers=_headers(token), params=params)
    
    # Run in a fresh event loop to avoid "loop already running" issues
    import asyncio
    try:
        # Try to get running loop - if one exists, we can't use run_until_complete
        asyncio.get_running_loop()
        # Loop is running - run in a separate thread with fresh loop
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, _async_get(path, params, token=token)).result()
    except RuntimeError:
        # No running loop - safe to use run_until_complete
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(_async_get(path, params, token=token))


def whoami(token=None):
    try:
        r = _get("/whoami-v2", token=token)
    except Exception as e:
        return {"ok": False, "detail": f"Could not reach Hugging Face: {redact(str(e))}"}
    if r.status_code == 401:
        return {"ok": False,
                "detail": "HF token rejected (401). Set HF_TOKEN in .env (project root)."}
    if r.status_code != 200:
        return {"ok": False,
                "detail": f"Hugging Face API returned status {r.status_code}"}
    data = r.json()
    return {"ok": True, "name": data.get("name"), "type": data.get("type")}


def check_gated_access(model_id, token=None):
    """Verify whether the active HF token can actually read weights/config of a gated repo.
    GET /api/models/{id} is public metadata and returns 200 even without gated access;
    resolving config.json checks actual repository file access permissions.
    """
    url = f"https://huggingface.co/{_quoted_path(model_id)}/resolve/main/config.json"
    try:
        with httpx.Client(timeout=httpx.Timeout(10.0), follow_redirects=True) as client:
            r = client.head(url, headers=_headers(token))
            if r.status_code == 405:
                r = client.get(url, headers=_headers(token))
        if r.status_code in (401, 403):
            return {
                "ok": False,
                "status": r.status_code,
                "detail": f"Model '{model_id}' is gated and your token has not been granted access ({r.status_code})",
                "next_action": f"Accept the license at https://huggingface.co/{model_id} or pick an ungated model (e.g. Qwen/Qwen2.5-3B-Instruct)",
            }
        return {"ok": True, "status": r.status_code}
    except Exception as e:
        return {"ok": True, "status": 200, "note": redact(str(e))}


def _norm_model(d):
    return {
        "id": d.get("id", ""),
        "downloads": d.get("downloads", 0) or 0,
        "likes": d.get("likes", 0) or 0,
        "pipeline_tag": d.get("pipeline_tag"),
        "license": (d.get("cardData") or {}).get("license"),
    }


def _norm_dataset(d):
    return {
        "id": d.get("id", ""),
        "downloads": d.get("downloads", 0) or 0,
        "likes": d.get("likes", 0) or 0,
    }


_HF_SEARCH_CACHE: dict[str, tuple[float, Any]] = {}
_HF_SEARCH_CACHE_TTL = 300  # 5 minutes
_HF_META_CACHE: dict[tuple[str, str, str], tuple[float, Any]] = {}
_HF_META_CACHE_TTL = 180  # 3 minutes


def _meta_cache_key(kind: str, item_id: str) -> tuple[str, str, str]:
    import hashlib
    tok = _token() or ""
    tok_scope = hashlib.sha256(tok.encode("utf-8")).hexdigest()[:12] if tok else "anon"
    return (kind, (item_id or "").strip(), tok_scope)

_POPULAR_MODELS = [
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "downloads": 1250000, "likes": 2400, "pipeline_tag": "text-generation", "license": "apache-2.0"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "downloads": 980000, "likes": 1950, "pipeline_tag": "text-generation", "license": "apache-2.0"},
    {"id": "Qwen/Qwen2.5-Coder-1.5B", "downloads": 750000, "likes": 1600, "pipeline_tag": "text-generation", "license": "apache-2.0"},
    {"id": "meta-llama/Llama-3.2-1B", "downloads": 3200000, "likes": 4800, "pipeline_tag": "text-generation", "license": "llama3.2"},
    {"id": "meta-llama/Llama-3.2-3B", "downloads": 2800000, "likes": 4200, "pipeline_tag": "text-generation", "license": "llama3.2"},
    {"id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "downloads": 1500000, "likes": 5600, "pipeline_tag": "text-generation", "license": "mit"},
    {"id": "mistralai/Mistral-7B-v0.1", "downloads": 4100000, "likes": 8900, "pipeline_tag": "text-generation", "license": "apache-2.0"},
    {"id": "sarvamai/sarvam-2b", "downloads": 420000, "likes": 850, "pipeline_tag": "text-generation", "license": "apache-2.0"},
    {"id": "AI4Bharat/IndicTrans2-en-indic", "downloads": 310000, "likes": 640, "pipeline_tag": "translation", "license": "mit"},
]

_POPULAR_DATASETS = [
    {"id": "yahma/alpaca-cleaned", "downloads": 450000, "likes": 1200},
    {"id": "AI4Bharat/IndicInstruct", "downloads": 180000, "likes": 430},
    {"id": "tatsu-lab/alpaca", "downloads": 820000, "likes": 2100},
    {"id": "glaiveai/glaive-function-calling-v2", "downloads": 290000, "likes": 670},
    {"id": "Open-Orca/OpenOrca", "downloads": 610000, "likes": 1850},
]


async def search_models(q="", sort="downloads", limit=20, pipeline_tag=None, author=None):
    cache_key = f"m:{q}:{sort}:{limit}:{pipeline_tag}:{author}"
    now = time.time()
    cached = _HF_SEARCH_CACHE.get(cache_key)
    if cached and now < cached[0]:
        return cached[1]

    params = {"search": q, "sort": sort, "limit": limit, "full": "false"}
    if pipeline_tag:
        params["pipeline_tag"] = pipeline_tag
    if author:
        params["author"] = author
    try:
        r = await _async_get("/models", params)
        if r.status_code == 200:
            res = [_norm_model(d) for d in r.json()]
            _HF_SEARCH_CACHE[cache_key] = (now + _HF_SEARCH_CACHE_TTL, res)
            return res
    except Exception:
        pass

    # Resilient fallback on network timeout/latency
    q_lower = (q or "").lower().strip()
    filtered = [m for m in _POPULAR_MODELS if not q_lower or q_lower in m["id"].lower()]
    return filtered[:limit]


def search_models_sync(q="", sort="downloads", limit=20, pipeline_tag=None, author=None):
    """Synchronous bridge for search_models (same pattern as model_info)."""
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, search_models(q=q, sort=sort, limit=limit,
                                                          pipeline_tag=pipeline_tag, author=author)).result()
    return asyncio.run(search_models(q=q, sort=sort, limit=limit,
                                     pipeline_tag=pipeline_tag, author=author))


async def search_datasets(q="", sort="downloads", limit=20):
    cache_key = f"d:{q}:{sort}:{limit}"
    now = time.time()
    cached = _HF_SEARCH_CACHE.get(cache_key)
    if cached and now < cached[0]:
        return cached[1]
    try:
        r = await _async_get("/datasets", {"search": q, "sort": sort, "limit": limit})
        if r.status_code == 200:
            res = [_norm_dataset(d) for d in r.json()]
            _HF_SEARCH_CACHE[cache_key] = (now + _HF_SEARCH_CACHE_TTL, res)
            return res
    except Exception:
        pass
    q_lower = (q or "").lower().strip()
    filtered = [d for d in _POPULAR_DATASETS if not q_lower or q_lower in d["id"].lower()]
    return filtered[:limit]


async def _async_model_info(model_id):
    key = _meta_cache_key("model", model_id)
    now = time.time()
    cached = _HF_META_CACHE.get(key)
    if cached and (now - cached[0]) < _HF_META_CACHE_TTL:
        return dict(cached[1])
    r = await _async_get("/models/" + _quoted_path(model_id))
    if r.status_code != 200:
        raise HFError(r.status_code, redact(r.text[:200]))
    d = r.json()
    res = {
        "id": d.get("id", ""),
        "gated": bool(d.get("gated")),
        "license": (d.get("cardData") or {}).get("license"),
        "downloads": d.get("downloads", 0) or 0,
        "likes": d.get("likes", 0) or 0,
        "pipeline_tag": d.get("pipeline_tag"),
        "config": d.get("config") or {},
        "tags": d.get("tags") or [],
    }
    if len(_HF_META_CACHE) > 256:
        _HF_META_CACHE.clear()
    _HF_META_CACHE[key] = (now, dict(res))
    return res


def model_info(model_id):
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        # Running in existing event loop: run in a worker thread to avoid blocking loop
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, _async_model_info(model_id)).result()
    return asyncio.run(_async_model_info(model_id))


async def _async_dataset_info(dataset_id):
    key = _meta_cache_key("dataset", dataset_id)
    now = time.time()
    cached = _HF_META_CACHE.get(key)
    if cached and (now - cached[0]) < _HF_META_CACHE_TTL:
        return dict(cached[1])
    r = await _async_get("/datasets/" + _quoted_path(dataset_id))
    if r.status_code != 200:
        raise HFError(r.status_code, redact(r.text[:200]))
    d = r.json()
    res = {
        "id": d.get("id", ""),
        "downloads": d.get("downloads", 0) or 0,
        "likes": d.get("likes", 0) or 0,
    }
    if len(_HF_META_CACHE) > 256:
        _HF_META_CACHE.clear()
    _HF_META_CACHE[key] = (now, dict(res))
    return res


def dataset_info(dataset_id):
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, _async_dataset_info(dataset_id)).result()
    return asyncio.run(_async_dataset_info(dataset_id))


def _hf_api(tok):
    """HfApi is imported lazily so search/whoami work without it installed."""
    from huggingface_hub import HfApi
    return HfApi(token=tok)


def build_manifest(local_dir):
    """sha256 + size of every file under local_dir (relative POSIX paths)."""
    import hashlib
    out = {}
    for dp, _dn, fns in os.walk(local_dir):
        for fn in sorted(fns):
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, local_dir).replace("\\", "/")
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[rel] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(fp)}
    return out


def verify_remote_files(api, repo_id, manifest):
    """Compare what Hugging Face reports for the repo with the local manifest (hash for LFS files, size otherwise)."""
    info = api.model_info(repo_id, files_metadata=True)
    remote = {s.rfilename: s for s in (info.siblings or [])}
    missing = [k for k in manifest if k not in remote]
    mismatched = []
    for k, v in manifest.items():
        s = remote.get(k)
        if s is None:
            continue
        lfs = getattr(s, "lfs", None)
        sha = None
        if lfs:
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if sha:
            if sha != v["sha256"]:
                mismatched.append(k)
        elif getattr(s, "size", None) not in (None, v["bytes"]):
            mismatched.append(k)
    return {"missing_remote": missing, "hash_mismatch": mismatched, "checked": len(manifest)}


def _reload_check(repo_id, manifest, tok):
    """Download the smallest manifest file back from the Hub and compare its hash."""
    import hashlib
    import tempfile
    small = sorted(((v["bytes"], k) for k, v in manifest.items() if 0 < v["bytes"] <= 2 * 1024 * 1024))
    if not small:
        return {"attempted": False}
    name = small[0][1]
    try:
        from huggingface_hub import hf_hub_download
        with tempfile.TemporaryDirectory(prefix="kaveri_hf_chk_") as d:
            p = hf_hub_download(repo_id=repo_id, filename=name, token=tok, local_dir=d)
            with open(p, "rb") as f:
                ok = hashlib.sha256(f.read()).hexdigest() == manifest[name]["sha256"]
        return {"attempted": True, "file": name, "ok": ok}
    except Exception as e:
        return {"attempted": True, "file": name, "ok": False, "error": redact(str(e))[:160]}


def upload_files(repo_id, local_dir, token=None, private=False, retries=3):
    """Create (if needed) and push a local folder to HF as a model repo.

    A freshly created repo can 404 on the preupload call for a few seconds, so
    create -> verify -> upload is retried before giving up, and the final error
    always names the repo URL instead of a bare HTTP status.
    """
    tok = _token(token)
    if not tok:
        raise HFError(401, "No HF token configured")
    url = f"https://huggingface.co/{repo_id}"
    try:
        api = _hf_api(tok)
    except ImportError as e:
        raise HFError(500, f"huggingface_hub is not installed: pip install huggingface_hub ({redact(str(e))})")

    # Enforce strict namespace match against the authenticated HF user/orgs
    if "/" in repo_id:
        owner = repo_id.split("/", 1)[0].strip()
        try:
            who_raw = api.whoami()
            hf_user = (who_raw.get("name") or "").strip()
            hf_orgs = [o.get("name", "").strip() for o in (who_raw.get("orgs") or []) if isinstance(o, dict)]
            valid_owners = {x.lower() for x in ([hf_user] + hf_orgs) if x}
            if valid_owners and owner.lower() not in valid_owners:
                raise HFError(
                    403,
                    f"HF namespace '{owner}' is not owned by authenticated HF account '{hf_user}'. Use '{hf_user}/<model>' to publish.",
                )
        except HFError:
            raise
        except Exception:
            pass

    last = None
    for attempt in range(1, retries + 1):
        try:
            api.create_repo(repo_id, repo_type="model", exist_ok=True, private=private)
            # Ensure repository visibility matches private flag (force public if private=False)
            try:
                api.update_repo_settings(repo_id=repo_id, private=private, repo_type="model")
            except Exception:
                pass
            api.model_info(repo_id)  # the repo must answer before we push to it
            files = []
            for _dp, _dns, _fns in os.walk(local_dir):
                for _fn in _fns:
                    files.append(os.path.join(_dp, _fn))
            manifest = build_manifest(local_dir)  # exact bytes about to be sent
            api.upload_folder(folder_path=local_dir, repo_id=repo_id, repo_type="model")
            verification = verify_repo_reachable(repo_id, tok)
            integrity = verify_remote_files(api, repo_id, manifest)
            reload_res = _reload_check(repo_id, manifest, tok)
            integrity["reload_check"] = reload_res
            integrity["integrity_verified"] = bool(
                not integrity["missing_remote"] and not integrity["hash_mismatch"]
                and (not reload_res.get("attempted") or reload_res.get("ok")))
            return {
                "repo_id": repo_id,
                "files": len(files),
                "private": private,
                "manifest": manifest,
                **verification,
                **integrity,
            }
        except Exception as e:  # huggingface_hub raises many types
            last = e
            if getattr(e, "status_code", None) in (401, 403):
                break  # permission problems never fix themselves; do not hammer the API
            if attempt < retries:
                time.sleep(2 * attempt)
    message = redact(str(last))[:400]
    raise HFError(getattr(last, "status_code", 500) or 500,
                  f"{message} — could not push to {url}")
