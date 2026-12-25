"""Kaveri AI Workspace API.

A simple, user-facing AI workspace layered on top of the existing project:

  * model picker + real provider connections (local Ollama, Anthropic, OpenAI-compatible, HF router)
  * chat with a real model
  * knowledge bases: upload -> extract -> chunk -> embed -> index -> retrieve -> cited answers
  * assistants (instructions + knowledge base) with test chat and versioning
  * agents with a small deterministic tool loop and approval-gated actions
  * workflows (input, knowledge base, model, condition, output) that actually execute
  * evaluation: same question across several models with measured latency
  * deployments: a real /api/ws/apps/<id>/chat endpoint with an API key and call logs
  * feedback capture

Nothing here fakes a success state: every model call, retrieval and deployment is executed
and its real result (or real error) is returned.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import pathlib
import re
import secrets
import threading
import time
from collections import Counter, OrderedDict
from typing import Any

import requests
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

import answer_matcher
import connectors_vault
import hf_account
import plans
import workspace_store as store

try:
    import dpdp_scrub as _dpdp_scrub
except ImportError:
    try:
        from backend import dpdp_scrub as _dpdp_scrub  # type: ignore
    except ImportError:
        _dpdp_scrub = None  # type: ignore

REFUSAL_TEXT = "I couldn't find this in your approved documents."
BUILTIN_EXTRACTIVE_MODEL = "builtin:extractive-rag"
_EXACT_CODE_RE = re.compile(r"\b[A-Za-z]{2,8}[-_]\d{2,}[A-Za-z0-9_-]*\b|\b\d{4,}\b")


_MEASURE_CELL_RE = re.compile(
    r"((?:^|\| )[^|:\n]*\b(?:value|population|amount|total|revenue|turnover|sales|quantity|count|gdp|balance|budget|profit)\b"
    r"[^|:\n]*: )(\d{10})(?=\s*(?:\||$))",
    re.I | re.M,
)


def _scrub_text(text: str) -> tuple[str, dict[str, int], int]:
    """Run deterministic Indian DPDP PII scrubbing on text before indexing or logging."""
    raw = str(text or "")
    if not raw or _dpdp_scrub is None:
        return raw, {}, 0
    # A 10-digit figure under a column such as "Population" or "Amount" is data, not a phone number.
    kept: list[str] = []

    def _keep(m: re.Match[str]) -> str:
        kept.append(m.group(2))
        return f"{m.group(1)}\x00{chr(0xE000 + (len(kept) - 1) // 6000)}{chr(0xE100 + (len(kept) - 1) % 6000)}\x00"

    cleaned, counts = _dpdp_scrub.scrub(_MEASURE_CELL_RE.sub(_keep, raw))
    if kept:
        cleaned = re.sub("\x00(.)(.)\x00", lambda m: kept[(ord(m.group(1)) - 0xE000) * 6000 + ord(m.group(2)) - 0xE100], cleaned)
    clean_counts = {k: int(v) for k, v in (counts or {}).items()}
    return cleaned, clean_counts, sum(clean_counts.values())


def _bm25_terms(text: str) -> list[str]:
    return [answer_matcher._stem(t) for t in re.findall(r"[a-z0-9][a-z0-9_-]*", str(text or "").lower())  # noqa: SLF001
            if len(t) >= 2 and t not in _STOP]


def _exact_codes(text: str) -> list[str]:
    return [m.group(0).lower() for m in _EXACT_CODE_RE.finditer(str(text or ""))]


def _bm25_index(chunks: list[dict]) -> dict:
    counts = [Counter(_bm25_terms(c.get("text") or "")) for c in chunks]
    df: Counter[str] = Counter()
    for tf in counts:
        df.update(tf.keys())
    lengths = [sum(tf.values()) for tf in counts]
    return {"counts": counts, "lengths": lengths, "df": df, "avgdl": sum(lengths) / max(len(chunks), 1),
            "lower": [(c.get("text") or "").lower() for c in chunks]}


def _bm25_scores(query: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75,
                 index: dict | None = None) -> dict[str, float]:
    q_terms = _bm25_terms(query)
    q_codes = _exact_codes(query)
    if not q_terms and not q_codes:
        return {}
    n_docs = len(chunks)
    if n_docs == 0:
        return {}
    index = index or _bm25_index(chunks)
    avgdl, df = index["avgdl"], index["df"]
    out: dict[str, float] = {}
    for c, tf, length, low_text in zip(chunks, index["counts"], index["lengths"], index["lower"]):
        dl = length or 1
        score = 0.0
        for qt in set(q_terms):
            f = tf.get(qt, 0)
            if f <= 0:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += idf * (f * (k1 + 1.0)) / max(denom, 1e-6)
        for code in set(q_codes):
            if code in low_text:
                score += 1.5
        if score > 0.0:
            out[c["id"]] = score
    return out

router = APIRouter(prefix="/api/ws", tags=["workspace"])

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_UA = {"User-Agent": "Kaveri-Workspace/1.0"}


# ── auth ────────────────────────────────────────────────────────────────────
def _owner(request: Request) -> str:
    """Require a valid Bearer V3 JWT. Optional anonymous local dev requires KAVERI_ALLOW_ANON_LOCAL_WS=1."""
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        try:
            from v3_router import _require_v3_user  # local import: avoids cycles
            user = _require_v3_user(auth)
            return str(user.get("email") or "").strip().lower()
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=401, detail="Invalid or expired sign-in token.")
    if os.environ.get("KAVERI_ALLOW_ANON_LOCAL_WS", "").strip() == "1":
        host = getattr(getattr(request, "client", None), "host", "") or ""
        proxied = any(h in request.headers for h in ("x-forwarded-for", "x-real-ip", "cf-connecting-ip"))
        if host in _LOCAL_HOSTS and not proxied:
            return "local-operator@kaveriai.local"
    raise HTTPException(status_code=401, detail="Sign in to use the workspace.")


def _admin_token(request: Request) -> bool:
    configured = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
    supplied = (request.headers.get("x-admin-token") or "").strip()
    return bool(configured and supplied and secrets.compare_digest(configured, supplied))


# ── provider connections ────────────────────────────────────────────────────
PROVIDER_NAMES = ("anthropic", "openai", "hf")


def _vault_secret(owner: str, provider: str) -> dict:
    """The saved key of a language model provider. Hugging Face uses the account connected for training,
    unless the user switched that off."""
    try:
        import connectors_vault as vault
        if provider == "hf":
            if vault.get_secret(owner, _HF_OFF):
                return {}
            account = vault.get_secret(owner, "huggingface") or {}
            if account.get("token") and account.get("can_chat") != "0":
                return {"key": account["token"]}
        return vault.get_secret(owner, f"ws_{provider}") or {}
    except Exception:
        return {}


_HF_OFF = "ws_hf_off"  # a marker, not a key


def _vault_save(owner: str, provider: str, secret: dict, meta: dict, hint: str) -> None:
    import connectors_vault as vault
    vault.save(owner, f"ws_{provider}", secret, meta, hint, "verified", "")


def _vault_delete(owner: str, provider: str) -> None:
    try:
        import connectors_vault as vault
        vault.delete(owner, f"ws_{provider}")
    except Exception:
        pass


def _hint(key: str) -> str:
    key = (key or "").strip()
    return f"{key[:4]}...{key[-4:]}" if len(key) > 9 else "configured"


def _ollama_models(timeout: float = 2.5) -> list[str]:
    try:
        _osess = requests.Session()
        if "127.0.0.1" in OLLAMA_URL or "localhost" in OLLAMA_URL:
            _osess.trust_env = False
        r = _osess.get(f"{OLLAMA_URL}/api/tags", timeout=timeout, headers=_UA)
        if r.status_code != 200:
            return []
        return [m.get("name", "") for m in (r.json().get("models") or []) if m.get("name")]
    except Exception:
        return []


# OpenAI lists every kind of model it has; only these answer in text.
_OPENAI_CHAT = re.compile(r"^(gpt-|o\d|chatgpt-)")
_OPENAI_OTHER = re.compile(r"(audio|realtime|image|transcribe|tts|search|instruct|embedding|codex)")
MAX_LISTED_MODELS = 60


def _cloud_models(provider: str, base: str, key: str, timeout: float = 20.0) -> list[str]:
    if not key:
        return []
    try:
        if provider == "anthropic":
            r = requests.get("https://api.anthropic.com/v1/models", params={"limit": 100},
                             headers={"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout=timeout)
        else:
            r = requests.get(base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
        if r.status_code != 200:
            return []
        body = r.json()
    except (requests.RequestException, ValueError):
        return []
    items = body.get("data") if isinstance(body, dict) else body
    names = [str(item["id"]) for item in items or [] if isinstance(item, dict) and item.get("id")]
    if provider == "openai":
        names = sorted((n for n in names if _OPENAI_CHAT.match(n) and not _OPENAI_OTHER.search(n)), reverse=True)
    elif provider == "hf":
        names = hf_account.order_chat_models(names)
    return names[:MAX_LISTED_MODELS]


def _provider_rows(owner: str) -> dict[str, dict]:
    rows = {r["provider"]: r for r in store.get_providers(owner)}
    out: dict[str, dict] = {}

    models = _ollama_models()
    out["ollama"] = {
        "provider": "ollama", "connected": bool(models), "local": True,
        "detail": f"{len(models)} local model(s)" if models else "Ollama is not running on this machine",
        "models": [f"ollama:{m}" for m in models],
    }
    for p in PROVIDER_NAMES:
        row = rows.get(p)
        secret = _vault_secret(owner, p)
        key = secret.get("key", "")
        base = (row or {}).get("base_url") or ""
        if p == "anthropic":
            base = base or "https://api.anthropic.com"
        elif p == "openai":
            base = base or "https://api.openai.com/v1"
        elif p == "hf":
            base = base or "https://router.huggingface.co/v1"
        info = {"provider": p, "connected": False, "local": False, "base_url": base,
                "models": [], "default_model": (row or {}).get("model", ""), "detail": "not connected"}
        if key:
            discovered = _cloud_models(p, base, key)
            if discovered:
                info["connected"] = True
                info["models"] = [f"{p}:{m}" for m in discovered]
                info["detail"] = f"connected, {len(discovered)} model(s)"
            else:
                info["detail"] = "saved key did not authenticate on the last check"
        out[p] = info
    return out


# ── model calls ─────────────────────────────────────────────────────────────
class ChatIn(BaseModel):
    message: str = Field(default="", max_length=8000)
    messages: list[dict[str, Any]] | None = None
    model: str = ""
    system: str = ""
    kb_id: str = ""
    max_tokens: int = 800
    temperature: float = 0.4


_THINKING_ROOM = 8000  # reasoning models spend part of the limit before they write


def _provider_error(name: str, status: int) -> str:
    return {
        401: f"{name} did not accept your key. Connect it again in Settings.",
        402: f"Your {name} account has no credit left.",
        403: f"Your {name} key is not allowed to use this model. Choose another model.",
        404: f"{name} no longer offers this model. Choose another model.",
        429: f"{name} refused because of a limit on your account, or because it has no credit left.",
    }.get(status, f"{name} could not answer (error {status}). Please try again.")


def _chat(owner: str, model: str, messages: list[dict[str, str]], system: str = "",
          max_tokens: int = 800, temperature: float = 0.4, timeout: float = 180.0) -> dict:
    """Call the selected model. Returns {ok, reply, error, provider, model, latency_ms}."""
    t0 = time.time()
    model = (model or "").strip()

    def done(ok: bool, reply: str = "", error: str = "", provider: str = "") -> dict:
        return {"ok": ok, "reply": reply, "error": error, "provider": provider,
                "model": model, "latency_ms": int((time.time() - t0) * 1000)}

    if not model:
        return done(False, error="No model selected. Pick a model or connect one first.")

    if model == BUILTIN_EXTRACTIVE_MODEL:
        return done(False, error="Zero-Token Citation RAG requires an attached Knowledge Base. Select a Knowledge Base or connect an LLM provider.", provider="builtin")

    try:
        if model.startswith("ollama:"):
            name = model.split(":", 1)[1]
            msgs = ([{"role": "system", "content": system}] if system else []) + messages
            _osess = requests.Session()
            if "127.0.0.1" in OLLAMA_URL or "localhost" in OLLAMA_URL:
                _osess.trust_env = False
            r = _osess.post(f"{OLLAMA_URL}/api/chat", headers=_UA,
                              json={"model": name, "messages": msgs, "stream": False,
                                    "options": {"temperature": temperature, "num_predict": max_tokens}},
                              timeout=timeout)
            if r.status_code != 200:
                return done(False, error=f"Ollama returned HTTP {r.status_code}: {r.text[:200]}", provider="ollama")
            data = r.json() or {}
            reply = str(((data.get("message") or {}).get("content")) or "").strip()
            return done(bool(reply), reply, "" if reply else "The model returned an empty response.", "ollama")

        if ":" not in model:
            return done(False, error=f"Unknown model id {model!r}. Use 'ollama:<name>' or '<provider>:<model>'.")
        provider, model_id = model.split(":", 1)

        if provider == "anthropic":
            secret = _vault_secret(owner, "anthropic")
            key = secret.get("key", "")
            if not key:
                return done(False, error="Anthropic is not connected. Connect it in Settings, or choose another model.")
            # Current Claude models refuse `temperature`, and their thinking counts towards max_tokens.
            body = {"model": model_id, "max_tokens": max(max_tokens, _THINKING_ROOM), "messages": messages}
            if system:
                body["system"] = system
            r = requests.post("https://api.anthropic.com/v1/messages",
                              headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                       "content-type": "application/json"}, json=body, timeout=timeout)
            if r.status_code != 200:
                return done(False, error=_provider_error("Anthropic", r.status_code), provider="anthropic")
            data = r.json() or {}
            if data.get("stop_reason") == "refusal":
                return done(False, error="Claude declined this task. Word it differently and try again.", provider="anthropic")
            parts = data.get("content") or []
            reply = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            return done(bool(reply), reply, "" if reply else "Empty response.", "anthropic")

        if provider in ("openai", "hf"):
            secret = _vault_secret(owner, provider)
            key = secret.get("key", "")
            if not key:
                return done(False, error="The language model of this agent is no longer connected. Connect it again in Settings, or choose another model.")
            base = PROVIDER_URLS[provider]
            msgs = ([{"role": "system", "content": system}] if system else []) + messages
            room = max(max_tokens, _THINKING_ROOM)
            body = {"model": model_id, "messages": msgs}
            # Newer OpenAI models accept neither the old name of the length limit nor a temperature.
            body.update({"max_completion_tokens": room} if provider == "openai" else {"max_tokens": room, "temperature": temperature})
            r = requests.post(base.rstrip("/") + "/chat/completions",
                              headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
                              json=body, timeout=timeout)
            if r.status_code != 200:
                error = hf_account.explain_error(r.status_code, r.text) if provider == "hf" else _provider_error("OpenAI", r.status_code)
                return done(False, error=error, provider=provider)
            data = r.json() or {}
            choices = data.get("choices") or []
            reply = ""
            if choices and isinstance(choices[0], dict):
                reply = str(((choices[0].get("message") or {}).get("content")) or "").strip()
            return done(bool(reply), reply, "" if reply else "Empty response.", provider)

        return done(False, error=f"Unsupported provider {provider!r}.")
    except requests.Timeout:
        return done(False, error="The model took too long to answer (timeout).")
    except requests.RequestException as exc:
        return done(False, error=f"Could not reach the provider: {type(exc).__name__}")


# ── local embeddings (TF-IDF, pure Python) ──────────────────────────────────
_WORD = re.compile(r"[a-z0-9][a-z0-9_\-]{1,}")
_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
    "you", "your", "our", "but", "not", "can", "will", "would", "should", "into", "than", "then",
    "they", "them", "their", "there", "here", "what", "when", "which", "who", "how", "why",
    "about", "above", "after", "before", "between", "under", "over", "also", "such", "its", "it's",
    "is", "are", "be", "been", "being", "of", "to", "in", "on", "at", "by", "as", "or", "an", "a",
}


def _tokens(text: str) -> list[str]:
    """Word tokens plus character 3-grams.

    The trigrams are what let a question like "do you ship abroad?" still match a passage
    that says "we deliver to twelve countries" - word overlap alone misses it.
    """
    out = []
    for w in _WORD.findall((text or "").lower()):
        if len(w) < 2 or w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
        if len(w) >= 4:
            for i in range(len(w) - 2):
                out.append("~" + w[i:i + 3])
    return out


def _idf(df: int, n: int) -> float:
    return math.log((1 + n) / (1 + df)) + 1.0


def _vector(text: str, state: dict) -> dict[str, float]:
    df = state.get("df") or {}
    n = int(state.get("n") or 0)
    counts = Counter(_tokens(text))
    vec: dict[str, float] = {}
    for term, tf in counts.items():
        if term not in df:
            continue
        vec[term] = (1.0 + math.log(tf)) * _idf(int(df[term]), n)
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0:
        vec = {t: round(v / norm, 5) for t, v in vec.items()}
    return vec


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def _fit_state(texts: list[str]) -> dict:
    df: Counter = Counter()
    for text in texts:
        for term in set(_tokens(text)):
            df[term] += 1
    return {"df": dict(df), "n": len(texts)}


def _reindex_kb(owner: str, kb_id: str) -> dict:
    """Rebuild the TF-IDF embedding state for a knowledge base and store each chunk vector."""
    chunks = store.chunks_for_kb(owner, kb_id)
    if not chunks:
        store.set_kb_embed_state(owner, kb_id, {"df": {}, "n": 0}, "tfidf-local")
        return {"chunks": 0, "vocab": 0}
    state = _fit_state([c["text"] for c in chunks])
    con = store.connect()
    try:
        for c in chunks:
            vec = json.dumps(_vector(c["text"], state))
            con.execute("UPDATE ws_chunk SET vec=? WHERE owner=? AND id=?", (vec, owner, c["id"]))
        con.commit()
    finally:
        con.close()
    store.set_kb_embed_state(owner, kb_id, state, "tfidf-local")
    return {"chunks": len(chunks), "vocab": len(state["df"])}


def _is_header_row(row: list[str]) -> bool:
    non_empty = [c.strip() for c in row if str(c).strip()]
    if len(non_empty) < 2:
        return False
    text_cells = sum(1 for c in non_empty if not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?%?", c))
    return text_cells >= 2


def _format_table_rows(label: str, rows: list[list[Any]]) -> str:
    cleaned_rows = [["" if c is None else str(c).strip() for c in r] for r in rows]
    cleaned_rows = [r for r in cleaned_rows if any(r)]
    if not cleaned_rows:
        return ""
    if len(cleaned_rows) >= 2 and _is_header_row(cleaned_rows[0]):
        headers = [h or f"Col{i+1}" for i, h in enumerate(cleaned_rows[0])]
        lines = [f"[{label} | Columns: {', '.join(headers)}]"]
        for r in cleaned_rows[1:]:
            pairs = []
            for i, val in enumerate(r):
                if not val:
                    continue
                col = headers[i] if i < len(headers) else f"Col{i+1}"
                pairs.append(f"{col}: {val}")
            if pairs:
                lines.append(" | ".join(pairs))
        return "\n".join(lines)
    lines = [f"[{label}]"]
    for r in cleaned_rows:
        cells = [c for c in r if c]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _split_plain_chunk(text: str, size: int = 900, overlap: int = 140) -> list[str]:
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        cut = text.rfind("\n", start + size // 2, end)
        if cut == -1:
            cut = text.rfind(". ", start + size // 2, end)
            cut = cut + 1 if cut != -1 else end
        piece = text[start:cut].strip()
        if piece:
            chunks.append(piece)
        if cut >= len(text):
            break
        start = max(cut - overlap, start + 1)
        while start < cut and not text[start - 1].isspace():
            start += 1  # never begin a chunk in the middle of a word
    return chunks


def _chunk_text(text: str, size: int = 900, overlap: int = 140) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not text:
        return []
    # Table-RAG header propagation (arXiv:2410.04739 / arXiv:2506.10380):
    # keep active [Sheet: ... | Columns: ...] or [Table: ... | Columns: ...] header on every split chunk.
    if re.search(r"^\[(?:Sheet|Table):\s", text, flags=re.MULTILINE):
        sections = re.split(r"(?=^\[(?:Sheet|Table):\s)", text, flags=re.MULTILINE)
        out: list[str] = []
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            hdr = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                out.append(hdr)
                continue
            if len(sec) <= size:
                out.append(sec)
                continue
            budget = max(220, size - len(hdr) - 1)
            # Pack whole rows: a row cut in half loses its name or its price.
            block: list[str] = []
            for row in body.splitlines():
                if block and sum(len(x) + 1 for x in block) + len(row) > budget:
                    out.append(hdr + "\n" + "\n".join(block))
                    block = []
                if len(row) > budget:
                    out.extend(f"{hdr}\n{part}" for part in _split_plain_chunk(row, size=budget, overlap=min(overlap, budget // 3)))
                else:
                    block.append(row)
            if block:
                out.append(hdr + "\n" + "\n".join(block))
        return out
    return _split_plain_chunk(text, size=size, overlap=overlap)


# ── document extraction ─────────────────────────────────────────────────────
SUPPORTED_EXTS = {"pdf", "docx", "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "xlsx", "xls", "log"}


def _extract(filename: str, data: bytes) -> tuple[str, str]:
    """Return (text, error). Never silently drops a file: unknown formats return a clear error."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTS:
        return "", f"Unsupported file type '.{ext}' - supported: PDF, DOCX, TXT, MD, CSV, JSON, XLSX, XLS."
    try:
        if ext == "pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                return "", "PDF parsing is not installed on this server (needs pypdf)."
            reader = PdfReader(io.BytesIO(data))
            pages = []
            for i, page in enumerate(reader.pages):
                try:
                    ptxt = (page.extract_text() or "").strip()
                    if ptxt:
                        pages.append(f"[Page {i + 1}]\n{ptxt}")
                except Exception:  # noqa: BLE001
                    pass
            # Printed pages split words across lines ("de-\npendent"); rejoin them so search can find them.
            text = re.sub(r"(?<=[a-z])-[ ]?\n(?=[a-z])", "", "\n\n".join(pages)).strip()
            if not text:
                return "", "No selectable text found - this PDF may be scanned images (OCR is not available)."
            return text, ""
        if ext == "docx":
            try:
                import docx  # python-docx
            except ImportError:
                return "", "DOCX parsing is not installed on this server (needs python-docx)."
            doc = docx.Document(io.BytesIO(data))
            parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
            for table in doc.tables:
                t_rows = [[c.text.strip() for c in row.cells] for row in table.rows]
                fmt = _format_table_rows(f"Table: {filename}", t_rows)
                if fmt:
                    parts.append(fmt)
            return "\n\n".join(parts).strip(), ""
        if ext in ("xlsx", "xlsm"):
            try:
                import openpyxl
            except ImportError:
                return "", "Excel parsing is not installed on this server (needs openpyxl)."
            wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            blocks = []
            for ws in wb.worksheets:
                rows = [list(r) for r in ws.iter_rows(values_only=True)]
                fmt = _format_table_rows(f"Sheet: {ws.title}", rows)
                if fmt:
                    blocks.append(fmt)
            wb.close()
            return "\n\n".join(blocks).strip(), ""
        if ext == "xls":
            try:
                import xlrd
            except ImportError:
                return "", "Legacy .xls parsing is not installed on this server (needs xlrd)."
            book = xlrd.open_workbook(file_contents=data)
            blocks = []
            for sheet in book.sheets():
                rows = [[sheet.cell_value(r, c) for c in range(sheet.ncols)] for r in range(sheet.nrows)]
                fmt = _format_table_rows(f"Sheet: {sheet.name}", rows)
                if fmt:
                    blocks.append(fmt)
            return "\n\n".join(blocks).strip(), ""
        decoded = ""
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                decoded = data.decode(enc).strip()
                break
            except UnicodeDecodeError:
                continue
        if not decoded:
            decoded = data.decode("utf-8", errors="replace").strip()
        if ext in ("csv", "tsv") and decoded:
            try:
                delim = "\t" if ext == "tsv" else ","
                parsed_rows = [r for r in csv.reader(io.StringIO(decoded), delimiter=delim) if any(str(c).strip() for c in r)]
                if len(parsed_rows) >= 2 and _is_header_row(parsed_rows[0]):
                    return _format_table_rows(f"Table: {filename}", parsed_rows), ""
            except Exception:  # noqa: BLE001
                pass
        return decoded, ""
    except Exception as exc:  # noqa: BLE001
        return "", f"Could not read this {ext.upper()} file: {type(exc).__name__}"


_RETRIEVAL_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"timing", "timings", "open", "opening", "close", "closing", "schedule", "hours", "hour"}),
    frozenset({"rate", "rates", "cost", "fee", "fees", "charge", "charges", "tariff", "price", "prices"}),
    frozenset({"panel", "panels", "test", "tests", "checkup", "profile", "package", "packages"}),
    frozenset({"cancel", "cancellation", "refund"}),
    frozenset({"waiver", "discount", "scholarship"}),
    frozenset({"doorstep", "pickup", "home", "collection"}),
    frozenset({"receive", "received", "deliver", "delivered", "delivery", "report", "reports", "whatsapp", "email"}),
    frozenset({"turnaround", "duration", "hours", "hour", "fasting"}),
)


def _expand_retrieval_query(query: str) -> str:
    raw = [w for w in _WORD.findall(str(query or "").lower()) if len(w) >= 2]
    seen = set(raw)
    extras: list[str] = []
    for w in raw:
        for grp in _RETRIEVAL_SYNONYM_GROUPS:
            if w in grp:
                for s in sorted(grp):
                    if s not in seen:
                        seen.add(s)
                        extras.append(s)
                        if len(extras) >= 10:
                            return (str(query or "") + " " + " ".join(extras)).strip()
    return (str(query or "") + (" " + " ".join(extras) if extras else "")).strip()


_MATCH_PASSAGES = 12  # passages read by the built-in matcher; language models still get top_k


# ── retrieval + grounded answers (Hybrid TF-IDF Cosine + BM25 RRF + Override + Refusal-First) ──
_kb_index_cache: OrderedDict[tuple[str, str], tuple[tuple, dict]] = OrderedDict()
_kb_index_lock = threading.Lock()
_KB_INDEX_MAX_CHUNKS = 6000  # across all cached knowledge bases, to bound memory


def _kb_index(owner: str, kb_id: str, embed_state: str) -> dict:
    """Parsed chunks, vectors and word counts for a knowledge base, rebuilt only when it changes."""
    sig = (embed_state, *store.kb_signature(owner, kb_id))
    key = (owner, kb_id)
    with _kb_index_lock:
        hit = _kb_index_cache.get(key)
        if hit and hit[0] == sig:
            _kb_index_cache.move_to_end(key)
            return hit[1]
    chunks = store.chunks_for_kb(owner, kb_id)
    vecs = []
    for c in chunks:
        try:
            vecs.append(json.loads(c.get("vec") or "{}"))
        except ValueError:
            vecs.append({})
    idx = {"state": json.loads(embed_state or "{}"), "chunks": chunks, "vecs": vecs, "bm25": _bm25_index(chunks)}
    with _kb_index_lock:
        _kb_index_cache[key] = (sig, idx)
        _kb_index_cache.move_to_end(key)
        while len(_kb_index_cache) > 1 and sum(len(v[1]["chunks"]) for v in _kb_index_cache.values()) > _KB_INDEX_MAX_CHUNKS:
            _kb_index_cache.popitem(last=False)
    return idx


def _retrieve(owner: str, kb_id: str, query: str, top_k: int = 4) -> list[dict]:
    kb = store.get_kb(owner, kb_id)
    if not kb:
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    idx = _kb_index(owner, kb_id, kb.get("embed_state") or "{}")
    state, chunks = idx["state"], idx["chunks"]
    if not chunks:
        return []
    expanded_q = _expand_retrieval_query(query)
    qv = _vector(expanded_q, state) if state.get("df") else {}
    vec_scores: dict[str, float] = {}
    if qv:
        for c, vec in zip(chunks, idx["vecs"]):
            sc = _cosine(qv, vec)
            if sc > 0.04:
                vec_scores[c["id"]] = sc
    bm25_map = _bm25_scores(expanded_q, chunks, index=idx["bm25"])
    if not vec_scores and not bm25_map:
        if answer_matcher.is_overview_query(query):
            return [
                {
                    "chunk_id": c["id"], "doc_id": c.get("doc_id") or "", "doc": c.get("doc_name") or "",
                    "ord": c["ord"], "score": 0.75, "vec_score": 0.0, "bm25_score": 0.0,
                    "snippet": (c["text"] or "")[:280], "text": c["text"],
                }
                for c in chunks[: max(1, min(top_k, len(chunks)))]
            ]
        return []
    # Reciprocal Rank Fusion over vector + BM25/exact-code rankings
    vec_ranked = {cid: idx + 1 for idx, (cid, _) in enumerate(sorted(vec_scores.items(), key=lambda x: x[1], reverse=True))}
    bm25_ranked = {cid: idx + 1 for idx, (cid, _) in enumerate(sorted(bm25_map.items(), key=lambda x: x[1], reverse=True))}
    max_bm25 = max(bm25_map.values(), default=1.0)
    exact_q = set(_exact_codes(query))
    section = re.search(r"\b(?:section|sec\.?|clause|article|rule)\s+(\d+[a-z]?)\b", query, re.I)
    section_rx = re.compile(rf"(?m)^\W*{re.escape(section.group(1))}\.\s", re.I) if section else None
    by_id = {c["id"]: c for c in chunks}
    candidates = set(vec_ranked.keys()) | set(bm25_ranked.keys())
    scored = []
    for cid in candidates:
        c = by_id[cid]
        vs = vec_scores.get(cid, 0.0)
        bs = bm25_map.get(cid, 0.0)
        norm_bs = bs / max(max_bm25, 1e-6) if bs > 0 else 0.0
        rrf = (1.0 / (60.0 + vec_ranked[cid]) if cid in vec_ranked else 0.0) + (
            1.0 / (60.0 + bm25_ranked[cid]) if cid in bm25_ranked else 0.0
        )
        # Light rerank: boost exact SKU/code matches so product IDs rank #1
        low_txt = (c.get("text") or "").lower()
        code_bonus = 0.02 if any(code in low_txt for code in exact_q) else 0.0
        if section_rx and section_rx.search(c.get("text") or ""):
            code_bonus += 0.5  # the numbered section itself, not a passing mention of it
        rank = 0.55 * vs + 0.30 * norm_bs + 10.0 * rrf + code_bonus
        if vs <= 0.04 and bs <= 0.2:
            continue
        scored.append({
            "chunk_id": cid,
            "doc_id": c.get("doc_id") or "",
            "doc": c.get("doc_name") or "",
            "ord": c["ord"],
            "score": min(1.0, round(rank, 4)),
            "rank": rank,
            "vec_score": round(vs, 4),
            "bm25_score": round(bs, 4),
            "snippet": (c["text"] or "")[:280],
            "text": c["text"],
        })
    scored.sort(key=lambda x: (x["rank"], x["bm25_score"], x["vec_score"]), reverse=True)
    if not scored and answer_matcher.is_overview_query(query):
        return [
            {
                "chunk_id": c["id"], "doc_id": c.get("doc_id") or "", "doc": c.get("doc_name") or "",
                "ord": c["ord"], "score": 0.75, "vec_score": 0.0, "bm25_score": 0.0,
                "snippet": (c["text"] or "")[:280], "text": c["text"],
            }
            for c in chunks[: max(1, min(top_k, len(chunks)))]
        ]
    return scored[: max(1, min(top_k, _MATCH_PASSAGES))]


def _with_following_chunks(owner: str, kb_id: str, hits: list[dict], top: int = 3) -> list[dict]:
    """Add the chunk after each of the best hits: a rule and its figure are often split across two."""
    have = {h["chunk_id"] for h in hits}
    extra = []
    for h in hits[:top]:
        c = store.get_chunk_at(owner, kb_id, h["doc_id"], h["ord"] + 1)
        if c and c["id"] not in have:
            have.add(c["id"])
            extra.append({**h, "chunk_id": c["id"], "ord": c["ord"], "snippet": (c["text"] or "")[:280], "text": c["text"]})
    return hits + extra


def _extractive_grounded_answer(question: str, passages: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-token extractive citation synthesizer with strict lexical abstention.

    Works on cloud serverless without Ollama or paid LLM API keys: scores individual
    rows/sentences inside retrieved passages, cites them verbatim as [1]/[2], and
    refuses whenever no line actually shares meaningful query terms or exact codes.
    """
    found = answer_matcher.answer(question, passages)
    if found is None:
        return {"ok": True, "refused": True, "reply": REFUSAL_TEXT, "cited": []}
    reply, cited = found
    return {"ok": True, "refused": False, "reply": reply, "cited": cited}


def _source_quote(answer: str, text: str) -> str:
    """The one line of a passage that matches the answer best, so readers see the proof and not a whole table."""
    words = set(re.findall(r"\w+", answer.lower()))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not re.match(r"\[(Page \d+|Table:|Sheet:)", ln.strip())]
    best = max(lines, key=lambda ln: len(words & set(re.findall(r"\w+", ln.lower()))), default="")
    return best.replace(" | ", ", ")[:300]


def _grounded(owner: str, question: str, kb_id: str, model: str, instructions: str = "",
              top_k: int = 4) -> dict:
    result = _grounded_answer(owner, question, kb_id, model, instructions, top_k)
    for c in result["citations"]:
        c["quote"] = _source_quote(result["answer"], result["passages"][c["n"] - 1]["text"])
    return result


def _grounded_answer(owner: str, question: str, kb_id: str, model: str, instructions: str = "",
                     top_k: int = 4) -> dict:
    """Check approved Q&A overrides first, then retrieve hybrid RRF passages with refusal-first citations."""
    # Step A: Instant approved Q&A override (<10ms, deterministic, zero LLM cost)
    ov = store.find_matching_override(owner, kb_id, question)
    if ov:
        note = (ov.get("source_note") or ov["approved_answer"])[:400]
        return {
            "answer": ov["approved_answer"],
            "passages": [{"n": 1, "doc": "Approved Answer Override", "ord": 0, "score": 1.0, "text": ov["approved_answer"]}],
            "citations": [{"n": 1, "doc": "Approved Answer Override", "ord": 0, "chunk_id": ov["id"], "score": 1.0, "passage": note}],
            "model": model or "approved-override",
            "latency_ms": 1,
            "citations_valid": True,
            "model_cited": True,
            "override_hit": True,
            "override_id": ov["id"],
            "refused": False,
        }
    # Step B: Hybrid RRF retrieval + strict Refusal-First guard
    hits = _retrieve(owner, kb_id, question, max(top_k, _MATCH_PASSAGES)) if kb_id else []
    if hits:
        hits = _with_following_chunks(owner, kb_id, hits)
    if kb_id and not hits:
        # Search can miss spelling variants ("wifi" / "Wi-Fi"); small documents can be checked in full.
        chunks = store.chunks_for_kb(owner, kb_id)
        if len(chunks) <= 8:
            hits = [{"doc": c.get("doc_name") or "", "ord": c["ord"], "chunk_id": c["id"], "score": 0.0, "text": c["text"] or ""}
                    for c in chunks]
            if not answer_matcher.best_lines(question, [{"n": 1, "text": h["text"]} for h in hits]):
                hits = []
    passages = [
        {"n": i + 1, "doc": h["doc"], "ord": h.get("ord", 0), "chunk_id": h.get("chunk_id", ""),
         "score": h["score"], "text": h["text"][:900]}
        for i, h in enumerate(hits)
    ]
    if not passages:
        return {
            "answer": None,
            "refused": True,
            "refusal_message": REFUSAL_TEXT,
            "passages": [],
            "citations": [],
            "override_hit": False,
            "model": model or BUILTIN_EXTRACTIVE_MODEL,
            "detail": REFUSAL_TEXT,
        }
    # Step B2: Zero-Token Extractive Citation RAG (works with zero API keys / zero Ollama)
    if not (model or "").strip() or (model or "").strip() == BUILTIN_EXTRACTIVE_MODEL:
        t_ext = time.time()
        ext = _extractive_grounded_answer(question, passages)
        ext_ms = int((time.time() - t_ext) * 1000)
        if ext["refused"]:
            return {
                "answer": None,
                "refused": True,
                "refusal_message": REFUSAL_TEXT,
                "passages": passages,
                "citations": [],
                "model": BUILTIN_EXTRACTIVE_MODEL,
                "latency_ms": ext_ms,
                "override_hit": False,
                "detail": REFUSAL_TEXT,
            }
        citations = [
            {"n": n, "doc": passages[n - 1]["doc"], "ord": passages[n - 1].get("ord", 0),
             "chunk_id": passages[n - 1].get("chunk_id", ""), "score": passages[n - 1]["score"],
             "passage": passages[n - 1]["text"][:400]}
            for n in ext["cited"]
        ]
        return {
            "answer": ext["reply"],
            "passages": passages,
            "citations": citations,
            "model": BUILTIN_EXTRACTIVE_MODEL,
            "latency_ms": ext_ms,
            "citations_valid": True,
            "model_cited": True,
            "override_hit": False,
            "refused": False,
        }
    # Step C: Grounded answer strictly citing numbered passages
    ctx = "\n\n".join(f"[{p['n']}] ({p['doc']} · Chunk #{p['ord']})\n{p['text']}" for p in passages[:top_k])
    system = (
        "You answer the user's question using ONLY the numbered passages below. "
        "Cite the passages you used as [1], [2]. If the passages do not contain the answer, respond: "
        f"\"{REFUSAL_TEXT}\" — do not invent facts.\n\n" + ctx
    )
    if instructions:
        system += "\n\nAdditional instructions: " + instructions
    res = _chat(owner, model, [{"role": "user", "content": question}], system=system, max_tokens=700,
                temperature=0.0)
    if not res["ok"]:
        exact = answer_matcher.answer(question, passages)
        if exact:
            text, nums = exact
            return {
                "answer": text,
                "passages": passages,
                "citations": [
                    {"n": n, "doc": passages[n - 1]["doc"], "ord": passages[n - 1].get("ord", 0),
                     "chunk_id": passages[n - 1].get("chunk_id", ""), "score": passages[n - 1]["score"],
                     "passage": passages[n - 1]["text"][:400]}
                    for n in nums
                ],
                "model": BUILTIN_EXTRACTIVE_MODEL,
                "latency_ms": res["latency_ms"],
                "citations_valid": True,
                "model_cited": True,
                "override_hit": False,
                "refused": False,
            }
        return {"answer": None, "passages": passages, "citations": [], "model": model,
                "error": res["error"], "latency_ms": res["latency_ms"], "override_hit": False, "refused": False}
    reply_low = (res["reply"] or "").lower()
    model_refused = (
        any(ph in reply_low for ph in (
            "couldn't find this in your approved documents",
            "could not find this in your approved documents",
            "not mentioned in the provided",
            "not found in the provided",
            "does not contain",
            "no information about",
        ))
        or not re.search(r"\w", re.sub(r"\[\d+\]", "", reply_low))
    )
    if model_refused or not answer_matcher.is_supported(question, res["reply"], passages):
        # The model refused, or stated a figure the document does not support. Use the exact
        # matching line when there is one; otherwise refuse rather than guess.
        exact = answer_matcher.answer(question, passages)
        if exact:
            text, nums = exact
            return {
                "answer": text,
                "passages": passages,
                "citations": [
                    {"n": n, "doc": passages[n - 1]["doc"], "ord": passages[n - 1].get("ord", 0),
                     "chunk_id": passages[n - 1].get("chunk_id", ""), "score": passages[n - 1]["score"],
                     "passage": passages[n - 1]["text"][:400]}
                    for n in nums
                ],
                "model": BUILTIN_EXTRACTIVE_MODEL,
                "latency_ms": res["latency_ms"],
                "citations_valid": True,
                "model_cited": True,
                "override_hit": False,
                "refused": False,
            }
        return {
            "answer": None,
            "refused": True,
            "refusal_message": REFUSAL_TEXT,
            "passages": passages,
            "citations": [],
            "model": model,
            "latency_ms": res["latency_ms"],
            "override_hit": False,
            "detail": REFUSAL_TEXT,
        }
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", res["reply"]) if 1 <= int(n) <= len(passages)})
    model_cited = bool(cited)
    if not cited:
        cited = list(range(1, min(len(passages), 2) + 1))
    citations = [
        {"n": n, "doc": passages[n - 1]["doc"], "ord": passages[n - 1].get("ord", 0),
         "chunk_id": passages[n - 1].get("chunk_id", ""), "score": passages[n - 1]["score"],
         "passage": passages[n - 1]["text"][:400]}
        for n in cited
    ]
    return {"answer": res["reply"], "passages": passages, "citations": citations, "model": model,
            "latency_ms": res["latency_ms"], "citations_valid": model_cited, "model_cited": model_cited,
            "override_hit": False, "refused": False}


def _default_model(owner: str, use_local: bool = True) -> str:
    """The saved default model, or the first model that is actually available right now."""
    saved = (store.get_setting(owner).get("default_model") or "").strip()
    if saved:
        return saved
    local = _ollama_models() if use_local else []
    if local:
        return "ollama:" + local[0]
    for provider in PROVIDER_NAMES:
        if _vault_secret(owner, provider).get("key"):
            rows = {r["provider"]: r for r in store.get_providers(owner)}
            base = (rows.get(provider) or {}).get("base_url") or {
                "anthropic": "https://api.anthropic.com",
                "openai": "https://api.openai.com/v1",
                "hf": "https://router.huggingface.co/v1"}[provider]
            models = _cloud_models(provider, base, _vault_secret(owner, provider).get("key", ""))
            if models:
                return f"{provider}:{models[0]}"
    return ""


def _answer_model(owner: str, kb_id: str) -> str:
    """Model for an answer when the user has not chosen one.

    With documents attached, the built-in citation engine answers at once. A local Ollama model is
    used only if the user picks it: the first installed one may be slow or not a chat model at all.
    """
    if not kb_id:
        return _default_model(owner)
    return _default_model(owner, use_local=False) or BUILTIN_EXTRACTIVE_MODEL


def _assistant_system(asst: dict) -> str:
    parts = ["You are a helpful AI assistant."]
    if asst.get("name"):
        parts.append(f"Your name is {asst['name']}.")
    if asst.get("description"):
        parts.append(f"Description: {asst['description']}.")
    if asst.get("instructions"):
        parts.append("Instructions: " + asst["instructions"])
    if asst.get("language"):
        parts.append(f"Reply in {asst['language']}.")
    if asst.get("style"):
        parts.append(f"Response style: {asst['style']}.")
    return " ".join(parts)


# ── pydantic models ─────────────────────────────────────────────────────────
class KbIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = 4


class DocTextIn(BaseModel):
    name: str = Field(default="note.txt", max_length=200)
    text: str = Field(min_length=1)


class AssistantIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    instructions: str = ""
    model: str = ""
    kb_id: str = ""
    language: str = "English"
    style: str = "Friendly"
    tools: list[str] = []


class AssistantTestIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    instructions: str = ""
    description: str = ""
    model: str = ""
    kb_id: str = ""
    language: str = "English"
    style: str = "Friendly"
    name: str = "Assistant"


class AgentIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    instructions: str = ""
    model: str = ""
    kb_id: str = ""
    tools: list[str] = []


class AgentRunIn(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    approve_actions: bool = False


class WorkflowIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    nodes: list[dict[str, Any]] = []


class WorkflowRunIn(BaseModel):
    input: str = Field(default="", max_length=4000)


class EvalIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    models: list[str] = []
    kb_id: str = ""


class DeployIn(BaseModel):
    assistant_id: str


class AppChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class FeedbackIn(BaseModel):
    kind: str = "bug"
    message: str = Field(min_length=1, max_length=2000)
    page: str = ""


# Fixed on purpose: an address chosen by the caller would let them reach our internal network.
PROVIDER_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "hf": "https://router.huggingface.co/v1",
}


class ProviderIn(BaseModel):
    provider: str
    api_key: str = ""
    model: str = ""


class SettingIn(BaseModel):
    default_model: str = ""
    mode: str = ""


class CorrectionProposeIn(BaseModel):
    kb_id: str = ""
    question: str = Field(min_length=2, max_length=2000)
    wrong_answer: str = Field(default="", max_length=4000)
    suggested_answer: str = Field(default="", max_length=4000)
    source_note: str = Field(default="", max_length=500)


class CorrectionApproveIn(BaseModel):
    approved: bool = False
    approved_answer: str = Field(min_length=1, max_length=4000)
    source_note: str = Field(default="", max_length=500)


class CorrectionExportIn(BaseModel):
    kb_id: str = ""
    name: str = Field(default="approved-fixes-dataset.jsonl", max_length=160)


class EvalSuiteCaseIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    expected_keywords: list[str] = Field(default_factory=list)
    should_refuse: bool = False


class AssistantEvalSuiteIn(BaseModel):
    cases: list[EvalSuiteCaseIn] = Field(default_factory=list)
    include_overrides: bool = True
    run_llm: bool = False


# ── routes: models, providers, settings ─────────────────────────────────────
@router.get("/health")
def ws_health():
    return {"ok": True, "service": "kaveri-workspace", "version": "1.0.0"}


@router.get("/models")
def ws_models(request: Request):
    owner = _owner(request)
    providers = _provider_rows(owner)
    models: list[dict] = []
    for p, info in providers.items():
        for mid in info["models"]:
            models.append({"id": mid, "provider": p, "label": mid.split(":", 1)[1],
                           "connected": True, "available": True})
    models.append({
        "id": BUILTIN_EXTRACTIVE_MODEL,
        "provider": "builtin",
        "label": "Zero-Token Citation RAG (PDF/Excel · Instant · $0)",
        "connected": True,
        "available": True,
    })
    setting = store.get_setting(owner)
    return {"models": models, "providers": providers, "default_model": setting.get("default_model", "")}


@router.get("/providers")
def ws_providers(request: Request):
    owner = _owner(request)
    return {"providers": _provider_rows(owner)}


@router.post("/providers/connect")
def ws_connect_provider(req: ProviderIn, request: Request):
    owner = _owner(request)
    provider = (req.provider or "").strip().lower()
    if provider not in PROVIDER_NAMES:
        raise HTTPException(status_code=422, detail="Provider must be one of: anthropic, openai, hf.")
    key = (req.api_key or "").strip()
    if not key:
        raise HTTPException(status_code=422, detail="Paste the provider API key to connect.")
    base = PROVIDER_URLS[provider]

    # real verification before we ever say "connected"
    if provider == "hf":
        if not hf_account.check_token(key)[1]:
            raise HTTPException(status_code=422, detail=f"This token is not allowed to run language models. {hf_account.ALLOW_CHAT}")
    models = _cloud_models(provider, base, key)
    if not models:
        raise HTTPException(status_code=422,
                            detail="The provider rejected that key. Nothing was saved - check the key and try again.")
    chosen = (req.model or (models[0] if models else "")).strip()
    meta = {"base_url": base, "model": chosen}
    _vault_save(owner, provider, {"key": key}, meta, _hint(key))
    if provider == "hf":
        connectors_vault.delete(owner, _HF_OFF)
    store.set_provider(owner, provider, base, chosen, "connected", f"{len(models)} model(s) verified")
    return {"ok": True, "provider": provider, "connected": True, "models": models[:20],
            "default_model": chosen, "hint": _hint(key)}


@router.post("/providers/hf/use-account")
def ws_use_hugging_face_account(request: Request):
    """Switch language models on again with the Hugging Face account that is already connected."""
    owner = _owner(request)
    account = connectors_vault.get_secret(owner, "huggingface") or {}
    if not account.get("token"):
        raise HTTPException(status_code=422, detail="Connect your Hugging Face account first.")
    if not hf_account.check_token(account["token"])[1]:
        raise HTTPException(status_code=422, detail=f"This token is not allowed to run language models. {hf_account.ALLOW_CHAT}")
    connectors_vault.delete(owner, _HF_OFF)
    return {"ok": True}


@router.delete("/providers/{provider}")
def ws_disconnect_provider(provider: str, request: Request):
    owner = _owner(request)
    if provider not in PROVIDER_NAMES:
        raise HTTPException(status_code=404, detail="Unknown provider.")
    connectors_vault.delete(owner, f"ws_{provider}")
    if provider == "hf":  # the account itself stays connected for training
        connectors_vault.save(owner, _HF_OFF, {"off": "1"}, {}, "", "verified")
    store.delete_provider(owner, provider)
    return {"ok": True, "provider": provider, "connected": False}


@router.get("/settings")
def ws_get_settings(request: Request):
    owner = _owner(request)
    return {"settings": store.get_setting(owner)}


@router.put("/settings")
def ws_put_settings(req: SettingIn, request: Request):
    owner = _owner(request)
    fields = {}
    if req.default_model:
        fields["default_model"] = req.default_model
    if req.mode in ("beginner", "advanced"):
        fields["mode"] = req.mode
    return {"settings": store.set_setting(owner, **fields)}


# ── routes: dashboard ───────────────────────────────────────────────────────
@router.get("/dashboard")
def ws_dashboard(request: Request):
    owner = _owner(request)
    providers = _provider_rows(owner)
    setting = store.get_setting(owner)
    available = sum(1 for p in providers.values() if p["connected"])
    return {
        "counts": store.counts(owner),
        "providers": providers,
        "default_model": setting.get("default_model", ""),
        "mode": setting.get("mode", "beginner"),
        "models_available": available,
        "recent": store.list_runs(owner, limit=12),
        "knowledge_bases": [{"id": k["id"], "name": k["name"], "chunks": k["embed_engine"]}
                            for k in store.list_kbs(owner)],
    }


# ── profile: everything the signed-in user owns (models trained, runs, datasets, activity) ──
@router.get("/profile")
def ws_profile(request: Request):
    owner = _owner(request)
    setting = store.get_setting(owner)
    providers = _provider_rows(owner)
    counts = dict(store.counts(owner))
    out: dict[str, Any] = {
        "ok": True,
        "user": {"email": owner, "initials": (owner.split("@")[0][:2] or "?").upper(), "org": "", "role": "user",
                 "member_since": "", "last_login": "", "verified": False, "is_admin": False},
        "providers": providers,
        "default_model": setting.get("default_model", ""),
        "mode": setting.get("mode", "beginner"),
        "counts": counts,
        "models": [],
        "training_runs": [],
        "datasets": [],
        "recent_runs": store.list_runs(owner, limit=10),
        "feedback": store.list_feedback(owner, limit=5),
        "knowledge_bases": [],
    }
    try:
        import datetime as _dt
        import db as _db
        _db.init_db()

        def _iso(v: Any) -> str:
            if v in (None, ""):
                return ""
            if isinstance(v, (int, float)):
                return _dt.datetime.fromtimestamp(float(v), _dt.timezone.utc).isoformat()
            return str(v)

        admin_emails = {e.strip().lower() for e in (os.environ.get("KAVERI_ADMIN_EMAILS") or "").split(",") if e.strip()}
        admin_email = (os.environ.get("KAVERI_ADMIN_EMAIL") or "").strip().lower()
        with _db.get_db() as conn:
            u = conn.execute("SELECT * FROM users WHERE email=?", (owner.lower(),)).fetchone()
            synced_org = ""
            try:
                import v3_enduser_service as _v3_svc
                synced_org = _v3_svc.get_synced_org(owner, fallback=(dict(u).get("org") or "") if u else "")
            except Exception:
                synced_org = (dict(u).get("org") or "") if u else ""
            if u:
                u = dict(u)
                out["user"] = {
                    "email": owner, "initials": (owner.split("@")[0].replace("_", ".").replace("-", ".")[:2] or "?").upper(),
                    "org": synced_org or u.get("org") or "", "role": u.get("role") or "user",
                    "member_since": _iso(u.get("created_at")), "last_login": _iso(u.get("last_login")),
                    "verified": bool(u.get("email_verified")),
                    "is_admin": str(u.get("role") or "").lower() == "admin" or owner.lower() in admin_emails or owner.lower() == admin_email,
                }
            elif synced_org:
                out["user"]["org"] = synced_org
            for m in conn.execute("SELECT * FROM v3_models WHERE owner_email=? ORDER BY created_at DESC", (owner.lower(),)).fetchall():
                m = dict(m)
                try:
                    man = json.loads(m.get("sha256_manifest_json") or "{}") or {}
                except Exception:
                    man = {}
                files = list(man.keys()) if isinstance(man, dict) else []
                weights = [f for f in files if f.lower().endswith((".safetensors", ".bin", ".gguf", ".pt"))]
                ad = str(m.get("artifact_dir") or "")
                out["models"].append({"id": m["id"], "name": m.get("name") or "", "base_model_id": m.get("base_model_id") or "",
                                      "hf_repo_id": m.get("hf_repo_id") or "", "status": m.get("status") or "", "run_id": m.get("run_id") or "",
                                      "created_at": _iso(m.get("created_at")), "files": len(files), "weights": len(weights),
                                      "artifact_present": bool(ad and os.path.isdir(ad)), "published_url": m.get("published_url") or ""})
            for r in conn.execute("SELECT * FROM v3_training_runs WHERE owner_email=? ORDER BY created_at DESC LIMIT 25", (owner.lower(),)).fetchall():
                r = dict(r)
                try:
                    arts = json.loads(r.get("artifacts_json") or "{}") or {}
                except Exception:
                    arts = {}
                out["training_runs"].append({"id": r["id"], "output_model_name": r.get("output_model_name") or "", "base_model_id": r.get("base_model_id") or "",
                                             "status": r.get("status") or "", "progress": int(r.get("progress") or 0),
                                             "created_at": _iso(r.get("created_at")), "updated_at": _iso(r.get("updated_at") or r.get("created_at")),
                                             "model_id": (arts.get("model_id") if isinstance(arts, dict) else "") or "",
                                             "weights": len(arts.get("weights") or []) if isinstance(arts, dict) else 0})
            for d in conn.execute("SELECT * FROM v3_user_datasets WHERE owner_email=? ORDER BY created_at DESC LIMIT 25", (owner.lower(),)).fetchall():
                d = dict(d)
                out["datasets"].append({"id": d["id"], "name": d.get("name") or "", "source": d.get("source") or "",
                                        "row_count": int(d.get("row_count") or 0), "status": d.get("status") or "", "created_at": _iso(d.get("created_at"))})
            try:
                out["counts"]["v3_evaluations"] = int(conn.execute("SELECT COUNT(*) FROM v3_evaluations WHERE owner_email=?", (owner.lower(),)).fetchone()[0])
            except Exception:
                pass
            try:
                out["counts"]["autopilot_runs"] = int(conn.execute("SELECT COUNT(*) FROM v3_autopilot_runs WHERE owner_email=?", (owner.lower(),)).fetchone()[0])
            except Exception:
                pass
            try:
                out["counts"]["projects"] = int(conn.execute("SELECT COUNT(*) FROM v3_projects WHERE owner_email=?", (owner.lower(),)).fetchone()[0])
            except Exception:
                pass
        out["knowledge_bases"] = [{"id": k["id"], "name": k["name"], "description": k.get("description") or "",
                                   "engine": k.get("embed_engine") or "", "created_at": k.get("created_at")} for k in store.list_kbs(owner)]
        out["counts"]["chunks"] = sum(int(d.get("chunks") or 0) for d in out["knowledge_bases"]) if False else out["counts"].get("chunks", 0)
    except Exception:
        pass
    try:
        out["counts"]["feedback"] = len(store.list_feedback(owner, limit=500))
    except Exception:
        pass
    out["counts"]["models"] = len(out["models"])
    out["counts"]["models_trained"] = sum(1 for m in out["models"] if str(m.get("status") or "").lower() in ("ready", "trained", "verified", "published", "completed"))
    out["counts"]["training_runs"] = len(out["training_runs"])
    out["counts"]["datasets"] = len(out["datasets"])
    return out


# ── routes: chat ────────────────────────────────────────────────────────────
@router.post("/chat")
def ws_chat(req: ChatIn, request: Request):
    owner = _owner(request)
    t0 = time.time()
    setting = store.get_setting(owner)
    model = req.model or _default_model(owner)
    history = req.messages or ([{"role": "user", "content": req.message}] if req.message else [])
    history = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))[:8000]}
               for m in history if isinstance(m, dict) and m.get("content")][-12:]
    if not history:
        raise HTTPException(status_code=422, detail="Write a message first.")

    if req.kb_id:
        grounded = _grounded(owner, history[-1]["content"], req.kb_id, model, instructions=req.system)
        answer = grounded.get("answer")
        err = grounded.get("error") or grounded.get("detail")
        if answer:
            store.add_run(owner, "chat", "", f"chat with knowledge base: {history[-1]['content'][:80]}",
                          "ok", int((time.time() - t0) * 1000),
                          {"model": model, "citations": grounded["citations"], "override_hit": bool(grounded.get("override_hit"))})
            return {"ok": True, "reply": answer, "model": grounded.get("model") or model,
                    "latency_ms": grounded.get("latency_ms", 0), "citations": grounded["citations"],
                    "passages": grounded["passages"], "override_hit": bool(grounded.get("override_hit")),
                    "refused": False}
        if grounded.get("refused"):
            refusal_msg = grounded.get("refusal_message") or REFUSAL_TEXT
            store.add_run(owner, "chat", "", f"refused (no doc match): {history[-1]['content'][:80]}",
                          "ok", int((time.time() - t0) * 1000), {"refused": True})
            return {"ok": True, "reply": refusal_msg, "model": model, "latency_ms": int((time.time() - t0) * 1000),
                    "citations": [], "passages": [], "override_hit": False, "refused": True}
        if err and not grounded.get("passages"):
            raise HTTPException(status_code=422, detail=err)
        return {"ok": False, "reply": "", "model": model, "error": err or "The model did not answer.",
                "passages": grounded.get("passages", []), "citations": [], "override_hit": False, "refused": False}

    if not (model or "").strip():
        raise HTTPException(status_code=422, detail="No model selected. Pick a model or connect one first.")

    res = _chat(owner, model, history, system=req.system, max_tokens=req.max_tokens, temperature=req.temperature)
    if not res["ok"]:
        raise HTTPException(status_code=502, detail=res["error"])
    store.add_run(owner, "chat", "", f"chat: {history[-1]['content'][:80]}", "ok", res["latency_ms"],
                  {"model": model, "provider": res["provider"]})
    return {"ok": True, "reply": res["reply"], "model": model, "provider": res["provider"],
            "latency_ms": res["latency_ms"]}


# ── routes: knowledge bases ─────────────────────────────────────────────────
@router.get("/kb")
def ws_list_kb(request: Request):
    owner = _owner(request)
    items = []
    for k in store.list_kbs(owner):
        kb = dict(k)
        kb.pop("embed_state", None)
        kb["documents"] = len(store.list_docs(owner, kb["id"]))
        kb["chunks"] = len(store.chunks_for_kb(owner, kb["id"]))
        items.append(kb)
    return {"knowledge_bases": items}


@router.post("/kb")
def ws_create_kb(req: KbIn, request: Request):
    owner = _owner(request)
    kb = store.create_kb(owner, req.name, req.description)
    store.add_run(owner, "kb", kb["id"], f"created knowledge base '{kb['name']}'", "ok", 0)
    kb.pop("embed_state", None)
    return {"ok": True, "knowledge_base": kb}


@router.delete("/kb/{kb_id}")
def ws_delete_kb(kb_id: str, request: Request):
    owner = _owner(request)
    if not store.delete_kb(owner, kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    return {"ok": True}


@router.get("/kb/{kb_id}/documents")
def ws_kb_docs(kb_id: str, request: Request):
    owner = _owner(request)
    if not store.get_kb(owner, kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    chunks = store.chunks_for_kb(owner, kb_id)[:4]
    return {
        "documents": store.list_docs(owner, kb_id),
        "suggested_questions": answer_matcher.suggest_questions([c.get("text") or "" for c in chunks]),
    }


def _index_bytes_into_kb(owner: str, kb_id: str, filename: str, data: bytes) -> dict[str, Any]:
    """Validate, DPDP-scrub, atomically replace same-filename stale docs, reindex & sync live deploys."""
    norm_name = filename.strip().lower()
    existing_same = [d for d in store.list_docs(owner, kb_id) if str(d.get("name") or "").strip().lower() == norm_name]
    if len(data) > 25 * 1024 * 1024:
        doc = store.add_doc(owner, kb_id, filename, "", len(data))
        store.update_doc(owner, doc["id"], status="failed", error="File is larger than 25 MB.")
        raise HTTPException(status_code=413, detail="File is larger than 25 MB.")
    content, err = _extract(filename, data)
    if err:
        doc = store.add_doc(owner, kb_id, filename, "", len(data))
        store.update_doc(owner, doc["id"], status="failed", error=err)
        return {"ok": False, "document": store.get_doc(owner, doc["id"]), "error": err, "replaced_previous": False, "superseded_docs": 0}
    # Auto Indian DPDP PII Scrubbing before chunking/indexing (never stores raw Aadhaar/PAN/phone/email in chunks)
    cleaned_content, pii_counts, pii_total = _scrub_text(content)
    pieces = _chunk_text(cleaned_content)
    if not pieces:
        doc = store.add_doc(owner, kb_id, filename, "", len(data))
        store.update_doc(owner, doc["id"], status="failed", error="No text could be extracted.")
        return {"ok": False, "document": store.get_doc(owner, doc["id"]), "error": "No text could be extracted.", "replaced_previous": False, "superseded_docs": 0}
    with store.batch_kb_changes(owner, kb_id) as cloud:
        # Stale-Document Poisoning prevention (arXiv:2609.31342): only remove superseded docs AFTER new extraction succeeds.
        superseded = 0
        for old in existing_same:
            if store.delete_doc(owner, old["id"]):
                superseded += 1
        doc = store.add_doc(owner, kb_id, filename, "", len(data))
        receipt = {
            "engine": "dpdp-verhoeff-v1",
            "total_redacted": pii_total,
            "counts": pii_counts,
            "scrubbed_at": store._now(),
            "version": superseded + 1,
            "replaced_previous": superseded > 0,
        }
        store.add_chunks(owner, kb_id, doc["id"], pieces)
        store.update_doc(
            owner, doc["id"], status="indexed", chunks=len(pieces), chars=len(cleaned_content),
            pii_redacted=pii_total, scrub_receipt=json.dumps(receipt),
        )
        stats = _reindex_kb(owner, kb_id)
    action_note = f"replaced '{filename}' v{superseded + 1}" if superseded > 0 else f"indexed '{filename}'"
    store.add_run(owner, "kb", kb_id, f"{action_note} ({len(pieces)} chunks, {pii_total} PII redacted)", "ok", 0,
                  {"vocab": stats["vocab"], "pii_redacted": pii_total, "replaced_previous": superseded > 0})
    return {
        "ok": True,
        "document": store.get_doc(owner, doc["id"]),
        "chunks": len(pieces),
        "embed_engine": "hybrid-rrf-tfidf-bm25",
        "vocab": stats["vocab"],
        "pii_redacted": pii_total,
        "scrub_receipt": receipt,
        "replaced_previous": superseded > 0,
        "superseded_docs": superseded,
        "version": superseded + 1,
        "cloud_saved": cloud["saved"],
        "suggested_questions": answer_matcher.suggest_questions(pieces),
    }


@router.post("/kb/{kb_id}/documents")
async def ws_upload_doc(kb_id: str, request: Request, file: UploadFile | None = File(default=None),
                        name: str = Form(default=""), text: str = Form(default="")):
    owner = _owner(request)
    if not store.get_kb(owner, kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    if file is None and not (text or "").strip():
        # JSON body fallback: {name, text}
        try:
            body = await request.json()
            if isinstance(body, dict):
                name = name or str(body.get("name") or "")
                text = text or str(body.get("text") or "")
        except Exception:
            pass
    if file is not None:
        data = await file.read()
        filename = file.filename or "upload.txt"
    else:
        if not (text or "").strip():
            raise HTTPException(status_code=422, detail="Attach a file or paste some text.")
        data = text.encode("utf-8")
        filename = (name or "pasted-note.txt").strip()
        if "." not in filename:
            filename += ".txt"
    return await run_in_threadpool(_index_bytes_into_kb, owner, kb_id, filename, data)


class WebsiteIn(BaseModel):
    url: str = Field(min_length=4, max_length=500)
    pages: int = Field(default=5, ge=1, le=10)


@router.post("/kb/{kb_id}/website")
def ws_add_website(kb_id: str, req: WebsiteIn, request: Request):
    """Read public web pages and store each one as a document. Reading again replaces the old copy."""
    import website_source
    owner = _owner(request)
    if not store.get_kb(owner, kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    try:
        pages = website_source.read_site(req.url, req.pages)
    except website_source.SiteError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    added, questions = [], []
    for p in pages:
        name = re.sub(r"^https?://(www\.)?", "", p["url"]).rstrip("/")[:150]
        body = (p["title"] + "\n\n" if p["title"] else "") + p["text"]
        r = _index_bytes_into_kb(owner, kb_id, name + ".txt", body.encode("utf-8"))
        added.append({"name": name + ".txt", "ok": r["ok"], "error": r.get("error", ""), "pii_redacted": r.get("pii_redacted", 0)})
        questions = questions or r.get("suggested_questions") or []
    return {"ok": any(a["ok"] for a in added), "pages": added, "suggested_questions": questions}


@router.delete("/kb/{kb_id}/documents/{doc_id}")
def ws_delete_doc(kb_id: str, doc_id: str, request: Request):
    owner = _owner(request)
    if not store.delete_doc(owner, doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    stats = _reindex_kb(owner, kb_id)
    store._sync_public_deploys(owner, kb_id=kb_id)  # noqa: SLF001
    return {"ok": True, "reindexed": stats}


@router.get("/documents")
def ws_all_documents(request: Request):
    """Every file the owner has uploaded, with the assistants that read it."""
    owner = _owner(request)
    used_by: dict[str, list[dict[str, str]]] = {}
    for a in store.list_assistants(owner):
        used_by.setdefault(str(a.get("kb_id") or ""), []).append({"id": a["id"], "name": a["name"]})
    docs = [{**{k: d.get(k) for k in ("id", "kb_id", "name", "size", "status", "error", "chunks", "pii_redacted", "created_at")},
             "assistants": used_by.get(kb["id"], [])}
            for kb in store.list_kbs(owner) for d in store.list_docs(owner, kb["id"])]
    docs.sort(key=lambda d: d["created_at"] or "", reverse=True)
    return {"documents": docs}


@router.get("/questions")
def ws_visitor_questions(request: Request):
    """What visitors asked live assistants, and whether the files could answer."""
    owner = _owner(request)
    assistants = {a["id"]: a for a in store.list_assistants(owner)}
    deploys = {d["id"]: assistants.get(d["assistant_id"]) or {} for d in store.list_deploys(owner)}
    fixes = store.list_overrides(owner, status="approved")
    month = time.strftime("%Y-%m", time.gmtime())
    totals = {"asked": 0, "answered": 0, "no_answer": 0, "failed": 0}
    out = []
    for row in store.list_questions(owner):
        a = deploys.get(row["deploy_id"], {})
        kb_id = str(a.get("kb_id") or "")
        status = "failed" if not row["ok"] else ("no_answer" if row["answer"] == REFUSAL_TEXT else "answered")
        if str(row["created_at"]).startswith(month):
            totals["asked"] += 1
            totals[status] += 1
        fix = store.find_matching_override(owner, kb_id, row["question"],
                                           [f for f in fixes if f.get("kb_id") in ("", kb_id)]) if fixes else None
        out.append({"id": row["id"], "question": row["question"], "answer": row["answer"] if row["ok"] else "",
                    "status": "corrected" if fix else status, "corrected_answer": fix["approved_answer"] if fix else "",
                    "created_at": row["created_at"], "kb_id": kb_id,
                    "assistant_id": a.get("id", ""), "assistant_name": a.get("name", "")})
    return {"questions": out, "month": totals}


@router.post("/kb/{kb_id}/query")
def ws_kb_query(kb_id: str, req: QueryIn, request: Request):
    owner = _owner(request)
    hits = _retrieve(owner, kb_id, req.question, req.top_k)
    return {"question": req.question, "engine": "hybrid-rrf-tfidf-bm25", "results": [
        {"doc": h["doc"], "ord": h.get("ord", 0), "chunk_id": h.get("chunk_id", ""),
         "score": h["score"], "vec_score": h.get("vec_score", 0.0),
         "bm25_score": h.get("bm25_score", 0.0), "text": h["text"]} for h in hits]}


@router.post("/kb/{kb_id}/answer")
def ws_kb_answer(kb_id: str, req: QueryIn, request: Request):
    owner = _owner(request)
    if not store.get_kb(owner, kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    g = _grounded(owner, req.question, kb_id, _answer_model(owner, kb_id), top_k=req.top_k)
    if g.get("answer"):
        store.add_run(owner, "kb", kb_id, f"answered: {req.question[:80]}", "ok", g.get("latency_ms", 0),
                      {"citations": len(g["citations"]), "override_hit": bool(g.get("override_hit"))})
        return {"ok": True, **g}
    if g.get("refused"):
        return {
            "ok": False,
            "refused": True,
            "refusal_message": g.get("refusal_message") or REFUSAL_TEXT,
            "error": g.get("refusal_message") or REFUSAL_TEXT,
            "passages": [],
            "citations": [],
            "override_hit": False,
            "model": g.get("model", ""),
        }
    return {"ok": False, "error": g.get("error") or g.get("detail") or "No answer could be produced.",
            "passages": g.get("passages", []), "citations": [], "override_hit": False, "refused": False,
            "model": g.get("model", "")}


# ── routes: human-in-the-loop Q&A overrides (Answer Fixer Agent) ────────────
@router.post("/corrections/propose")
def ws_propose_correction(req: CorrectionProposeIn, request: Request):
    """Answer Fixer Agent drafts a grounded fix for EXPLICIT human approval (never auto-activates)."""
    owner = _owner(request)
    q_clean, _, q_pii = _scrub_text(req.question.strip())
    w_clean, _, _ = _scrub_text(req.wrong_answer.strip())
    s_clean, _, _ = _scrub_text(req.suggested_answer.strip())
    note_clean, _, _ = _scrub_text(req.source_note.strip())
    if req.kb_id and not store.get_kb(owner, req.kb_id):
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    proposed = s_clean
    matched_citations: list[dict[str, Any]] = []
    if not proposed and req.kb_id:
        hits = _retrieve(owner, req.kb_id, q_clean, top_k=2)
        if hits:
            proposed = hits[0]["text"][:600]
            note_clean = note_clean or f"{hits[0]['doc']} · Chunk #{hits[0].get('ord', 0)}"
            matched_citations = [
                {"doc": h["doc"], "ord": h.get("ord", 0), "score": h["score"], "snippet": h["text"][:240]}
                for h in hits
            ]
        else:
            proposed = ""
    row = store.propose_override(owner, req.kb_id, q_clean, w_clean, proposed, note_clean)
    store.add_run(owner, "correction", row["id"], f"proposed fix (pending approval): {q_clean[:60]}", "ok", 0)
    return {
        "ok": True,
        "correction": row,
        "pii_redacted": q_pii,
        "citations": matched_citations,
        "requires_human_approval": True,
        "guidance": (
            "Review or edit the proposed answer below, then click Approve Fix to activate it live."
            if proposed else
            "No matching text found in your KB — enter the exact approved policy answer before approving."
        ),
    }


@router.post("/corrections/{cid}/approve")
def ws_approve_correction(cid: str, req: CorrectionApproveIn, request: Request):
    """Explicit human approval gate — activates instant deterministic Q&A override & queues fine-tune pair."""
    owner = _owner(request)
    if req.approved is not True:
        raise HTTPException(status_code=422, detail="Explicit approval confirmation (approved=true) is required.")
    ans_clean, _, ans_pii = _scrub_text(req.approved_answer.strip())
    note_clean, _, _ = _scrub_text(req.source_note.strip())
    if not ans_clean:
        raise HTTPException(status_code=422, detail="Approved answer cannot be empty.")
    row = store.approve_override(owner, cid, ans_clean, note_clean)
    if not row:
        raise HTTPException(status_code=404, detail="Correction not found.")
    store.add_run(owner, "correction", cid, f"approved live override: {row['question'][:60]}", "ok", 0)
    return {"ok": True, "correction": row, "pii_redacted": ans_pii}


@router.get("/corrections")
def ws_list_corrections(request: Request, kb_id: str = "", status: str = ""):
    owner = _owner(request)
    return {"corrections": store.list_overrides(owner, kb_id=kb_id, status=status)}


@router.delete("/corrections/{cid}")
def ws_delete_correction(cid: str, request: Request):
    owner = _owner(request)
    if not store.delete_override(owner, cid):
        raise HTTPException(status_code=404, detail="Correction not found.")
    store.add_run(owner, "correction", cid, "deleted Q&A override", "ok", 0)
    return {"ok": True}


@router.post("/corrections/export-dataset")
def ws_export_corrections_dataset(req: CorrectionExportIn, request: Request):
    """Export approved Q&A overrides into a clean JSONL fine-tuning dataset registered in v3_user_datasets."""
    owner = _owner(request)
    approved = store.list_overrides(owner, kb_id=req.kb_id, status="approved")
    if not approved:
        raise HTTPException(status_code=422, detail="No approved answer fixes to export yet. Approve at least one fix first.")
    lines = []
    for row in approved:
        lines.append(json.dumps({
            "instruction": row["question"],
            "input": "",
            "output": row["approved_answer"],
            "source": "kaveri_approved_override",
            "override_id": row["id"],
        }, ensure_ascii=False))
    jsonl_text = "\n".join(lines) + "\n"
    raw_bytes = jsonl_text.encode("utf-8")
    ds_id = store._id("ds-fix")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", (req.name or "approved-fixes-dataset.jsonl").strip())[:120]
    if not safe_name.endswith(".jsonl"):
        safe_name += ".jsonl"
    out_dir = os.path.join(os.path.dirname(store.db_path()) or ".", "exported_datasets", re.sub(r"[^a-zA-Z0-9_-]+", "_", owner.lower())[:40])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{ds_id}_{safe_name}")
    with open(out_path, "wb") as f:
        f.write(raw_bytes)
    now = store._now()
    try:
        import db as _db
        _db.init_db()
        with _db.get_db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO v3_user_datasets "
                "(id, owner_email, project_id, name, source, source_ref, file_path, cleaned_path, "
                "row_count, size_bytes, pii_redacted, duplicates_removed, leakage_overlap, status, report_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ds_id, owner.lower(), "", safe_name, "approved_overrides", req.kb_id or "workspace",
                    out_path, out_path, len(approved), len(raw_bytes), 0, 0, 0, "cleaned",
                    json.dumps({"engine": "kaveri-override-export", "rows": len(approved), "kb_id": req.kb_id}),
                    now, now,
                ),
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Could not register dataset: {type(exc).__name__}")
    store.add_run(owner, "correction", ds_id, f"exported {len(approved)} approved fix(es) to {safe_name}", "ok", 0)
    return {
        "ok": True,
        "dataset_id": ds_id,
        "filename": safe_name,
        "rows": len(approved),
        "size_bytes": len(raw_bytes),
        "jsonl_preview": "\n".join(lines[:5]),
    }


# ── routes: assistants ──────────────────────────────────────────────────────
@router.get("/assistants")
def ws_list_assistants(request: Request):
    owner = _owner(request)
    return {"assistants": store.list_assistants(owner)}


@router.post("/assistants")
def ws_create_assistant(req: AssistantIn, request: Request):
    owner = _owner(request)
    plans.check_count(owner, "assistants")
    a = store.create_assistant(owner, req.model_dump())
    store.add_run(owner, "assistant", a["id"], f"created assistant '{a['name']}'", "ok", 0)
    return {"ok": True, "assistant": a}


class FromDatasetIn(BaseModel):
    dataset_id: str = Field(min_length=3, max_length=80)
    name: str = Field(default="", max_length=80)


@router.post("/assistants/from-dataset")
def ws_assistant_from_dataset(req: FromDatasetIn, request: Request):
    """Make an assistant from data chosen for training, so work is not lost when training cannot run."""
    import csv

    import v3_enduser_service as svc
    owner = _owner(request)
    plans.check_count(owner, "assistants")
    ds = svc._get_dataset_row(owner, req.dataset_id)  # noqa: SLF001
    rows = svc._dataset_rows_for_training(owner, ds)  # noqa: SLF001
    if not rows:
        raise HTTPException(status_code=422, detail="This file has no usable question and answer rows.")
    title = re.sub(r"\.[^.]+$", "", ds["name"])
    name = req.name.strip() or re.sub(r"[_-]+", " ", title)[:80]
    text = io.StringIO()
    table = csv.writer(text)
    table.writerow(["Question", "Answer"])
    table.writerows([r["instruction"], r["output"]] for r in rows)
    kb = store.create_kb(owner, name + " files")
    result = _index_bytes_into_kb(owner, kb["id"], title + ".csv", text.getvalue().encode("utf-8"))
    if not result["ok"]:
        store.delete_kb(owner, kb["id"])
        raise HTTPException(status_code=422, detail=result["error"])
    a = store.create_assistant(owner, {"name": name, "kb_id": kb["id"], "instructions": "Answer only from the uploaded files and name the source."})
    store.add_run(owner, "assistant", a["id"], f"created assistant '{name}' from a training file ({len(rows)} rows)", "ok", 0)
    return {"ok": True, "assistant": a, "rows": len(rows), "suggested_questions": [{"q": r["instruction"]} for r in rows[:3]]}


@router.post("/assistants/test")
def ws_test_assistant_draft(req: AssistantTestIn, request: Request):
    """Test chat before saving: same pipeline as a saved assistant, nothing persisted."""
    owner = _owner(request)
    asst = req.model_dump()
    system = _assistant_system(asst)
    model = req.model or _answer_model(owner, req.kb_id)
    if req.kb_id:
        g = _grounded(owner, req.message, req.kb_id, model, instructions=system)
        if g.get("answer"):
            return {"ok": True, "reply": g["answer"], "citations": g["citations"],
                    "passages": g["passages"], "model": model}
        return {"ok": False, "error": g.get("error") or g.get("detail") or "No answer.",
                "refused": bool(g.get("refused")), "passages": g.get("passages", []), "citations": []}
    res = _chat(owner, model, [{"role": "user", "content": req.message}], system=system, max_tokens=700)
    if not res["ok"]:
        raise HTTPException(status_code=502, detail=res["error"])
    return {"ok": True, "reply": res["reply"], "model": model, "latency_ms": res["latency_ms"], "citations": []}


@router.get("/assistants/{aid}")
def ws_get_assistant(aid: str, request: Request):
    owner = _owner(request)
    a = store.get_assistant(owner, aid)
    if not a:
        raise HTTPException(status_code=404, detail="Assistant not found.")
    return {"assistant": a}


@router.put("/assistants/{aid}")
def ws_update_assistant(aid: str, req: AssistantIn, request: Request):
    owner = _owner(request)
    a = store.update_assistant(owner, aid, req.model_dump())
    if not a:
        raise HTTPException(status_code=404, detail="Assistant not found.")
    return {"ok": True, "assistant": a}


@router.delete("/assistants/{aid}")
def ws_delete_assistant(aid: str, request: Request):
    owner = _owner(request)
    if not store.delete_assistant(owner, aid):
        raise HTTPException(status_code=404, detail="Assistant not found.")
    return {"ok": True}


@router.post("/assistants/{aid}/test")
def ws_test_assistant(aid: str, req: AssistantTestIn, request: Request):
    owner = _owner(request)
    a = store.get_assistant(owner, aid)
    if not a:
        raise HTTPException(status_code=404, detail="Assistant not found.")
    asst = dict(a)
    if req.model:
        asst["model"] = req.model
    model = asst.get("model") or _answer_model(owner, a.get("kb_id") or "")
    system = _assistant_system(asst)
    if a.get("kb_id"):
        g = _grounded(owner, req.message, a["kb_id"], model, instructions=system)
        if g.get("answer"):
            return {"ok": True, "reply": g["answer"], "citations": g["citations"],
                    "passages": g["passages"], "model": model}
        return {"ok": False, "error": g.get("error") or g.get("detail") or "No answer.",
                "refused": bool(g.get("refused")), "passages": g.get("passages", []), "citations": []}
    res = _chat(owner, model, [{"role": "user", "content": req.message}], system=system, max_tokens=700)
    if not res["ok"]:
        raise HTTPException(status_code=502, detail=res["error"])
    return {"ok": True, "reply": res["reply"], "model": model, "latency_ms": res["latency_ms"], "citations": []}


# ── routes: agents ──────────────────────────────────────────────────────────
SAFE_ACTION_TOOLS = {"send_email", "publish", "delete", "deploy", "payment"}


@router.get("/agents")
def ws_list_agents(request: Request):
    owner = _owner(request)
    return {"agents": store.list_agents(owner)}


@router.post("/agents")
def ws_create_agent(req: AgentIn, request: Request):
    owner = _owner(request)
    plans.check_count(owner, "agents")
    g = store.create_agent(owner, req.model_dump())
    store.add_run(owner, "agent", g["id"], f"created agent '{g['name']}'", "ok", 0)
    return {"ok": True, "agent": g}


@router.delete("/agents/{gid}")
def ws_delete_agent(gid: str, request: Request):
    owner = _owner(request)
    if not store.delete_agent(owner, gid):
        raise HTTPException(status_code=404, detail="Agent not found.")
    return {"ok": True}


def _calc(expr: str) -> str:
    """Safe arithmetic: digits and + - * / ( ) . % only, evaluated with ast."""
    import ast
    import operator

    def power(base, exponent):
        if abs(exponent) > 100 or abs(base) > 1_000_000:
            raise ValueError("that power is too large")
        return base ** exponent
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: power, ast.Mod: operator.mod,
           ast.USub: operator.neg}
    node = ast.parse(expr.replace("^", "**"), mode="eval").body

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError("only simple arithmetic is allowed")
    return str(ev(node))


@router.post("/agents/{gid}/run")
def ws_run_agent(gid: str, req: AgentRunIn, request: Request):
    owner = _owner(request)
    g = store.get_agent(owner, gid)
    if not g:
        raise HTTPException(status_code=404, detail="Agent not found.")
    t0 = time.time()
    tools = []
    try:
        tools = json.loads(g.get("tools") or "[]")
    except ValueError:
        pass
    steps: list[dict] = []

    high_impact = [t for t in tools if t in SAFE_ACTION_TOOLS]
    if high_impact and not req.approve_actions:
        out = {"ok": False, "status": "awaiting_approval", "steps": [],
               "pending_actions": high_impact,
               "detail": "This agent wants to use high-impact tools. Re-run with approval to continue."}
        store.add_run(owner, "agent", gid, f"approval needed for {high_impact}", "awaiting_approval",
                      int((time.time() - t0) * 1000), {"steps": []})
        return out

    context = ""
    if g.get("kb_id"):
        hits = _retrieve(owner, g["kb_id"], req.task, 4)
        if hits:
            context = "\n\n".join(f"[{i+1}] ({h['doc']}) {h['text'][:600]}" for i, h in enumerate(hits))
            steps.append({"tool": "knowledge_base", "input": req.task[:80],
                          "output": f"{len(hits)} passage(s) retrieved"})

    if "calculator" in tools:
        m = next((x for x in re.finditer(r"[(\d][-+*/%().\d\s^]{2,}", req.task) if re.search(r"[)\d]\s*[-+*/%^]\s*[(\d]", x.group(0))), None)
        if m:
            try:
                val = _calc(m.group(0).strip())
                steps.append({"tool": "calculator", "input": m.group(0).strip()[:60], "output": val})
                context += f"\n\nCalculator result: {val}"
            except Exception as exc:  # noqa: BLE001
                steps.append({"tool": "calculator", "input": m.group(0).strip()[:60], "output": f"error: {exc}"})

    for action in high_impact:
        steps.append({"tool": action, "input": req.task[:80],
                      "output": "approved - simulated (no external effect was performed)"})

    system = ("You are an autonomous task agent. Complete the user's task. Use only the provided tool results; "
              "do not invent facts or claim actions you did not take.") + (
        "\n\nTool results:\n" + context if context else "")
    if g.get("instructions"):
        system += "\n\nAgent instructions: " + g["instructions"]
    model = g.get("model") or _default_model(owner)
    res = _chat(owner, model, [{"role": "user", "content": req.task}], system=system, max_tokens=800)
    ms = int((time.time() - t0) * 1000)
    if not res["ok"]:
        store.add_run(owner, "agent", gid, f"failed: {req.task[:60]}", "error", ms, {"steps": steps})
        raise HTTPException(status_code=502, detail=res["error"])
    steps.append({"tool": "model", "input": model, "output": res["reply"][:160]})
    store.add_run(owner, "agent", gid, f"ran: {req.task[:80]}", "ok", ms, {"steps": steps, "model": model})
    return {"ok": True, "answer": res["reply"], "steps": steps, "model": model, "latency_ms": ms,
            "approved_actions": high_impact if req.approve_actions else []}


# ── routes: workflows ───────────────────────────────────────────────────────
NODE_TYPES = {"input", "kb", "model", "condition", "output"}


def _validate_nodes(owner: str, nodes: list[dict]) -> None:
    if not isinstance(nodes, list) or not nodes:
        raise HTTPException(status_code=422, detail="A workflow needs at least one node.")
    for i, node in enumerate(nodes):
        ntype = (node.get("type") or "").strip().lower()
        if ntype not in NODE_TYPES:
            raise HTTPException(status_code=422,
                                detail=f"Node {i + 1}: unknown type {ntype!r}. Allowed: {', '.join(sorted(NODE_TYPES))}.")
        if ntype == "kb":
            kb_id = node.get("kb_id") or ""
            if not kb_id or not store.get_kb(owner, kb_id):
                raise HTTPException(status_code=422, detail=f"Node {i + 1}: choose a knowledge base that exists.")


@router.get("/workflows")
def ws_list_workflows(request: Request):
    owner = _owner(request)
    return {"workflows": store.list_workflows(owner)}


@router.post("/workflows")
def ws_create_workflow(req: WorkflowIn, request: Request):
    owner = _owner(request)
    _validate_nodes(owner, req.nodes)
    w = store.create_workflow(owner, req.model_dump())
    store.add_run(owner, "workflow", w["id"], f"created workflow '{w['name']}'", "ok", 0)
    return {"ok": True, "workflow": w}


@router.put("/workflows/{wid}")
def ws_update_workflow(wid: str, req: WorkflowIn, request: Request):
    owner = _owner(request)
    _validate_nodes(owner, req.nodes)
    w = store.update_workflow(owner, wid, req.model_dump())
    if not w:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    return {"ok": True, "workflow": w}


@router.delete("/workflows/{wid}")
def ws_delete_workflow(wid: str, request: Request):
    owner = _owner(request)
    if not store.delete_workflow(owner, wid):
        raise HTTPException(status_code=404, detail="Workflow not found.")
    return {"ok": True}


@router.post("/workflows/{wid}/run")
def ws_run_workflow(wid: str, req: WorkflowRunIn, request: Request):
    owner = _owner(request)
    w = store.get_workflow(owner, wid)
    if not w:
        raise HTTPException(status_code=404, detail="Workflow not found.")
    try:
        nodes = json.loads(w.get("nodes") or "[]")
    except ValueError:
        nodes = []
    t0 = time.time()
    text = req.input
    steps = []
    context = ""
    citations: list = []
    status = "ok"
    try:
        for i, node in enumerate(nodes):
            ntype = (node.get("type") or "").lower()
            if ntype == "input":
                text = req.input
                steps.append({"node": i + 1, "type": "input", "output": text[:160]})
            elif ntype == "kb":
                kb_id = node.get("kb_id") or ""
                q = node.get("query") or text
                hits = _retrieve(owner, kb_id, q, int(node.get("top_k") or 4))
                context = "\n\n".join(f"[{j + 1}] ({h['doc']}) {h['text'][:600]}" for j, h in enumerate(hits))
                citations = [{"n": j + 1, "doc": h["doc"], "score": h["score"]} for j, h in enumerate(hits)]
                steps.append({"node": i + 1, "type": "kb", "output": f"{len(hits)} passage(s)"})
            elif ntype == "model":
                model = node.get("model") or _default_model(owner)
                prompt = (node.get("prompt") or "{input}").replace("{input}", text).replace("{context}", context)
                system = ("Answer using only the provided context when it is present; cite [n].")
                if context:
                    system += "\n\nContext:\n" + context
                res = _chat(owner, model, [{"role": "user", "content": prompt}], system=system, max_tokens=700)
                if not res["ok"]:
                    raise RuntimeError(res["error"])
                text = res["reply"]
                steps.append({"node": i + 1, "type": "model", "model": model, "output": text[:200]})
            elif ntype == "condition":
                needle = node.get("contains") or ""
                passed = needle.lower() in text.lower()
                steps.append({"node": i + 1, "type": "condition", "output": f"contains {needle!r}: {passed}"})
                if not passed:
                    status = "stopped"
                    text = node.get("on_false") or f"Condition not met: {needle!r} not found."
                    break
            elif ntype == "output":
                template = node.get("template") or "{input}"
                text = template.replace("{input}", text)
                steps.append({"node": i + 1, "type": "output", "output": text[:200]})
    except RuntimeError as exc:
        ms = int((time.time() - t0) * 1000)
        store.add_run(owner, "workflow", wid, f"failed: {w['name']}", "error", ms, {"steps": steps})
        raise HTTPException(status_code=502, detail=str(exc))
    ms = int((time.time() - t0) * 1000)
    store.add_run(owner, "workflow", wid, f"ran: {w['name']}", status, ms, {"steps": steps})
    return {"ok": status == "ok", "status": status, "output": text, "steps": steps,
            "citations": citations, "latency_ms": ms}


# ── routes: evaluation ──────────────────────────────────────────────────────
@router.post("/evaluate")
def ws_evaluate(req: EvalIn, request: Request):
    owner = _owner(request)
    models = [m for m in (req.models or []) if m]
    if len(models) < 1:
        raise HTTPException(status_code=422, detail="Choose at least one model to test.")
    results = []
    for model in models[:4]:
        t0 = time.time()
        if req.kb_id:
            g = _grounded(owner, req.question, req.kb_id, model)
            entry = {"model": model, "ok": bool(g.get("answer")), "reply": g.get("answer") or "",
                     "error": g.get("error") or ("" if g.get("answer") else g.get("detail", "")),
                     "latency_ms": g.get("latency_ms", int((time.time() - t0) * 1000)),
                     "citations": g.get("citations", []), "kb_id": req.kb_id}
        else:
            res = _chat(owner, model, [{"role": "user", "content": req.question}], max_tokens=500)
            entry = {"model": model, "ok": res["ok"], "reply": res["reply"], "error": res["error"],
                     "latency_ms": res["latency_ms"], "citations": [], "kb_id": ""}
        entry["chars"] = len(entry["reply"])
        results.append(entry)
    eid = store.add_eval(owner, req.question, results)
    store.add_run(owner, "evaluate", eid, f"compared {len(results)} model(s)", "ok", 0)
    return {"ok": True, "id": eid, "question": req.question, "results": results}


@router.get("/evaluations")
def ws_evaluations(request: Request):
    owner = _owner(request)
    rows = store.list_evals(owner)
    for r in rows:
        try:
            r["results"] = json.loads(r.get("results") or "[]")
        except ValueError:
            r["results"] = []
    return {"evaluations": rows}


# ── routes: VAPAE assistant regression eval gate ────────────────────────────
@router.post("/assistants/{aid}/eval-suite")
def ws_assistant_eval_suite(aid: str, req: AssistantEvalSuiteIn, request: Request):
    """Run real golden questions & approved overrides against assistant KB (zero dummy scores)."""
    owner = _owner(request)
    a = store.get_assistant(owner, aid)
    if not a:
        raise HTTPException(status_code=404, detail="Assistant not found.")
    kb_id = a.get("kb_id") or ""
    model = a.get("model") or _answer_model(owner, a.get("kb_id") or "")
    system = _assistant_system(a)
    cases: list[dict[str, Any]] = []
    for c in req.cases:
        cases.append({
            "question": c.question.strip(),
            "expected_keywords": [k.strip() for k in c.expected_keywords if k.strip()],
            "should_refuse": bool(c.should_refuse),
            "source": "custom_case",
        })
    if req.include_overrides:
        for ov in store.list_overrides(owner, kb_id=kb_id, status="approved"):
            # Extract up to 3 meaningful expected keywords from the approved answer
            ans_toks = [t for t in _bm25_terms(ov["approved_answer"]) if len(t) >= 3][:3]
            cases.append({
                "question": ov["question"],
                "expected_keywords": ans_toks,
                "expected_exact": ov["approved_answer"],
                "should_refuse": False,
                "source": "approved_override",
                "override_id": ov["id"],
            })
    if not cases:
        raise HTTPException(
            status_code=422,
            detail="Add at least one test case or approved answer fix to run the accuracy gate.",
        )

    results = []
    passed = 0
    for c in cases:
        q = c["question"]
        t0 = time.time()
        ov = store.find_matching_override(owner, kb_id, q)
        if ov:
            ans = ov["approved_answer"]
            refused = False
            method = "approved_override"
            citations = [{"doc": "Approved Answer Override", "ord": 0, "score": 1.0}]
            err = ""
        elif req.run_llm and model and kb_id:
            g = _grounded(owner, q, kb_id, model, instructions=system, top_k=3)
            ans = g.get("answer") or ""
            refused = bool(g.get("refused"))
            method = "llm_grounded_rag" if ans else ("refusal_first" if refused else "llm_error")
            citations = g.get("citations") or []
            err = g.get("error") or ""
        elif kb_id:
            hits = _retrieve(owner, kb_id, q, top_k=3)
            if hits:
                ans = " ".join(h["text"][:400] for h in hits)
                refused = False
                method = "hybrid_rag_retrieval"
                citations = [{"doc": h["doc"], "ord": h.get("ord", 0), "score": h["score"]} for h in hits]
                err = ""
            else:
                ans = ""
                refused = True
                method = "refusal_first"
                citations = []
                err = ""
        else:
            ans = ""
            refused = True
            method = "no_kb_attached"
            citations = []
            err = "No knowledge base attached to this assistant."

        ms = int((time.time() - t0) * 1000)
        low_ans = ans.lower()
        kws = [k.lower() for k in c.get("expected_keywords", [])]
        if c["should_refuse"]:
            ok = refused and not ov
            reason = "Properly refused ungrounded question." if ok else "Expected refusal, but returned content."
        elif err:
            ok = False
            reason = err
        elif c.get("expected_exact") and ov and ov["approved_answer"].strip() == c["expected_exact"].strip():
            ok = True
            reason = "Exact approved Q&A override matched."
        elif not citations:
            ok = False
            reason = "No citation or approved override found."
        elif kws:
            matched_kws = [k for k in kws if k in low_ans]
            ok = len(matched_kws) >= max(1, math.ceil(len(kws) * 0.66))
            reason = f"Matched {len(matched_kws)}/{len(kws)} expected keyword(s) with {len(citations)} citation(s)."
        else:
            ok = bool(ans.strip()) and bool(citations)
            reason = f"Grounded with {len(citations)} citation(s)."

        if ok:
            passed += 1
        results.append({
            "question": q,
            "source": c["source"],
            "method": method,
            "passed": ok,
            "refused": refused,
            "override_hit": bool(ov),
            "citations_count": len(citations),
            "reason": reason,
            "latency_ms": ms,
        })

    total = len(results)
    failed = total - passed
    pass_rate = round(100.0 * passed / total, 1)
    verdict = "PASS" if failed == 0 else "NEEDS_FIX"
    eid = store.add_eval(owner, f"VAPAE Gate ({a['name']}): {passed}/{total} {verdict}", results)
    store.add_run(owner, "evaluate", eid, f"VAPAE gate {verdict}: {passed}/{total} ({pass_rate}%)", "ok" if failed == 0 else "warn", 0)
    return {
        "ok": True,
        "eval_id": eid,
        "assistant_id": aid,
        "assistant_name": a["name"],
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate_pct": pass_rate,
        "verdict": verdict,
        "cases": results,
    }


# ── routes: deployments ─────────────────────────────────────────────────────
@router.get("/deploys")
def ws_list_deploys(request: Request):
    owner = _owner(request)
    out = []
    for d in store.list_deploys(owner):
        row = dict(d)
        row["endpoint"] = f"/api/ws/apps/{row['id']}/chat"
        out.append(row)
    return {"deploys": out}


@router.post("/quickstart")
def ws_quickstart(
    request: Request,
    file: UploadFile = File(...),
    business_name: str = Form(default=""),
    instructions: str = Form(default=""),
):
    """2-Minute Express Setup: upload PDF/Excel/CSV -> PII scrub -> Table-RAG -> live Widget + API + WhatsApp webhook."""
    owner = _owner(request)
    data = file.file.read()
    filename = file.filename or "document.txt"
    biz_raw = (business_name or pathlib.Path(filename).stem).replace("_", " ").replace("-", " ").strip()
    biz = re.sub(r"\s+", " ", biz_raw)[:80] or "My Business"
    kb_name = f"{biz} Knowledge Base"
    existing_kbs = [k for k in store.list_kbs(owner) if str(k.get("name") or "").strip().lower() == kb_name.lower()]
    if not existing_kbs:
        plans.check_count(owner, "assistants")
    kb = existing_kbs[0] if existing_kbs else store.create_kb(owner, kb_name, f"Private AI documents for {biz}")
    kb_id = kb["id"]

    res = _index_bytes_into_kb(owner, kb_id, filename, data)
    if not res.get("ok"):
        raise HTTPException(status_code=422, detail=res.get("error") or "Could not extract readable text from this file.")

    asst_name = f"{biz} AI Assistant"
    chosen_model = _answer_model(owner, kb_id)
    existing_assts = [
        a for a in store.list_assistants(owner)
        if str(a.get("kb_id") or "") == kb_id or str(a.get("name") or "").strip().lower() == asst_name.lower()
    ]
    if existing_assts:
        asst = existing_assts[0]
        upd: dict[str, Any] = {"kb_id": kb_id}
        if not asst.get("model"):
            upd["model"] = chosen_model
        if instructions.strip():
            upd["instructions"] = instructions.strip()[:4000]
        asst = store.update_assistant(owner, asst["id"], upd) or asst
    else:
        plans.check_count(owner, "assistants")
        asst = store.create_assistant(owner, {
            "name": asst_name,
            "description": f"Private grounded assistant for {biz} (auto-updated when files change).",
            "instructions": (instructions.strip() or f"Answer strictly from {biz}'s approved documents and cite sources.")[:4000],
            "model": chosen_model,
            "kb_id": kb_id,
        })

    existing_deps = [d for d in store.list_deploys(owner) if d.get("assistant_id") == asst["id"] and d.get("status") == "live"]
    api_key_out = ""
    if existing_deps:
        dep = existing_deps[0]
        store._sync_public_deploys(owner, assistant_id=asst["id"])  # noqa: SLF001
        key_hint = str(dep.get("api_key") or "")
        key_disp = "<your-existing-api-key>" if not key_hint.startswith("kv_") else key_hint
    else:
        api_key_out = "kv_" + secrets.token_urlsafe(24)
        dep = store.create_deploy(owner, asst["id"], api_key_out)
        key_disp = api_key_out
        store.add_run(owner, "deploy", dep["id"], f"quickstart deployed '{asst['name']}'", "ok", 0)

    origin = str(request.base_url).rstrip("/")
    app_id = dep["id"]
    widget_script = (
        f'<script src="{origin}/api/v1/widget.js" data-app="{app_id}" '
        f'data-key="{key_disp}" data-title="{biz} AI"></script>'
    )
    curl_cmd = (
        f'curl -X POST "{origin}/api/v1/chat" '
        f'-H "X-API-Key: {key_disp}" -H "Content-Type: application/json" '
        f'-d \'{{"app_id":"{app_id}","message":"Hello"}}\''
    )
    return {
        "ok": True,
        "knowledge_base": kb,
        "document": res["document"],
        "chunks": res["chunks"],
        "pii_redacted": res["pii_redacted"],
        "replaced_previous": res["replaced_previous"],
        "superseded_docs": res["superseded_docs"],
        "version": res["version"],
        "cloud_saved": res["cloud_saved"],
        "assistant": asst,
        "model_engine": asst.get("model") or chosen_model,
        "deployment": {**dep, "endpoint": "/api/v1/chat", "assistant_name": asst["name"]},
        "api_key": api_key_out,
        "reused_deployment": bool(existing_deps),
        "widget_script": widget_script,
        "curl": curl_cmd,
        "whatsapp_webhook": f"{origin}/api/v1/webhooks/whatsapp/{app_id}",
        "suggested_questions": res.get("suggested_questions") or [],
    }


@router.post("/deploys")
def ws_create_deploy(req: DeployIn, request: Request):
    owner = _owner(request)
    a = store.get_assistant(owner, req.assistant_id)
    if not a:
        raise HTTPException(status_code=404, detail="Assistant not found.")
    eff_model = a.get("model") or _answer_model(owner, a.get("kb_id") or "")
    if not eff_model:
        if a.get("kb_id"):
            eff_model = BUILTIN_EXTRACTIVE_MODEL
            a = store.update_assistant(owner, a["id"], {"model": eff_model}) or a
        else:
            raise HTTPException(status_code=422, detail="Choose a model (or attach a Knowledge Base) for this assistant before deploying.")
    api_key = "kv_" + secrets.token_urlsafe(24)
    d = store.create_deploy(owner, a["id"], api_key)
    store.add_run(owner, "deploy", d["id"], f"deployed assistant '{a['name']}'", "ok", 0)
    return {"ok": True, "deployment": {**d, "endpoint": f"/api/ws/apps/{d['id']}/chat",
                                       "assistant_name": a["name"]},
            "curl": (f"curl -X POST <your-host>/api/ws/apps/{d['id']}/chat "
                     f"-H \"X-API-Key: {api_key}\" -H \"content-type: application/json\" "
                     f"-d '{{\"message\":\"hello\"}}'"), "api_key": api_key}


@router.get("/deploys/{did}/logs")
def ws_deploy_logs(did: str, request: Request):
    owner = _owner(request)
    if not store.get_deploy(owner, did):
        raise HTTPException(status_code=404, detail="Deployment not found.")
    return {"logs": store.list_app_logs(owner, did), "deployment": store.get_deploy(owner, did)}


@router.get("/usage")
def ws_usage(request: Request):
    owner = _owner(request)
    return {"ok": True, "usage": store.get_monthly_usage(owner)}


class DeploySecurityIn(BaseModel):
    allowed_origins: str = Field(default="", max_length=500)


@router.post("/deploys/{did}/security")
def ws_deploy_security(did: str, req: DeploySecurityIn, request: Request):
    owner = _owner(request)
    row = store.update_deploy_origins(owner, did, req.allowed_origins)
    if not row:
        raise HTTPException(status_code=404, detail="Deployment not found.")
    return {"ok": True, "deployment": row}


@router.delete("/deploys/{did}")
def ws_delete_deploy(did: str, request: Request):
    owner = _owner(request)
    if not store.delete_deploy(owner, did):
        raise HTTPException(status_code=404, detail="Deployment not found.")
    return {"ok": True}


@router.post("/apps/{app_id}/chat")
def ws_app_chat(app_id: str, req: AppChatIn, request: Request):
    """Public endpoint for a deployed assistant. Auth by X-API-Key (or Bearer) using the app's key."""
    d = store.get_deploy_by_key((request.headers.get("x-api-key") or "").strip()) if request.headers.get("x-api-key") else None
    if d is None:
        auth = (request.headers.get("authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            d = store.get_deploy_by_key(auth.split(" ", 1)[1].strip())
    if d is None or d["id"] != app_id:
        raise HTTPException(status_code=401, detail="Invalid API key for this application.")
    from public_api_v1 import _check_allowed_origin  # local import: avoids cycles
    _check_allowed_origin(request, d)
    owner = d["owner"]
    a = store.get_assistant(owner, d["assistant_id"])
    if not a:
        raise HTTPException(status_code=404, detail="The assistant behind this application no longer exists.")
    allowed, used, limit, _warn = store.check_and_increment_quota(owner)
    if not allowed:
        raise HTTPException(status_code=429, detail=f"Monthly query quota reached ({used}/{limit}). Upgrade plan or add a top-up pack.")
    t0 = time.time()
    clean_msg, _, pii_redacted = _scrub_text(req.message)
    model = a.get("model") or _answer_model(owner, a.get("kb_id") or "")
    system = _assistant_system(a)
    citations: list[dict[str, Any]] = []
    override_hit = False
    refused = False
    try:
        if a.get("kb_id"):
            g = _grounded(owner, clean_msg, a["kb_id"], model, instructions=system)
            if g.get("refused"):
                answer = g.get("refusal_message") or REFUSAL_TEXT
                err = ""
                refused = True
            else:
                answer = g.get("answer") or ""
                err = g.get("error") or ""
                citations = g.get("citations") or []
                override_hit = bool(g.get("override_hit"))
        else:
            res = _chat(owner, model, [{"role": "user", "content": clean_msg}], system=system, max_tokens=700)
            answer, err = res["reply"], res["error"]
    except Exception as exc:  # noqa: BLE001
        answer, err = "", f"{type(exc).__name__}"
    ms = int((time.time() - t0) * 1000)
    store.log_app_call(app_id, owner, clean_msg, answer or err, ms, bool(answer))
    if not answer:
        raise HTTPException(status_code=502, detail=err or "The assistant could not answer.")
    return {
        "ok": True,
        "reply": answer,
        "model": model,
        "latency_ms": ms,
        "citations": citations,
        "override_hit": override_hit,
        "refused": refused,
        "pii_redacted": pii_redacted,
    }


# ── routes: feedback ────────────────────────────────────────────────────────
@router.post("/feedback")
def ws_feedback(req: FeedbackIn, request: Request):
    owner = _owner(request)
    fid = store.add_feedback(owner, req.kind, req.message, req.page)
    store.add_run(owner, "feedback", fid, f"{req.kind}: {req.message[:60]}", "ok", 0)
    return {"ok": True, "id": fid}


@router.get("/feedback")
def ws_list_feedback(request: Request):
    owner = _owner(request)
    return {"feedback": store.list_feedback(owner)}


@router.get("/activity")
def ws_activity(request: Request):
    owner = _owner(request)
    return {"activity": store.list_runs(owner, limit=50)}
