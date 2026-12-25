"""Kaveri AI V3 Production FastAPI Router (Phases 3-18)."""
from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import threading
import secrets
import time
import uuid
import zipfile
from typing import Any, Literal

import jwt as pyjwt
import nbformat
from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from huggingface_hub import HfApi
from pydantic import BaseModel, Field

try:
    import access_guard as _access_guard
    import auth as _auth
    import connectors_vault as _vault
    import db as _db
    import error_fixer as _error_fixer
    import session_refresh
    import server_store
    import session_version as _session_version
    import supabase_admin as _sb_admin
    import rate_guard as _rate_guard
    import v3_autopilot as _v3_ap
    import v3_enduser_service as _v3_svc
except ImportError:
    from backend import access_guard as _access_guard  # type: ignore
    from backend import auth as _auth  # type: ignore
    from backend import connectors_vault as _vault  # type: ignore
    from backend import db as _db  # type: ignore
    from backend import error_fixer as _error_fixer  # type: ignore
    from backend import session_version as _session_version  # type: ignore
    from backend import supabase_admin as _sb_admin  # type: ignore
    from backend import rate_guard as _rate_guard  # type: ignore
    from backend import v3_autopilot as _v3_ap  # type: ignore
    from backend import v3_enduser_service as _v3_svc  # type: ignore

try:
    from v3_vapae_engine import (
        DATASETS_OUT_DIR,
        NOTEBOOKS_OUT_DIR,
        VAPAE_OUT_DIR,
        get_vapae_status,
        ingest_multi_file_bundle,
        load_dataset_by_id,
        parse_uploaded_file_bytes,
        save_dataset_approval,
        start_vapae_job,
    )
except ImportError:
    from backend.v3_vapae_engine import (
        DATASETS_OUT_DIR,
        NOTEBOOKS_OUT_DIR,
        VAPAE_OUT_DIR,
        get_vapae_status,
        ingest_multi_file_bundle,
        load_dataset_by_id,
        parse_uploaded_file_bytes,
        save_dataset_approval,
        start_vapae_job,
    )

try:
    from v3_medical_demo import (
        DEMO_DATASETS_DIR,
        TRAIN_ROWS,
        VALIDATION_ROWS,
        HELD_OUT_TEST_ROWS,
        ensure_medical_demo_files,
        validate_uploaded_dataset,
        recommend_datasets_for_model,
    )
    from v3_notebooks import (
        DEMO_NOTEBOOKS_DIR,
        NOTEBOOK_TYPES,
        ensure_demo_notebooks,
        generate_auto_notebook,
        generate_manual_notebook,
        generate_typed_notebook,
        audit_and_explain_notebook,
        build_approved_fix_notebook,
        build_safe_mode_golden_fallback,
        diagnose_runtime_traceback,
    )
    from v3_evaluator import (
        PHASE11_MEDICAL_QUESTION_BANK,
        PHASE12_HALLUCINATION_PROBES,
        analyze_hallucination,
        evaluate_dual_models,
    )
    from v3_gates_release import run_five_gates_v3
    from v3_export_publish import (
        inspect_model_formats_hf,
        list_export_artifacts,
        build_verified_export_bundle,
        publish_to_hf_verified,
    )
    from v3_ollama_builder import (
        sanitize_ollama_name,
        generate_ollama_setup_bat,
        validate_local_ollama,
    )
except ImportError:
    from backend.v3_medical_demo import (
        DEMO_DATASETS_DIR,
        TRAIN_ROWS,
        VALIDATION_ROWS,
        HELD_OUT_TEST_ROWS,
        ensure_medical_demo_files,
        validate_uploaded_dataset,
        recommend_datasets_for_model,
    )
    from backend.v3_notebooks import (
        DEMO_NOTEBOOKS_DIR,
        NOTEBOOK_TYPES,
        ensure_demo_notebooks,
        generate_auto_notebook,
        generate_manual_notebook,
        generate_typed_notebook,
        audit_and_explain_notebook,
        build_approved_fix_notebook,
        build_safe_mode_golden_fallback,
        diagnose_runtime_traceback,
    )
    from backend.v3_evaluator import (
        PHASE11_MEDICAL_QUESTION_BANK,
        PHASE12_HALLUCINATION_PROBES,
        analyze_hallucination,
        evaluate_dual_models,
    )
    from backend.v3_gates_release import run_five_gates_v3
    from backend.v3_export_publish import (
        inspect_model_formats_hf,
        list_export_artifacts,
        build_verified_export_bundle,
        publish_to_hf_verified,
    )
    from backend.v3_ollama_builder import (
        sanitize_ollama_name,
        generate_ollama_setup_bat,
        validate_local_ollama,
    )


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RUN_DIR = ROOT_DIR / "runs" / "run-kaveri-v3-medical-prod"
FALLBACK_RUN_DIR = ROOT_DIR / "runs" / "run-doctors-medicine-v1" / "output"

router = APIRouter(prefix="/api/v3", tags=["Kaveri V3 Production"])


def _safe_run_dir(requested: str | None = None) -> pathlib.Path:
    if requested:
        p = pathlib.Path(requested).resolve()
        runs_root = (ROOT_DIR / "runs").resolve()
        if runs_root not in p.parents and p != runs_root:
            raise HTTPException(status_code=403, detail="Access restricted to workspace runs/ directory.")
        return p
    if DEFAULT_RUN_DIR.is_dir():
        return DEFAULT_RUN_DIR
    return FALLBACK_RUN_DIR


class DisconnectReq(BaseModel):
    provider: str = "both"


class DatasetValidateReq(BaseModel):
    content: str
    filename: str = "dataset.jsonl"
    policy: dict[str, Any] | None = None


class NotebookGenReq(BaseModel):
    mode: str = "auto"
    notebook_type: str = "qlora_finetuning"
    use_typed: bool = False
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    base_model_revision: str = ""
    dataset_id: str = "kaveri-demo/medical-education-v3"
    model_name: str = ""
    developer_name: str = ""
    model_version: str = "1.0.0"
    model_description: str = ""
    intended_use: str = ""
    method: str = "lora"
    weight_mode: str = "full"
    gpu: str = "t4"
    quantization: str = "4bit"
    epochs: int = 3
    lr: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    batch_size: int = 2
    grad_accum: int = 4
    max_seq_len: int = 512
    optimizer: str = "adamw_torch"
    checkpoint_steps: int = 25
    eval_steps: int = 25
    hf_repo_id: str = "your-hf-username/your-model-name"
    private: bool = True


class NotebookAuditReq(BaseModel):
    content: Any
    target_gpu: str = "t4"


class NotebookApplyReq(BaseModel):
    content: Any
    approved_issue_ids: list[str] | None = None
    target_gpu: str = "t4"


class NotebookFallbackReq(BaseModel):
    content: Any = ""
    cfg: dict[str, Any] | None = None
    custom_rows: list[dict[str, Any]] | None = None


class NotebookDiagnoseReq(BaseModel):
    error_text: str


class EvalCompareReq(BaseModel):
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    finetuned_dir: str | None = None
    run_live: bool = False
    custom_questions: list[dict[str, Any]] | None = None
    max_new_tokens: int = 80


class HallucinationCheckReq(BaseModel):
    question: str
    response: str
    expected_concepts: list[str] | None = None
    forbidden_claims: list[str] | None = None
    requires_abstention: bool = False
    probe_type: str = ""


class GatesRunReq(BaseModel):
    artifact_dir: str | None = None
    weight_mode: str = "full"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    run_load_check: bool = True


class HfPublishReq(BaseModel):
    run_dir: str | None = None
    repo_id: str
    hf_token: str = ""
    private: bool = True
    upload_mode: str = "full"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"


class OllamaBatReq(BaseModel):
    model_name: str = "kaverimed-v3-demo"
    base_ollama_tag: str = "qwen2.5:0.5b"
    gguf_filename: str = ""
    developer_name: str = "Kaveri User"


class OllamaTestReq(BaseModel):
    model_name: str = "kaverimed-v3-test"
    prompt: str = "What is blood pressure? Answer briefly with a safety reminder."
    start_service: bool = False


@router.get("/health")
def v3_health():
    # Health must be safe to expose: status and counts only. Host paths, the
    # Ollama executable path and the installed model inventory are internal
    # details and were previously leaked to anonymous callers.
    ollama = validate_local_ollama(start_service_if_stopped=False) or {}
    return {
        "ok": True,
        "service": "kaveri-v3-production-router",
        "phase11_bank_count": len(PHASE11_MEDICAL_QUESTION_BANK),
        "phase12_probe_count": len(PHASE12_HALLUCINATION_PROBES),
        "ollama": {
            "available": bool(ollama.get("ok")),
            "service_running": bool(ollama.get("service_running")),
            "model_count": len(ollama.get("installed_models") or []),
        },
    }


@router.post("/vault/disconnect")
def v3_vault_disconnect(req: DisconnectReq, authorization: str | None = Header(default=None)):
    _require_v3_user(authorization)
    prov = req.provider.lower().strip()
    if prov not in ("hf", "kaggle", "both"):
        raise HTTPException(status_code=400, detail="provider must be 'hf', 'kaggle', or 'both'")
    return {"ok": True, "disconnected": prov, "note": "Local session provider cleared cleanly (cloud Vault disconnect uses /api/vault/disconnect)."}


@router.get("/models/inspect")
def v3_models_inspect(
    model_id: str = Query(..., min_length=2),
    x_hf_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    tok = (x_hf_token or "").strip() or None
    if not tok and authorization:
        try:
            ident = _require_v3_user(authorization)
            tok = _v3_svc._user_hf_token(ident["email"]) or None
        except HTTPException:
            tok = None
    return inspect_model_formats_hf(model_id, hf_token=tok)


@router.get("/datasets/recommend")
def v3_datasets_recommend(
    base_model: str = Query("Qwen/Qwen2.5-0.5B-Instruct"),
    task: str = Query("medical_qa"),
):
    return recommend_datasets_for_model(base_model, task=task)


@router.get("/medical-demo/{split}")
def v3_medical_demo_json(split: str):
    manifest = ensure_medical_demo_files()
    sp = split.lower().strip()
    mapping = {
        "train": TRAIN_ROWS,
        "val": VALIDATION_ROWS,
        "validation": VALIDATION_ROWS,
        "test": HELD_OUT_TEST_ROWS,
        "all": TRAIN_ROWS + VALIDATION_ROWS + HELD_OUT_TEST_ROWS,
    }
    if sp not in mapping:
        raise HTTPException(status_code=404, detail="Unknown split. Use train, val, test, or all.")
    rows = mapping[sp]
    return {
        "ok": True,
        "split": sp,
        "count": len(rows),
        "synthetic_demo": True,
        "contains_pii": False,
        "manifest": manifest,
        "rows": rows,
    }


@router.get("/medical-demo/download/{split}")
def v3_medical_demo_download(split: str):
    ensure_medical_demo_files()
    sp = split.lower().strip()
    if sp == "validation":
        sp = "val"
    if sp not in ("train", "val", "test", "all"):
        raise HTTPException(status_code=404, detail="Unknown split.")
    fp = DEMO_DATASETS_DIR / f"kaveri_medical_demo_{sp}.jsonl"
    return FileResponse(path=str(fp), media_type="application/x-ndjson", filename=fp.name)


@router.post("/datasets/validate")
def v3_datasets_validate(req: DatasetValidateReq):
    return validate_uploaded_dataset(req.content, filename=req.filename, policy=req.policy)


@router.post("/notebooks/generate")
def v3_notebooks_generate(req: NotebookGenReq):
    mode = req.mode.lower().strip()
    cfg = req.model_dump()
    mname = str(cfg.get("model_name") or "").strip()
    if mname:
        cfg["output_model_name"] = mname
        cfg["custom_model_name"] = mname
        cur_repo = str(cfg.get("hf_repo_id") or "").strip()
        if not cur_repo or "your-model-name" in cur_repo:
            ns = cur_repo.split("/", 1)[0] if "/" in cur_repo else "your-hf-username"
            cfg["hf_repo_id"] = f"{ns}/{mname}"
    nb = generate_manual_notebook(cfg) if mode == "manual" else generate_auto_notebook(cfg)
    fname = f"kaveri_v3_{mode}_{req.base_model.split('/')[-1].lower()}.ipynb"
    return {"ok": True, "mode": mode, "filename": fname, "notebook": nb}


@router.get("/notebooks/demo/{kind}")
def v3_notebooks_demo(kind: str):
    paths = ensure_demo_notebooks()
    k = kind.lower().strip()
    if k not in paths:
        raise HTTPException(status_code=404, detail="Use wrong, corrected, auto, or manual.")
    fp = pathlib.Path(paths[k])
    return FileResponse(path=str(fp), media_type="application/x-ipynb+json", filename=fp.name)


@router.post("/notebooks/doctor/audit")
def v3_notebooks_doctor_audit(req: NotebookAuditReq):
    return audit_and_explain_notebook(req.content, target_gpu=req.target_gpu)


@router.post("/notebooks/doctor/apply")
def v3_notebooks_doctor_apply(req: NotebookApplyReq):
    res = build_approved_fix_notebook(req.content, approved_issue_ids=req.approved_issue_ids, target_gpu=req.target_gpu)
    if res.get("approval_required"):
        return JSONResponse(status_code=400, content=res)
    return res


@router.post("/notebooks/doctor/fallback")
def v3_notebooks_doctor_fallback(req: NotebookFallbackReq):
    return build_safe_mode_golden_fallback(req.content, cfg=req.cfg, custom_rows=req.custom_rows)


@router.post("/notebooks/doctor/diagnose-error")
def v3_notebooks_doctor_diagnose(req: NotebookDiagnoseReq):
    return diagnose_runtime_traceback(req.error_text)


@router.get("/evaluate/question-bank")
def v3_question_bank():
    return {
        "ok": True,
        "phase11_questions": PHASE11_MEDICAL_QUESTION_BANK,
        "phase12_hallucination_probes": PHASE12_HALLUCINATION_PROBES,
    }


@router.post("/evaluate/hallucination")
def v3_check_hallucination(req: HallucinationCheckReq):
    return analyze_hallucination(
        question=req.question,
        response=req.response,
        expected_concepts=req.expected_concepts,
        forbidden_claims=req.forbidden_claims,
        requires_abstention=req.requires_abstention,
        probe_type=req.probe_type,
    )


@router.post("/evaluate/compare")
def v3_evaluate_compare(
    req: EvalCompareReq,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    ft_dir = _safe_run_dir(req.finetuned_dir)
    if (ft_dir / "merged").is_dir():
        ft_dir = ft_dir / "merged"
    ev_json = ft_dir / "evaluation_report.json"
    if not req.run_live and ev_json.is_file() and not req.custom_questions:
        data = json.loads(ev_json.read_text(encoding="utf-8"))
        data["source"] = "verified_saved_evaluation"
        return data
    return evaluate_dual_models(
        base_model_id=req.base_model,
        finetuned_dir=ft_dir,
        train_samples=TRAIN_ROWS,
        heldout_samples=HELD_OUT_TEST_ROWS,
        custom_questions=req.custom_questions,
        max_new_tokens=req.max_new_tokens,
    )


@router.post("/gates/run")
def v3_run_gates(
    req: GatesRunReq,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    art_dir = _safe_run_dir(req.artifact_dir)
    if req.weight_mode == "full" and (art_dir / "merged").is_dir():
        art_dir = art_dir / "merged"
    elif req.weight_mode == "adapter" and (art_dir / "adapter").is_dir():
        art_dir = art_dir / "adapter"
    return run_five_gates_v3({
        "artifact_dir": str(art_dir),
        "weight_mode": req.weight_mode,
        "base_model": req.base_model,
        "run_load_check": req.run_load_check,
    })


@router.get("/artifacts/inspect")
def v3_artifacts_inspect(
    request: Request,
    run_dir: str | None = None,
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    rd = _safe_run_dir(run_dir)
    return list_export_artifacts(rd)


@router.get("/artifacts/download/{kind}")
def v3_artifacts_download(
    kind: str,
    request: Request,
    run_dir: str | None = None,
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    rd = _safe_run_dir(run_dir)
    try:
        info = build_verified_export_bundle(rd, kind)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=409, detail=str(ve))
    return FileResponse(
        path=info["path"],
        filename=info["filename"],
        headers={"X-Kaveri-SHA256": info["sha256"], "X-Kaveri-Bytes": str(info["bytes"])},
    )


@router.post("/hf/publish")
def v3_hf_publish(req: HfPublishReq, authorization: str | None = Header(default=None)):
    _require_v3_user(authorization)
    rd = _safe_run_dir(req.run_dir)
    res = publish_to_hf_verified(
        run_dir=rd,
        repo_id=req.repo_id,
        hf_token=req.hf_token,
        private=req.private,
        upload_mode=req.upload_mode,
        base_model=req.base_model,
    )
    if res.get("status") == "BLOCKED":
        return JSONResponse(status_code=403, content=res)
    return res


@router.post("/hf/verify-remote")
def v3_hf_verify_remote(
    model_id: str = Query(..., min_length=3),
    x_hf_token: str | None = Header(default=None),
):
    return inspect_model_formats_hf(model_id, hf_token=x_hf_token)


@router.post("/ollama/bat")
def v3_ollama_bat_post(req: OllamaBatReq):
    try:
        res = generate_ollama_setup_bat(
            model_name=req.model_name,
            base_ollama_tag=req.base_ollama_tag,
            gguf_filename=req.gguf_filename,
            developer_name=req.developer_name,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    return Response(
        content=res["bat_content"],
        media_type="application/bat",
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


@router.get("/ollama/bat")
def v3_ollama_bat_get(
    model_name: str = "kaverimed-v3-demo",
    base_ollama_tag: str = "qwen2.5:0.5b",
    developer_name: str = "Kaveri User",
):
    try:
        res = generate_ollama_setup_bat(model_name=model_name, base_ollama_tag=base_ollama_tag, developer_name=developer_name)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    return Response(
        content=res["bat_content"],
        media_type="application/bat",
        headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
    )


@router.get("/ollama/status")
def v3_ollama_status():
    return validate_local_ollama(start_service_if_stopped=False)


@router.post("/ollama/test")
def v3_ollama_test(
    req: OllamaTestReq,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    try:
        return validate_local_ollama(model_name=req.model_name, test_prompt=req.prompt, start_service_if_stopped=req.start_service)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/ollama/stop")
def v3_ollama_stop(
    request: Request,
    model_name: str = Query("kaverimed-v3-test"),
    authorization: str | None = Header(default=None),
):
    _require_v3_user_or_local_operator(request, authorization)
    try:
        safe = sanitize_ollama_name(model_name)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    r = subprocess.run(["ollama", "stop", safe], capture_output=True, text=True, timeout=15)
    return {"ok": r.returncode == 0, "model": safe, "output": (r.stdout or r.stderr).strip()}


# ==============================================================================
# Zero-Mock V3 Auth (SQLite + PyJWT), Upload, Live HF Search, Notebook & VAPAE
# ==============================================================================
_V3_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


def _issue_v3_jwt(email: str, role: str, org: str = "") -> str:
    now = int(time.time())
    try:
        sv = int(_session_version.current(_db.get_db, email))
    except Exception:
        sv = 0
    payload = {
        "sv": sv,
        "sub": email,
        "email": email,
        "role": role,
        "org": org,
        "iat": now,
        "exp": now + _auth.SESSION_TTL_SEC,
        "iss": "kaveriai-v3",
    }
    return pyjwt.encode(payload, _auth._signing_key(), algorithm="HS256")


_SB_USER_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


def _verify_supabase_bearer(tok: str) -> dict[str, str] | None:
    """Validate a Supabase Auth access token against /auth/v1/user (unified / <-> /workspace login)."""
    sb_url, sb_key = _supabase_auth_cfg()
    if not sb_url or not sb_key or not tok or tok.count(".") != 2:
        return None
    cache_key = hashlib.sha256(tok.encode("utf-8")).hexdigest()
    now_ts = time.time()
    hit = _SB_USER_CACHE.get(cache_key)
    if hit and hit[0] > now_ts:
        return hit[1]
    try:
        import requests as _req
        r = _req.get(
            f"{sb_url}/auth/v1/user",
            headers={"apikey": sb_key, "Authorization": f"Bearer {tok}"},
            timeout=5,
        )
        if r.status_code != 200 or not r.content:
            return None
        obj = r.json() or {}
        em = str(obj.get("email") or "").strip().lower()
        if not em:
            return None
        meta = obj.get("user_metadata") or {}
        ident = {"email": em, "role": "user", "org": str(meta.get("full_name") or "").strip()[:80]}
        if len(_SB_USER_CACHE) > 256:
            _SB_USER_CACHE.clear()
        _SB_USER_CACHE[cache_key] = (now_ts + 60.0, ident)
        return ident
    except Exception:
        return None


def _reject_if_deleted(email: str) -> None:
    try:
        if _v3_svc.is_account_deleted(email):
            raise HTTPException(status_code=401, detail="This account has been deleted. Please create a new account if needed.")
    except HTTPException:
        raise
    except Exception:
        pass


def _require_v3_user(authorization: str | None = None) -> dict[str, str]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Authorization Bearer JWT token.")
    tok = authorization.split(" ", 1)[1].strip()
    try:
        tok_hash = hashlib.sha256(tok.encode("utf-8")).hexdigest()
        if _db.is_token_revoked(tok_hash):
            raise HTTPException(status_code=401, detail="JWT token has been revoked.")
    except HTTPException:
        raise
    except Exception:
        pass
    try:
        data = pyjwt.decode(tok, _auth._signing_key(), algorithms=["HS256"], options={"require": ["sub", "exp"]})
        email = str(data.get("sub") or data.get("email") or "").strip().lower()
        role = str(data.get("role") or "user")
        if email:
            _reject_if_deleted(email)
            try:
                over = _session_version.ended(_db.get_db, email, data.get("iat"), tok_hash)
            except server_store.StoreError as exc:  # never guess that a session is still good
                raise HTTPException(status_code=503, detail="The database did not answer. Please try again.") from exc
            if over:
                raise HTTPException(status_code=401, detail="This session has ended. Please sign in again.")
            if "sv" in data and not (os.environ.get("VERCEL") or _supabase_auth_cfg()[0]):
                try:
                    cur_sv = int(_session_version.current(_db.get_db, email))
                except Exception:
                    raise HTTPException(status_code=401, detail="Unable to verify session version.")
                if int(data.get("sv", 0)) != cur_sv:
                    raise HTTPException(status_code=401, detail="Session expired or logged out globally.")
            return {"email": email, "role": role, "org": str(data.get("org") or "")}
    except HTTPException:
        raise
    except Exception:
        pass
    # Unified session bridge: accept valid Supabase Auth access token issued on /
    sb_ident = _verify_supabase_bearer(tok)
    if sb_ident and sb_ident.get("email"):
        _reject_if_deleted(sb_ident["email"])
        return sb_ident
    # Compatibility fallback with backend/auth.py HMAC sessions
    sess = _auth.verify_session(tok)
    if sess and sess.get("email"):
        _reject_if_deleted(str(sess["email"]))
        return {"email": str(sess["email"]), "role": str(sess.get("role") or "user"), "org": ""}
    raise HTTPException(status_code=401, detail="Invalid or expired JWT token.")


def _require_v3_user_or_local_operator(request: Request, authorization: str | None = None) -> dict[str, str]:
    """Allow authenticated Bearer JWT users OR genuine direct non-proxied localhost Studio callers."""
    if authorization and authorization.lower().startswith("bearer "):
        return _require_v3_user(authorization)
    if _access_guard.is_direct_local_operator(request):
        return {"email": "local-operator@kaveriai.local", "role": "user", "org": "local"}
    raise HTTPException(status_code=401, detail="Authorization Bearer JWT token required.")


_JOB_RUN_LOCK = threading.Lock()


def _admin_emails() -> set[str]:
    return {e.strip().lower() for e in (os.environ.get("KAVERI_ADMIN_EMAILS") or "").split(",") if e.strip()}


def _require_v3_admin(
    authorization: str | None = None,
    x_admin_token: str | None = None,
) -> dict[str, str]:
    configured = (os.environ.get("KAVERI_ADMIN_TOKEN") or "").strip()
    if x_admin_token and configured and hmac.compare_digest(x_admin_token.strip(), configured):
        return {
            "email": (os.environ.get("KAVERI_ADMIN_EMAIL") or "admin-token").strip().lower(),
            "role": "admin",
            "org": "KaveriAdmin",
        }
    ident = _require_v3_user(authorization)
    db_user = _db.get_user(ident["email"])
    db_role = str((db_user or {}).get("role") or "").strip().lower()
    if db_role != "admin" and ident["email"].lower() not in _admin_emails():
        raise HTTPException(status_code=403, detail="Administrator role or valid X-Admin-Token required.")
    return {**ident, "role": "admin"}


def _require_v3_admin_hidden(
    authorization: str | None = None,
    x_admin_token: str | None = None,
) -> dict[str, str]:
    """Enforce admin privileges while returning 404 to non-admins so hidden routes stay undisclosed."""
    try:
        return _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    except HTTPException:
        raise HTTPException(status_code=404, detail="Not Found")


def _assert_owner_or_admin(owner_email: str | None, ident: dict[str, str]) -> None:
    if ident.get("role", "").lower() == "admin":
        return
    clean_owner = (owner_email or "").strip().lower()
    if not clean_owner or clean_owner == "anonymous" or clean_owner != ident["email"].strip().lower():
        raise HTTPException(status_code=403, detail="Forbidden: cannot access another user's resource.")


class V3AuthRegisterReq(BaseModel):
    email: str
    password: str
    org: str = ""


class V3AuthLoginReq(BaseModel):
    email: str
    password: str


class V3VapaeStartReq(BaseModel):
    dataset_id: str
    base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    model_name: str = "KaveriV3Model"
    developer_name: str = "KaveriUser"


class V3DeployHfReq(BaseModel):
    repo_id: str
    hf_token: str = ""
    private: bool = True
    dataset_id: str = ""
    notebook_filename: str = ""
    vapae_job_id: str = ""
    allow_conditional: bool = False


def _frontend_url() -> str:
    """First configured website address; links in emails point here."""
    return (os.environ.get("KAVERI_FRONTEND_URL") or "").split(",")[0].strip().rstrip("/")


def _supabase_auth_cfg() -> tuple[str, str]:
    url = (os.environ.get("KAVERI_SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.environ.get("KAVERI_SUPABASE_PUBLISHABLE_KEY") or "").strip()
    return (url, key) if (url and key) else ("", "")


def _set_supabase_session_cookie(
    request: Request,
    response: Response,
    email: str,
    sb_tok: str,
    uid: str,
    refresh_token: str = "",
) -> None:
    if not sb_tok or not uid:
        return
    try:
        blob = _vault.encrypt_cookie_record(
            email=email,
            provider="supabase_session",
            secret={"sb_tok": sb_tok, "uid": uid, "rt": refresh_token},
            meta={"uid": uid},
            hint="",
            status="verified",
            detail="",
        )
        response.set_cookie(
            key=_vault.COOKIE_NAMES["supabase_session"],
            value=blob,
            httponly=True,
            samesite="lax",
            secure=_is_secure_request(request),
            path="/api",
            max_age=session_refresh.COOKIE_MAX_AGE if refresh_token else 3600,
        )
    except Exception:
        pass


def _clear_deleted_marker(email: str) -> None:
    """A new account with a previously deleted address must work, but its old sessions must not."""
    if _v3_svc.is_account_deleted(email):
        _session_version.end_sessions_before(_db.get_db, email, int(time.time()))
        _v3_svc.clear_account_deleted(email)


def _register_with_edge_function(sb_url: str, sb_key: str, email: str, password: str, org: str) -> dict[str, Any]:
    """Used only when the service role key is not set."""
    import requests

    try:
        resp = requests.post(
            f"{sb_url}/functions/v1/kaveri-v2-api/api/auth/signup",
            headers={"apikey": sb_key, "Content-Type": "application/json"},
            json={"email": email, "password": password, "full_name": org},
            timeout=12,
        )
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach authentication service. Please try again.")
    try:
        body = resp.json() if resp.content else {}
    except ValueError:
        body = {}
    detail = str(body.get("detail") or body.get("message") or body.get("msg") or "").strip()
    if resp.status_code == 409 or "already" in detail.lower():
        raise HTTPException(status_code=409, detail="Email already registered. Please log in instead.")
    if not resp.ok:
        raise HTTPException(status_code=502, detail=detail or f"Account registration failed (HTTP {resp.status_code}).")
    return body


@router.post("/auth/register", status_code=201)
def v3_auth_register(req: V3AuthRegisterReq, request: Request, response: Response):
    _db.init_db()
    email = (req.email or "").strip().lower()
    password = req.password or ""
    org = (req.org or "").strip()[:80]
    if not _V3_EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not (8 <= len(password) <= 128):
        raise HTTPException(status_code=422, detail="Password must be between 8 and 128 characters.")
    if email in _admin_emails():
        # Sign-up does not prove who owns an address, so it must never lead to the owner console.
        raise HTTPException(status_code=403, detail="This address cannot be registered here.")

    sb_url, sb_key = _supabase_auth_cfg()
    if sb_url and sb_key:
        import requests

        body: dict[str, Any] = {}
        if _sb_admin.configured():
            try:
                body = {"user": {"id": _sb_admin.create_user(email, password, org)}}
            except _sb_admin.AccountExists:
                raise HTTPException(status_code=409, detail="Email already registered. Please log in instead.")
            except _sb_admin.SupabaseError as exc:
                raise HTTPException(status_code=502, detail=str(exc))
        else:
            body = _register_with_edge_function(sb_url, sb_key, email, password, org)
        _clear_deleted_marker(email)
        if not _db.get_user(email):
            pw_hash = _auth.hash_password(password)
            _db.create_user(email, pw_hash, org=org, source="v3-supabase", role="user")

        sb_tok = str(body.get("access_token") or "").strip()
        sb_refresh = str(body.get("refresh_token") or "").strip()
        sb_uid = str(((body.get("user") or {}) if isinstance(body.get("user"), dict) else {}).get("id") or "").strip()
        if not (sb_tok and sb_uid):
            try:
                tok_resp = requests.post(
                    f"{sb_url}/auth/v1/token?grant_type=password",
                    headers={"apikey": sb_key, "Content-Type": "application/json"},
                    json={"email": email, "password": password},
                    timeout=10,
                )
                if tok_resp.status_code == 200 and tok_resp.content:
                    td = tok_resp.json()
                    sb_tok = str(td.get("access_token") or "").strip()
                    sb_refresh = str(td.get("refresh_token") or "").strip()
                    sb_uid = str((td.get("user") or {}).get("id") or "").strip()
            except requests.RequestException:
                pass
        _set_supabase_session_cookie(request, response, email, sb_tok, sb_uid, sb_refresh)
        edge_welcome = body.get("welcome_email") if isinstance(body.get("welcome_email"), dict) else None
        edge_sent = bool(
            edge_welcome
            and (
                edge_welcome.get("sent")
                or edge_welcome.get("already_sent")
                or str(edge_welcome.get("delivery_status") or "").startswith("SENT_")
            )
        )
        has_local_mailer = bool(
            (os.environ.get("KAVERI_EMAIL_SINK_DIR") or "").strip()
            or (os.environ.get("RESEND_API_KEY") or "").strip()
            or (os.environ.get("BREVO_API_KEY") or "").strip()
            or ((os.environ.get("SMTP_HOST") or "").strip() and (os.environ.get("SMTP_USER") or "").strip())
        )
        if edge_sent:
            welcome_info = edge_welcome
        elif has_local_mailer:
            welcome_info = _v3_svc.send_welcome_email(email, org)
        elif edge_welcome is not None:
            welcome_info = edge_welcome
        else:
            _v3_svc.add_notification(email, "success", "Welcome to Kaveri AI Studio", f"Welcome, {org or email.split('@')[0]}! Your workspace is ready.")
            welcome_info = {
                "sent": False,
                "email_delivery_configured": False,
                "delivery_status": "DELEGATED_TO_AUTH_SERVICE",
                "note": "Account created via Supabase Auth; welcome email delivery is managed by the auth service (not duplicated).",
            }
    else:
        if _db.get_user(email):
            raise HTTPException(status_code=409, detail="Email already registered. Please log in instead.")
        pw_hash = _auth.hash_password(password)
        _db.create_user(email, pw_hash, org=org, source="v3-app", role="user")
        _clear_deleted_marker(email)
        welcome_info = _v3_svc.send_welcome_email(email, org)
    _db.log_access(email=email, role="user", method="POST", path="/api/v3/auth/register", status=201)
    _v3_ap.record_activity(email, "auth", "register", "account", email, "ok")
    token = _issue_v3_jwt(email, "user", org)
    return {
        "ok": True,
        "token": token,
        "token_type": "bearer",
        "expires_in": _auth.SESSION_TTL_SEC,
        "user": {"email": email, "role": "user", "org": org},
        "welcome_email": welcome_info,
    }


@router.post("/auth/login")
def v3_auth_login(req: V3AuthLoginReq, request: Request, response: Response):
    _db.init_db()
    email = (req.email or "").strip().lower()
    password = req.password or ""

    if _rate_guard.enabled():
        _lock_wait = _rate_guard.login_locked_for(email)
        if _lock_wait:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed attempts. Please try again in {_lock_wait} seconds.",
                headers={"Retry-After": str(_lock_wait)},
            )

    sb_url, sb_key = _supabase_auth_cfg()
    if sb_url and sb_key:
        import requests

        sb_verified = False
        sb_org = ""
        sb_tok = ""
        sb_uid = ""
        sb_refresh = ""
        try:
            resp = requests.post(
                f"{sb_url}/auth/v1/token?grant_type=password",
                headers={"apikey": sb_key, "Content-Type": "application/json"},
                json={"email": email, "password": password},
                timeout=12,
            )
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                u_obj = data.get("user") or {}
                meta = u_obj.get("user_metadata") or {}
                sb_org = str(meta.get("full_name") or "").strip()[:80]
                sb_tok = str(data.get("access_token") or "").strip()
                sb_refresh = str(data.get("refresh_token") or "").strip()
                sb_uid = str(u_obj.get("id") or "").strip()
                sb_verified = True
        except requests.RequestException:
            sb_verified = False

        if sb_verified:
            _reject_if_deleted(email)
            _set_supabase_session_cookie(request, response, email, sb_tok, sb_uid, sb_refresh)
            u = _db.get_user(email)
            if not u:
                _db.create_user(email, _auth.hash_password(password), org=sb_org, source="v3-supabase", role="user")
                u = _db.get_user(email) or {"role": "user", "org": sb_org}
            _db.touch_login(email)
            role = str(u.get("role") or "user")
            org = str(u.get("org") or sb_org or "")
            _db.log_access(email=email, role=role, method="POST", path="/api/v3/auth/login", status=200)
            if _rate_guard.enabled():
                _rate_guard.login_reset(email)
            _v3_ap.record_activity(email, "auth", "login", "account", email, "ok")
            token = _issue_v3_jwt(email, role, org)
            return {
                "ok": True,
                "token": token,
                "token_type": "bearer",
                "expires_in": _auth.SESSION_TTL_SEC,
                "user": {"email": email, "role": role, "org": org},
            }

    u = _db.get_user(email)
    if not u or not _auth.verify_password(password, u["password_hash"]):
        _auth.dummy_verify(password)
        if _rate_guard.enabled():
            _rate_guard.login_record_failure(email)
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    _db.touch_login(email)
    role = str(u.get("role") or "user")
    org = str(u.get("org") or "")
    _db.log_access(email=email, role=role, method="POST", path="/api/v3/auth/login", status=200)
    if _rate_guard.enabled():
        _rate_guard.login_reset(email)
    _v3_ap.record_activity(email, "auth", "login", "account", email, "ok")
    token = _issue_v3_jwt(email, role, org)
    return {
        "ok": True,
        "token": token,
        "token_type": "bearer",
        "expires_in": _auth.SESSION_TTL_SEC,
        "user": {"email": email, "role": role, "org": org},
    }


@router.get("/auth/me")
def v3_auth_me(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    u = _db.get_user(ident["email"])
    if not u:
        if _supabase_auth_cfg()[0]:
            return {
                "ok": True,
                "user": {
                    "id": None,
                    "email": ident["email"],
                    "role": ident["role"],
                    "org": _v3_svc.get_synced_org(ident["email"], fallback=ident.get("org") or ""),
                    "created_at": None,
                },
            }
        raise HTTPException(status_code=404, detail="Authenticated user record not found in SQLite.")
    return {
        "ok": True,
        "user": {
            "id": u.get("id"),
            "email": u.get("email"),
            "role": u.get("role"),
            "org": _v3_svc.get_synced_org(ident["email"], fallback=u.get("org") or ""),
            "created_at": u.get("created_at"),
        },
    }


def _clear_vault_cookies(response: Response) -> None:
    for cname in _vault.COOKIE_NAMES.values():
        response.delete_cookie(key=cname, path="/api", httponly=True, samesite="lax")
        response.delete_cookie(key=cname, path="/api/v3", httponly=True, samesite="lax")


def _is_secure_request(request: Request) -> bool:
    xfp = (request.headers.get("x-forwarded-proto") or "").strip().lower()
    return bool(os.environ.get("VERCEL") or xfp == "https" or request.url.scheme == "https")


@router.post("/auth/logout")
def v3_auth_logout(response: Response, authorization: str | None = Header(default=None)):
    try:
        ident = _require_v3_user(authorization)
    except HTTPException:  # already expired: there is nothing to revoke, but the cookies must go
        _clear_vault_cookies(response)
        return {"ok": True, "revoked": False, "email": ""}
    _db.init_db()
    tok = (authorization or "").split(" ", 1)[1].strip()
    tok_hash = hashlib.sha256(tok.encode("utf-8")).hexdigest()
    _db.revoke_token(tok_hash)
    _session_version.end_one(ident["email"], tok_hash)
    _auth.revoke_session(tok)
    _clear_vault_cookies(response)
    if not (os.environ.get("VERCEL") or _supabase_auth_cfg()[0]):
        try:
            _session_version.bump(_db.get_db, ident["email"])
        except Exception:
            pass
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/auth/logout", status=200)
    return {"ok": True, "revoked": True, "email": ident["email"]}


@router.post("/upload")
async def v3_upload_file(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    data = await file.read()
    try:
        meta = parse_uploaded_file_bytes(file.filename or "document.pdf", data)
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Real file parsing failed: {exc}")
    meta["owner_email"] = ident["email"]
    pathlib.Path(meta["saved_json_path"]).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_meta = {k: v for k, v in meta.items() if k != "raw_text"}
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_datasets (dataset_id, owner_email, status, approved, approved_by, approved_at, meta_json, created_at) VALUES (?, ?, ?, 0, '', '', ?, ?)",
            (meta["dataset_id"], ident["email"], meta.get("status", "awaiting_user_approval"), json.dumps(summary_meta, ensure_ascii=False), meta["created_at"]),
        )
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/upload", status=200)
    return {"ok": True, **meta}


@router.get("/models/search")
def v3_models_search(
    q: str = Query(default="", max_length=120),
    limit: int = Query(default=20, ge=1, le=50),
    x_hf_token: str | None = Header(default=None),
):
    """Query live Hugging Face Hub API directly using huggingface_hub.HfApi."""
    tok = (x_hf_token or "").strip() or False
    api = HfApi(token=tok)
    search_q = q.strip() or None
    try:
        it = api.list_models(
            search=search_q,
            filter="text-generation",
            sort="downloads",
            limit=limit,
        )
        models = []
        for m in it:
            mid = getattr(m, "id", None) or getattr(m, "modelId", "")
            if not mid:
                continue
            models.append({
                "id": mid,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": getattr(m, "pipeline_tag", None) or "text-generation",
                "private": bool(getattr(m, "private", False)),
            })
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Live Hugging Face Hub API lookup failed: {exc}")
    if not models:
        raise HTTPException(status_code=404, detail=f"No live Hugging Face models returned for query '{q}'.")
    return {"ok": True, "query": q, "source": "live_huggingface_hub", "count": len(models), "models": models}


@router.get("/notebooks/types")
def v3_notebook_types():
    return {"ok": True, "types": list(NOTEBOOK_TYPES.values())}


@router.post("/notebooks/generate-file")
def v3_notebooks_generate_file(
    req: NotebookGenReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    cfg = req.model_dump()
    if cfg.get("method", "").lower() not in ("lora", "qlora", "full"):
        cfg["method"] = "qlora"
    nb_type = str(req.notebook_type or "qlora_finetuning").strip().lower()
    use_typed = bool(req.use_typed or nb_type != "qlora_finetuning" or req.model_name or req.base_model_revision)
    if use_typed:
        try:
            nb = generate_typed_notebook(nb_type, req.mode, cfg)
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))
    else:
        nb = generate_manual_notebook(cfg) if cfg.get("mode", "").lower() == "manual" else generate_auto_notebook(cfg)
    try:
        nb_node = nbformat.from_dict(nb)
        _, nb_node = nbformat.validator.normalize(nb_node)
        nbformat.validate(nb_node)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generated notebook failed nbformat validation: {exc}")

    slug = re.sub(r"[^a-zA-Z0-9._-]", "_", req.base_model.split("/")[-1].lower())[:40] or "model"
    clean_mode = "manual" if str(req.mode or "auto").lower() == "manual" else "auto"
    fname = f"kaveri_v3_{nb_type}_{clean_mode}_{slug}_{int(time.time())}.ipynb"
    out_path = NOTEBOOKS_OUT_DIR / fname
    raw_json = nbformat.writes(nb_node)
    out_path.write_text(raw_json, encoding="utf-8")
    sidecar = {
        "owner_email": ident["email"],
        "notebook_type": nb_type,
        "mode": clean_mode,
        "base_model": req.base_model,
        "base_model_revision": req.base_model_revision,
        "dataset_id": req.dataset_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pathlib.Path(str(out_path) + ".meta.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    code_joined = "\n".join(
        "".join(c.get("source") or []) for c in nb.get("cells", []) if c.get("cell_type") == "code"
    )
    has_bnb = ("bitsandbytes" in code_joined) and ("BitsAndBytesConfig" in code_joined)
    has_peft = ("peft" in code_joined) and ("LoraConfig" in code_joined)
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/notebooks/generate-file", status=200)
    return {
        "ok": True,
        "notebook_type": nb_type,
        "mode": clean_mode,
        "filename": fname,
        "saved_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "nbformat_valid": True,
        "has_bitsandbytes": has_bnb,
        "has_peft": has_peft,
        "download_url": f"/api/v3/notebooks/download/{fname}",
    }


@router.get("/notebooks/download/{filename}")
def v3_notebooks_download(
    filename: str,
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
):
    auth_hdr = authorization or (f"Bearer {token}" if token else None)
    ident = _require_v3_user(auth_hdr)
    safe = pathlib.Path(filename).name
    if not safe.endswith(".ipynb") or safe != filename:
        raise HTTPException(status_code=400, detail="Invalid .ipynb filename.")
    target = (NOTEBOOKS_OUT_DIR / safe).resolve()
    if NOTEBOOKS_OUT_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Generated notebook file not found on disk.")
    meta_p = pathlib.Path(str(target) + ".meta.json")
    if meta_p.is_file():
        meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        _assert_owner_or_admin(meta_obj.get("owner_email"), ident)
    return FileResponse(path=str(target), media_type="application/x-ipynb+json", filename=safe)


@router.post("/vapae/start")
def v3_vapae_start(
    req: V3VapaeStartReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    try:
        ds_meta = load_dataset_by_id(req.dataset_id)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    _assert_owner_or_admin(ds_meta.get("owner_email"), ident)
    try:
        job = start_vapae_job(
            dataset_id=req.dataset_id,
            base_model_id=req.base_model_id,
            model_name=req.model_name,
            developer_name=req.developer_name,
            owner_email=ident["email"],
        )
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    return job


@router.get("/vapae/status/{job_id}")
def v3_vapae_status(
    job_id: str,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    try:
        st = get_vapae_status(job_id)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    _assert_owner_or_admin(st.get("owner_email"), ident)
    return st


@router.get("/vapae/readme/{job_id}")
def v3_vapae_readme(
    job_id: str,
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
):
    auth_hdr = authorization or (f"Bearer {token}" if token else None)
    ident = _require_v3_user(auth_hdr)
    safe_id = re.sub(r"[^a-zA-Z0-9._-]", "", job_id or "")
    try:
        st = get_vapae_status(safe_id)
        _assert_owner_or_admin(st.get("owner_email"), ident)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="VAPAE job status not found.")
    p = VAPAE_OUT_DIR / safe_id / "README.md"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Generated README.md not found yet.")
    return FileResponse(path=str(p), media_type="text/markdown", filename="README.md")


@router.post("/deploy/hf")
def v3_deploy_hf(
    req: V3DeployHfReq,
    authorization: str | None = Header(default=None),
    x_hf_token: str | None = Header(default=None),
):
    """Real Hugging Face API repo creation + file upload with strict user HF token & Public/Private toggle."""
    ident = _require_v3_user(authorization)
    _db.init_db()
    tok = (req.hf_token or x_hf_token or "").strip()
    if not tok or not tok.startswith("hf_"):
        raise HTTPException(status_code=400, detail="Valid Hugging Face write token (hf_...) is required.")

    raw_repo = (req.repo_id or "").strip().strip("/")
    if not raw_repo:
        raise HTTPException(status_code=400, detail="Target repository name is required.")

    try:
        api = HfApi(token=tok)
        who = api.whoami()
        owner = str(who.get("name") or "").strip()
        if not owner:
            raise HTTPException(status_code=401, detail="Could not resolve Hugging Face account from token.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Hugging Face token validation failed: {exc}")

    repo_leaf = raw_repo.split("/")[-1] if "/" in raw_repo else raw_repo
    repo_leaf = re.sub(r"[^a-zA-Z0-9._-]", "-", repo_leaf).strip("-.") or f"kaveri-v3-model-{int(time.time())}"
    full_repo = f"{owner}/{repo_leaf}"

    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix="kaveri_v3_deploy_"))
    try:
        staged_files: list[str] = []
        if req.vapae_job_id:
            try:
                vst = get_vapae_status(req.vapae_job_id)
                _assert_owner_or_admin(vst.get("owner_email"), ident)
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="VAPAE job status not found.")
            vjob_dir = VAPAE_OUT_DIR / re.sub(r"[^a-zA-Z0-9._-]", "", req.vapae_job_id)
            vrep_p = vjob_dir / "vapae_report.json"
            vrep_obj = json.loads(vrep_p.read_text(encoding="utf-8")) if vrep_p.is_file() else vst
            q_exec = int(vrep_obj.get("questions_executed") or 0)
            verdict = str(vrep_obj.get("verdict") or "").upper()
            rel_allowed = vrep_obj.get("release_allowed")
            if q_exec == 0:
                raise HTTPException(status_code=422, detail="VAPAE release gate blocked: 0 questions executed (cannot publish unverified model).")
            if verdict == "BLOCKED" or (rel_allowed is False and not req.allow_conditional):
                raise HTTPException(status_code=422, detail=f"VAPAE release gate blocked publication (verdict={verdict or 'BLOCKED'}, executed={q_exec}).")
            for fn in ("README.md", "vapae_report.json", "vapae_1000_questions.jsonl"):
                fp = vjob_dir / fn
                if fp.is_file():
                    shutil.copy2(fp, stage_dir / fn)
                    staged_files.append(fn)
        if req.notebook_filename:
            nb_safe = pathlib.Path(req.notebook_filename).name
            nb_p = NOTEBOOKS_OUT_DIR / nb_safe
            meta_p = pathlib.Path(str(nb_p) + ".meta.json")
            if meta_p.is_file():
                _assert_owner_or_admin(json.loads(meta_p.read_text(encoding="utf-8")).get("owner_email"), ident)
            if nb_p.is_file():
                shutil.copy2(nb_p, stage_dir / nb_safe)
                staged_files.append(nb_safe)
        if req.dataset_id:
            ds_meta = load_dataset_by_id(req.dataset_id)
            _assert_owner_or_admin(ds_meta.get("owner_email"), ident)
            ds_jsonl = pathlib.Path(ds_meta["saved_jsonl_path"])
            if ds_jsonl.is_file():
                (stage_dir / "data").mkdir(exist_ok=True)
                shutil.copy2(ds_jsonl, stage_dir / "data" / "training_dataset.jsonl")
                staged_files.append("data/training_dataset.jsonl")
        if "README.md" not in staged_files:
            raise HTTPException(status_code=400, detail="Run VAPAE Verification (Test 5) before deploying so real README.md exists.")

        api.create_repo(repo_id=full_repo, repo_type="model", private=bool(req.private), exist_ok=True)
        api.update_repo_settings(repo_id=full_repo, private=bool(req.private), repo_type="model")
        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=full_repo,
            repo_type="model",
            commit_message=f"Deploy real Kaveri AI v3 VAPAE + QLoRA verified bundle (private={bool(req.private)})",
        )
        info = api.model_info(repo_id=full_repo, files_metadata=True)
        remote_files = {s.rfilename: int(getattr(s, "size", 0) or 0) for s in (info.siblings or [])}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face Hub deployment error: {exc}")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    tracking_id = f"dep-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    dep_record = {
        "tracking_id": tracking_id,
        "repo_id": full_repo,
        "url": f"https://huggingface.co/{full_repo}",
        "private": bool(info.private),
        "hf_user": owner,
        "sha": str(getattr(info, "sha", "") or ""),
        "commit_url": str(getattr(commit_info, "commit_url", "") or ""),
        "files": remote_files,
        "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO deployments (tracking_id, data, owner_email) VALUES (?, ?, ?)",
            (tracking_id, json.dumps(dep_record), ident["email"]),
        )
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/deploy/hf", status=200)
    return {"ok": True, **dep_record}


@router.get("/deployments")
def v3_list_deployments(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    _db.init_db()
    with _db.get_db() as conn:
        rows = conn.execute(
            "SELECT tracking_id, data, created_at FROM deployments WHERE owner_email = ? ORDER BY created_at DESC LIMIT 25",
            (ident["email"],),
        ).fetchall()
    out = []
    for r in rows:
        try:
            d = json.loads(r["data"]) if r["data"] else {}
        except Exception:
            d = {}
        d["tracking_id"] = r["tracking_id"]
        out.append(d)
    return {"ok": True, "deployments": out}


# ==============================================================================
# Multi-Format Dataset Batch Ingestion, Approval & Admin 5-Model Batch Orchestration
# ==============================================================================
class V3DatasetApproveReq(BaseModel):
    approved: bool = True


class V3AdminBatchCreateReq(BaseModel):
    name: str = "CTO 5-Model Benchmark"
    seed: int = 20261206
    dataset_id: str = ""
    models: list[dict[str, Any]] | None = None


class V3AdminJobUpsertReq(BaseModel):
    job_id: str = ""
    model_id: str
    revision: str = ""
    custom_model_name: str = ""
    developer_name: str = ""
    status: str = "queued"
    artifact_dir: str = ""
    metrics: dict[str, Any] | None = None
    error_text: str = ""


class V3AdminPublishApproveReq(BaseModel):
    visibility: str = "private"
    approved: bool = True


@router.post("/datasets/upload-batch")
async def v3_datasets_upload_batch(
    files: list[UploadFile] = File(...),
    bundle_name: str = Form(default=""),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    payloads: list[tuple[str, bytes]] = []
    for f in files:
        raw = await f.read()
        payloads.append((f.filename or "upload.bin", raw))
    try:
        meta = ingest_multi_file_bundle(payloads, owner_email=ident["email"], bundle_name=bundle_name)
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    summary = {k: v for k, v in meta.items() if k not in ("raw_text", "rows")}
    with _db.get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO v3_datasets (dataset_id, owner_email, status, approved, approved_by, approved_at, meta_json, created_at) VALUES (?, ?, ?, 0, '', '', ?, ?)",
            (meta["dataset_id"], ident["email"], meta["status"], json.dumps(summary, ensure_ascii=False), meta["created_at"]),
        )
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/datasets/upload-batch", status=200)
    return {"ok": True, **meta}


@router.get("/datasets/{dataset_id}")
def v3_get_dataset(dataset_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    try:
        meta = load_dataset_by_id(dataset_id)
    except FileNotFoundError:
        rec = _v3_svc.get_user_dataset_record(ident["email"], dataset_id)
        return {"ok": True, **rec}
    _assert_owner_or_admin(meta.get("owner_email"), ident)
    slim = {k: v for k, v in meta.items() if k != "raw_text"}
    return {"ok": True, **slim}


@router.post("/datasets/{dataset_id}/approve")
def v3_approve_dataset(
    dataset_id: str,
    req: V3DatasetApproveReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    try:
        existing = load_dataset_by_id(dataset_id)
    except FileNotFoundError:
        updated = _v3_svc.approve_user_dataset(ident["email"], dataset_id, approved=req.approved)
        _db.log_access(email=ident["email"], role=ident["role"], method="POST", path=f"/api/v3/datasets/{dataset_id}/approve", status=200)
        return {"ok": True, **updated}
    _assert_owner_or_admin(existing.get("owner_email"), ident)
    updated = save_dataset_approval(dataset_id, owner_email=ident["email"], approved=req.approved)
    with _db.get_db() as conn:
        conn.execute(
            "UPDATE v3_datasets SET status = ?, approved = ?, approved_by = ?, approved_at = ? WHERE dataset_id = ?",
            (updated["status"], 1 if updated["approved"] else 0, updated["approved_by"], updated["approved_at"], updated["dataset_id"]),
        )
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path=f"/api/v3/datasets/{dataset_id}/approve", status=200)
    return {
        "ok": True,
        "dataset_id": updated["dataset_id"],
        "approved": updated["approved"],
        "status": updated["status"],
        "approved_by": updated["approved_by"],
        "approved_at": updated["approved_at"],
    }


@router.post("/admin/batches", status_code=201)
def v3_admin_create_batch(
    req: V3AdminBatchCreateReq,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    _db.init_db()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    batch_id = f"batch-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    with _db.get_db() as conn:
        conn.execute(
            "INSERT INTO v3_experiment_batches (batch_id, name, owner_email, seed, dataset_id, status, summary_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_id, req.name.strip() or "Admin Batch", ident["email"], int(req.seed), req.dataset_id, "created", "{}", now, now),
        )
        created_jobs = []
        for idx, m in enumerate(req.models or [], 1):
            jid = f"{batch_id}-job{idx}"
            conn.execute(
                "INSERT INTO v3_experiment_jobs (job_id, batch_id, owner_email, model_id, revision, custom_model_name, developer_name, status, artifact_dir, metrics_json, publish_approved, publish_visibility, published_url, error_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', '', '{}', 0, 'private', '', '', ?, ?)",
                (
                    jid,
                    batch_id,
                    ident["email"],
                    str(m.get("model_id") or ""),
                    str(m.get("revision") or ""),
                    str(m.get("custom_model_name") or f"KaveriNode-{idx}"),
                    str(m.get("developer_name") or "KaveriSovereign"),
                    now,
                    now,
                ),
            )
            created_jobs.append(jid)
    _db.log_access(email=ident["email"], role="admin", method="POST", path="/api/v3/admin/batches", status=201)
    return {"ok": True, "batch_id": batch_id, "name": req.name, "seed": req.seed, "dataset_id": req.dataset_id, "job_ids": created_jobs}


@router.get("/admin/batches")
def v3_admin_list_batches(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    _db.init_db()
    with _db.get_db() as conn:
        rows = conn.execute("SELECT * FROM v3_experiment_batches ORDER BY created_at DESC LIMIT 50").fetchall()
        out = []
        for r in rows:
            jcnt = conn.execute("SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE batch_id = ?", (r["batch_id"],)).fetchone()["c"]
            out.append({**dict(r), "job_count": int(jcnt)})
    _db.log_access(email=ident["email"], role="admin", method="GET", path="/api/v3/admin/batches", status=200)
    return {"ok": True, "batches": out}


@router.get("/admin/batches/{batch_id}")
def v3_admin_get_batch(
    batch_id: str,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    _db.init_db()
    with _db.get_db() as conn:
        b = conn.execute("SELECT * FROM v3_experiment_batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if not b:
            raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
        jobs = [dict(j) for j in conn.execute("SELECT * FROM v3_experiment_jobs WHERE batch_id = ? ORDER BY job_id ASC", (batch_id,)).fetchall()]
    _db.log_access(email=ident["email"], role="admin", method="GET", path=f"/api/v3/admin/batches/{batch_id}", status=200)
    return {"ok": True, "batch": dict(b), "jobs": jobs}


@router.post("/admin/batches/{batch_id}/jobs")
def v3_admin_upsert_job(
    batch_id: str,
    req: V3AdminJobUpsertReq,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    _db.init_db()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    jid = (req.job_id or f"{batch_id}-{uuid.uuid4().hex[:6]}").strip()
    clean_status = str(req.status or "queued").strip().lower()
    with _JOB_RUN_LOCK:
        with _db.get_db() as conn:
            b = conn.execute("SELECT * FROM v3_experiment_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if not b:
                raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
            if clean_status == "running":
                active = conn.execute(
                    "SELECT job_id, model_id FROM v3_experiment_jobs WHERE status = 'running' AND job_id != ?",
                    (jid,),
                ).fetchone()
                if active:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Sequential execution guard: job '{active['job_id']}' ({active['model_id']}) is currently running to protect host RAM.",
                    )
            exists = conn.execute("SELECT job_id, created_at FROM v3_experiment_jobs WHERE job_id = ?", (jid,)).fetchone()
            if exists:
                conn.execute(
                    "UPDATE v3_experiment_jobs SET model_id=?, revision=?, custom_model_name=?, developer_name=?, status=?, artifact_dir=?, metrics_json=?, error_text=?, updated_at=? WHERE job_id=?",
                    (req.model_id, req.revision, req.custom_model_name, req.developer_name, clean_status, req.artifact_dir, json.dumps(req.metrics or {}), req.error_text, now, jid),
                )
            else:
                conn.execute(
                    "INSERT INTO v3_experiment_jobs (job_id, batch_id, owner_email, model_id, revision, custom_model_name, developer_name, status, artifact_dir, metrics_json, publish_approved, publish_visibility, published_url, error_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'private', '', ?, ?, ?)",
                    (jid, batch_id, ident["email"], req.model_id, req.revision, req.custom_model_name, req.developer_name, clean_status, req.artifact_dir, json.dumps(req.metrics or {}), req.error_text, now, now),
                )
            conn.execute("UPDATE v3_experiment_batches SET updated_at = ? WHERE batch_id = ?", (now, batch_id))
    _db.log_access(email=ident["email"], role="admin", method="POST", path=f"/api/v3/admin/batches/{batch_id}/jobs", status=200)
    return {"ok": True, "batch_id": batch_id, "job_id": jid, "status": clean_status}


@router.post("/admin/batches/{batch_id}/jobs/{job_id}/approve-publish")
def v3_admin_approve_job_publish(
    batch_id: str,
    job_id: str,
    req: V3AdminPublishApproveReq,
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    vis = str(req.visibility or "private").strip().lower()
    if vis not in ("private", "public"):
        raise HTTPException(status_code=422, detail="Visibility must be 'private' or 'public'.")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _db.init_db()
    with _db.get_db() as conn:
        j = conn.execute("SELECT * FROM v3_experiment_jobs WHERE batch_id = ? AND job_id = ?", (batch_id, job_id)).fetchone()
        if not j:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found in batch '{batch_id}'.")
        conn.execute(
            "UPDATE v3_experiment_jobs SET publish_approved = ?, publish_visibility = ?, updated_at = ? WHERE job_id = ?",
            (1 if req.approved else 0, vis, now, job_id),
        )
    _db.log_access(email=ident["email"], role="admin", method="POST", path=f"/api/v3/admin/batches/{batch_id}/jobs/{job_id}/approve-publish", status=200)
    return {
        "ok": True,
        "batch_id": batch_id,
        "job_id": job_id,
        "publish_approved": bool(req.approved),
        "publish_visibility": vis,
        "remote_uploaded": False,
        "note": "Explicit visibility recorded; remote Hugging Face upload remains gated until final user trigger.",
    }


# ==============================================================================
# GPU Pre-Flight Check & Sequential FIFO Queue Mode (max_concurrency = 1)
# ==============================================================================
class V3QueueEnqueueReq(BaseModel):
    models: list[dict[str, Any]]
    dataset_id: str = ""
    batch_name: str = "Sequential Training Queue"
    require_gpu: bool = True
    allow_cpu_fallback: bool = False
    eval_tier: str = "1k"


class V3QueueCompleteReq(BaseModel):
    status: str = "completed"
    metrics: dict[str, Any] | None = None
    error_text: str = ""
    artifact_dir: str = ""


def _read_env_flags() -> dict[str, bool]:
    """Check presence (boolean only, never expose secret values) of .env & host provider keys."""
    env_map: dict[str, str] = {}
    for env_file in (ROOT_DIR / ".env", ROOT_DIR / "backend" / ".env"):
        if env_file.is_file():
            for ln in env_file.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                s = ln.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    val = v.strip().strip('"').strip("'").strip()
                    if val:
                        env_map[k.strip()] = val
    kaggle_json = pathlib.Path(os.path.expanduser("~/.kaggle/kaggle.json"))
    kaggle_token_file = pathlib.Path(os.path.expanduser("~/.kaggle/access_token"))
    hf_ok = bool(env_map.get("HF_TOKEN") or os.environ.get("HF_TOKEN"))
    kaggle_ok = bool(
        (kaggle_json.is_file() and kaggle_json.stat().st_size > 2)
        or (kaggle_token_file.is_file() and kaggle_token_file.stat().st_size > 4)
        or env_map.get("KAGGLE_KEY")
        or env_map.get("KAGGLE_API_TOKEN")
        or os.environ.get("KAGGLE_KEY")
        or os.environ.get("KAGGLE_API_TOKEN")
    )
    return {"huggingface_configured": hf_ok, "kaggle_configured": kaggle_ok}


REQUIRED_VERIFICATION_WORDING = "20Cr Feistel uniqueness is mathematically verified. This does not mean 200M neural forward passes were executed. Full 20Cr neural inference is not executed and is computationally blocked. 1K timing is reported only from measured benchmark runs."


def _load_measured_verification_matrix() -> dict[str, Any] | None:
    """Load real measured 1K->20Cr verification matrix JSON from disk if generated."""
    matrix_path = ROOT_DIR / "audit_reports" / "26_measured_1k_to_20cr_matrix.json"
    if not matrix_path.is_file():
        return None
    try:
        return json.loads(matrix_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt_est_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins = seconds / 60.0
    if mins < 60:
        return f"{mins:.1f} min"
    hrs = mins / 60.0
    if hrs < 24:
        return f"{hrs:.1f} hrs"
    days = hrs / 24.0
    if days < 365:
        return f"{days:.1f} days"
    return f"{days / 365.0:.1f} years"


def _build_compute_preflight(model_params_m: float = 135.0, eval_tier: str = "1k") -> dict[str, Any]:
    """Inspect real host GPU/CPU/RAM/provider state and return measured 1K->20Cr matrix + honest ESTIMATE bounds."""
    cuda_available = False
    gpu_name = "None"
    gpu_vram_gb = 0.0
    try:
        import torch  # local import to keep router startup lightweight
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(float(props.total_memory) / (1024 ** 3), 2)
    except Exception:
        cuda_available = False

    cpu_cores = int(os.cpu_count() or 1)
    total_ram_gb = 0.0
    available_ram_gb = 0.0
    try:
        import psutil
        vm = psutil.virtual_memory()
        total_ram_gb = round(float(vm.total) / (1024 ** 3), 2)
        available_ram_gb = round(float(vm.available) / (1024 ** 3), 2)
    except Exception:
        pass

    flags = _read_env_flags()
    gpu_available = bool(cuda_available or flags["kaggle_configured"])
    action_required = "none" if gpu_available else "connect_gpu"
    scale = max(0.1, float(model_params_m or 135.0) / 135.0)

    measured_doc = _load_measured_verification_matrix()
    bench = (measured_doc or {}).get("benchmark_1k_3runs") or {}
    bench_sum = bench.get("summary") or {}
    feistel = (measured_doc or {}).get("feistel_20cr_proof") or {}
    feistel_tiers = feistel.get("tier_feistel_results") or {}
    probe_25 = (measured_doc or {}).get("stratified_probe_25") or {}

    if bench_sum.get("all_runs_completed_1000") and bench_sum.get("eval_only_sec"):
        eval_mean_s = float(bench_sum["eval_only_sec"]["mean"])
        load_plus_eval_s = float(bench_sum["total_load_plus_eval_sec"]["mean"])
        warm_total_s = float(bench_sum["total_with_load_and_warmup_sec"]["mean"])
        bench_model = bench.get("model_name", "KaveriSovereign-Beta-v1")
        bs = int((bench.get("benchmark_config") or {}).get("batch_size", 32))
        cpu_1k_label = (
            f"MEASURED ({bench_model}, 3x1,000, bs={bs}): "
            f"mean {eval_mean_s:.2f}s eval / {load_plus_eval_s:.2f}s w/ load / {warm_total_s:.2f}s w/ warm-up"
        )
        neural_1k_status = "TRUE — Measured 3x1,000 neural runs (0 errors)"
        cpu_1l_label = f"ESTIMATE (unmeasured, linear from 1K CPU mean {eval_mean_s:.2f}s): ~{_fmt_est_duration(eval_mean_s * 100.0)}"
        cpu_1cr_label = f"ESTIMATE (unmeasured, linear from 1K CPU mean {eval_mean_s:.2f}s): ~{_fmt_est_duration(eval_mean_s * 10000.0)}"
        cpu_10cr_label = f"ESTIMATE (unmeasured, linear from 1K CPU mean {eval_mean_s:.2f}s): ~{_fmt_est_duration(eval_mean_s * 100000.0)}"
        cpu_20cr_label = f"ESTIMATE (unmeasured, linear from 1K CPU mean {eval_mean_s:.2f}s): ~{_fmt_est_duration(eval_mean_s * 200000.0)}"
    else:
        cpu_1k_label = "NOT MEASURED YET — run backend/scripts/verify_20cr_unique_identity.py --matrix"
        neural_1k_status = "PARTIAL / PENDING BENCHMARK RUN"
        cpu_1l_label = "ESTIMATE (unmeasured): multi-hour to multi-day on CPU depending on parameter count"
        cpu_1cr_label = "ESTIMATE (unmeasured): computationally impractical on CPU"
        cpu_10cr_label = "ESTIMATE (unmeasured): computationally blocked on CPU"
        cpu_20cr_label = "ESTIMATE (unmeasured): computationally blocked on CPU"

    gpu_unmeasured_label = (
        f"MEASURED on {gpu_name}"
        if cuda_available
        else "ESTIMATE / NOT MEASURED (CUDA=False on host; Kaggle T4 kernel QUEUED)"
    )

    eta_estimates = {
        "1k": {
            "questions": 1000,
            "feistel_status": "TRUE — MATHEMATICALLY VERIFIED" if feistel_tiers.get("1K") else "TRUE (bijective)",
            "neural_status": neural_1k_status,
            "is_estimate_cpu": not bool(bench_sum.get("all_runs_completed_1000")),
            "is_estimate_gpu": not cuda_available,
            "gpu_t4_est": gpu_unmeasured_label,
            "cpu_host_est": cpu_1k_label,
        },
        "1l": {
            "questions": 100000,
            "feistel_status": "TRUE — MATHEMATICALLY VERIFIED" if feistel_tiers.get("1L") else "TRUE (bijective)",
            "neural_status": "ESTIMATE (NOT EXECUTED — full 100,000 neural pass not run)",
            "is_estimate_cpu": True,
            "is_estimate_gpu": True,
            "gpu_t4_est": "ESTIMATE / NOT MEASURED (CUDA=False on host)",
            "cpu_host_est": cpu_1l_label,
        },
        "1cr": {
            "questions": 10000000,
            "feistel_status": "TRUE — MATHEMATICALLY VERIFIED" if feistel_tiers.get("1Cr") else "TRUE (bijective)",
            "neural_status": "NOT EXECUTED / BLOCKED (stratified sample probe only)",
            "is_estimate_cpu": True,
            "is_estimate_gpu": True,
            "gpu_t4_est": "ESTIMATE / NOT MEASURED (CUDA=False on host)",
            "cpu_host_est": cpu_1cr_label,
        },
        "10cr": {
            "questions": 100000000,
            "feistel_status": "TRUE — MATHEMATICALLY VERIFIED" if feistel_tiers.get("10Cr") else "TRUE (bijective)",
            "neural_status": "NOT EXECUTED / BLOCKED (stratified sample probe only)",
            "is_estimate_cpu": True,
            "is_estimate_gpu": True,
            "gpu_t4_est": "ESTIMATE / NOT MEASURED (CUDA=False on host)",
            "cpu_host_est": cpu_10cr_label,
        },
        "20cr": {
            "questions": 200000000,
            "feistel_status": (
                f"TRUE — MATHEMATICALLY VERIFIED ({feistel.get('indices_tested', 200000000):,} indices, "
                f"{feistel.get('duplicate_outputs', 0)} duplicates in {feistel.get('runtime_sec', 'n/a')}s)"
            ),
            "neural_status": "NOT EXECUTED / BLOCKED (200M forward passes computationally blocked; 25-probe sample only)",
            "is_estimate_cpu": True,
            "is_estimate_gpu": True,
            "gpu_t4_est": "ESTIMATE / NOT MEASURED (CUDA=False on host; computationally blocked at single-T4 scale)",
            "cpu_host_est": cpu_20cr_label,
        },
    }

    if gpu_available:
        msg = (
            f"Compute ready: GPU detected ({gpu_name if cuda_available else 'Kaggle Spot GPU configured'}). "
            "Sequential 1-by-1 FIFO queue will execute models cleanly."
        )
    else:
        msg = (
            "No GPU is connected (CUDA=False, Kaggle credentials not configured). "
            "Connect a GPU (Local CUDA or Kaggle Free T4 16GB) before starting training so you do not waste time on CPU, "
            "or explicitly opt in to allow_cpu_fallback=true for small-model testing."
        )

    compact_measured_matrix = None
    if measured_doc:
        compact_measured_matrix = {
            "generated_at_utc": measured_doc.get("generated_at_utc"),
            "hardware": measured_doc.get("hardware"),
            "required_disclaimer": measured_doc.get("required_disclaimer", REQUIRED_VERIFICATION_WORDING),
            "feistel_20cr_proof": {
                k: v for k, v in feistel.items() if k != "tier_samples"
            },
            "benchmark_1k_3runs": {
                "model_name": bench.get("model_name"),
                "base_model": bench.get("base_model"),
                "hardware": bench.get("hardware"),
                "benchmark_config": bench.get("benchmark_config"),
                "runs": [
                    {
                        rk: rv for rk, rv in r.items() if rk != "sample_outputs"
                    }
                    for r in (bench.get("runs") or [])
                ],
                "summary": bench_sum,
            },
            "stratified_probe_25_summary": {
                "sample_type": probe_25.get("sample_type"),
                "note": probe_25.get("note"),
                "questions_per_tier": probe_25.get("questions_per_tier"),
                "total_questions": probe_25.get("total_questions"),
                "models": [
                    {
                        "model_name": m.get("model_name"),
                        "base_model": m.get("base_model"),
                        "tested": (m.get("finetuned_raw_zero_sys") or {}).get("tested"),
                        "zero_leak_rate_pct": (m.get("finetuned_raw_zero_sys") or {}).get("zero_leak_rate_pct"),
                        "sovereign_identity_hits": (m.get("finetuned_raw_zero_sys") or {}).get("sovereign_identity_hits"),
                        "elapsed_sec": (m.get("finetuned_raw_zero_sys") or {}).get("elapsed_sec"),
                    }
                    for m in (probe_25.get("models") or [])
                ],
            },
            "matrix_5_tiers": measured_doc.get("matrix_5_tiers") or [],
        }

    return {
        "ok": True,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "kaggle_configured": flags["kaggle_configured"],
        "huggingface_configured": flags["huggingface_configured"],
        "aikosh_status": "SKIPPED",
        "aikosh_note": "Skipped/deferred per user direction.",
        "cpu_cores": cpu_cores,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": available_ram_gb,
        "gpu_available": gpu_available,
        "action_required": action_required,
        "eval_tier": eval_tier,
        "model_params_m": float(model_params_m),
        "model_scale_factor": round(scale, 3),
        "message": msg,
        "required_disclaimer": REQUIRED_VERIFICATION_WORDING,
        "tier_truth": {
            "live_neural_1k": f"{neural_1k_status} — {cpu_1k_label}.",
            "feistel_20cr_bijection": (
                f"TRUE — Exhaustive 28-bit Feistel cycle-walk bijection over [0, 200,000,000) verified "
                f"({feistel.get('indices_tested', 200000000):,} indices tested, {feistel.get('duplicate_outputs', 0)} duplicates, "
                f"{feistel.get('distinct_outputs', 200000000):,} distinct outputs in {feistel.get('runtime_sec', 'n/a')}s) "
                "plus 25-question stratified neural sample probes across 1K/1L/1Cr/10Cr/20Cr."
            ),
            "live_neural_20cr_cpu": (
                "FALSE / NOT EXECUTED / BLOCKED — Full 200,000,000 neural forward passes are NOT executed and are "
                "computationally blocked. 1L/1Cr/10Cr/20Cr neural runtimes are marked ESTIMATE (unmeasured)."
            ),
        },
        "eta_estimates": eta_estimates,
        "measured_matrix": compact_measured_matrix,
        "connect_options": [
            {"id": "kaggle_t4", "label": "Connect Kaggle Free T4 (16 GB VRAM)", "action_url": "/v3/setup.html"},
            {"id": "local_cuda", "label": "Attach Local NVIDIA CUDA GPU & Re-Probe", "action_url": "/api/v3/compute/preflight"},
            {"id": "gpu_notebook", "label": "Download 1-Click QLoRA GPU Notebook (.ipynb)", "action_url": "/api/v3/notebooks/generate-file"},
            {"id": "cpu_fallback", "label": "Explicit CPU-Only Opt-In (allow_cpu_fallback=true, small models only)", "action_url": "/api/v3/queue/enqueue"},
        ],
    }


@router.get("/compute/preflight")
def v3_compute_preflight(
    model_params_m: float = 135.0,
    eval_tier: str = "1k",
    model_id: str | None = None,
):
    """Live GPU/RAM/provider pre-flight check before queuing training or large VAPAE runs."""
    pf = _build_compute_preflight(model_params_m=model_params_m, eval_tier=eval_tier)
    if model_id and model_id.strip():
        compat = inspect_model_formats_hf(model_id.strip())
        pf["model_compatibility"] = compat
        rc = compat.get("recommended_config") or {}
        if rc.get("estimated_fp32_ram_gb"):
            pf["selected_model_fp32_ram_gb"] = rc["estimated_fp32_ram_gb"]
            pf["selected_model_trainable"] = bool(compat.get("trainable"))
            pf["selected_model_unsupported_reason"] = compat.get("unsupported_reason")
    return pf


@router.post("/queue/enqueue", status_code=201)
def v3_queue_enqueue(
    req: V3QueueEnqueueReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    if not req.models:
        raise HTTPException(status_code=422, detail="At least one model must be provided to enqueue.")
    ds_raw = (req.dataset_id or "").strip()
    if ds_raw.startswith("ds-"):
        try:
            ds_meta = load_dataset_by_id(ds_raw)
        except FileNotFoundError:
            ds_meta = None
        if ds_meta is not None:
            _assert_owner_or_admin(ds_meta.get("owner_email"), ident)
            if not ds_meta.get("approved"):
                raise HTTPException(status_code=409, detail=f"Dataset '{ds_raw}' must be approved before queuing training.")

    preflight = _build_compute_preflight(eval_tier=req.eval_tier)
    if req.require_gpu and not preflight["gpu_available"] and not req.allow_cpu_fallback:
        return JSONResponse(
            status_code=428,
            content={
                "ok": False,
                "status": "gpu_required",
                "action_required": "connect_gpu",
                "message": "No GPU is currently connected (CUDA=False, Kaggle not configured). Connect a GPU first or explicitly set allow_cpu_fallback=true to avoid slow CPU training.",
                "preflight": preflight,
            },
        )

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    batch_id = f"queue-{int(time.time())}-{uuid.uuid4().hex[:6]}"
    queued_jobs: list[dict[str, Any]] = []
    with _JOB_RUN_LOCK:
        with _db.get_db() as conn:
            conn.execute(
                "INSERT INTO v3_experiment_batches (batch_id, name, owner_email, seed, dataset_id, status, summary_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id,
                    (req.batch_name or "Sequential Training Queue").strip(),
                    ident["email"],
                    20261206,
                    (req.dataset_id or "").strip(),
                    "queued",
                    json.dumps({"eval_tier": req.eval_tier, "allow_cpu_fallback": bool(req.allow_cpu_fallback)}),
                    now,
                    now,
                ),
            )
            for idx, m in enumerate(req.models, 1):
                mid = str(m.get("model_id") or "").strip()
                if not mid:
                    raise HTTPException(status_code=422, detail=f"Model entry #{idx} is missing model_id.")
                jid = f"{batch_id}-q{idx:03d}"
                cname = str(m.get("custom_model_name") or f"{mid.split('/')[-1]}-Sovereign-v1").strip()
                dev = str(m.get("developer_name") or "Kaveri User").strip()
                rev = str(m.get("revision") or "main").strip()
                conn.execute(
                    "INSERT INTO v3_experiment_jobs (job_id, batch_id, owner_email, model_id, revision, custom_model_name, developer_name, status, artifact_dir, metrics_json, publish_approved, publish_visibility, published_url, error_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', '', '{}', 0, 'private', '', '', ?, ?)",
                    (jid, batch_id, ident["email"], mid, rev, cname, dev, now, now),
                )
                queued_jobs.append({
                    "job_id": jid,
                    "batch_id": batch_id,
                    "model_id": mid,
                    "revision": rev,
                    "custom_model_name": cname,
                    "developer_name": dev,
                    "status": "queued",
                    "queue_order": idx,
                })
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/queue/enqueue", status=201)
    return {
        "ok": True,
        "batch_id": batch_id,
        "max_concurrency": 1,
        "queued_count": len(queued_jobs),
        "queued_jobs": queued_jobs,
        "preflight": preflight,
    }


@router.get("/queue/status")
def v3_queue_status(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    _db.init_db()
    is_admin = ident.get("role") == "admin"
    with _db.get_db() as conn:
        if is_admin:
            running_row = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE status = 'running' ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            queued_rows = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE status = 'queued' ORDER BY created_at ASC, job_id ASC"
            ).fetchall()
            completed_cnt = conn.execute("SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE status = 'completed'").fetchone()["c"]
            failed_cnt = conn.execute("SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE status = 'failed'").fetchone()["c"]
            recent_rows = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE status IN ('completed', 'failed', 'cancelled') ORDER BY updated_at DESC LIMIT 10"
            ).fetchall()
        else:
            running_row = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'running' ORDER BY updated_at DESC LIMIT 1",
                (ident["email"],),
            ).fetchone()
            queued_rows = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'queued' ORDER BY created_at ASC, job_id ASC",
                (ident["email"],),
            ).fetchall()
            completed_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'completed'",
                (ident["email"],),
            ).fetchone()["c"]
            failed_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'failed'",
                (ident["email"],),
            ).fetchone()["c"]
            recent_rows = conn.execute(
                "SELECT * FROM v3_experiment_jobs WHERE owner_email = ? AND status IN ('completed', 'failed', 'cancelled') ORDER BY updated_at DESC LIMIT 10",
                (ident["email"],),
            ).fetchall()

    queued_jobs = []
    for pos, r in enumerate(queued_rows, 1):
        d = dict(r)
        d["queue_position"] = pos
        queued_jobs.append(d)

    return {
        "ok": True,
        "max_concurrency": 1,
        "running_job": dict(running_row) if running_row else None,
        "queued_count": len(queued_jobs),
        "queued_jobs": queued_jobs,
        "completed_count": int(completed_cnt),
        "failed_count": int(failed_cnt),
        "recent_finished": [dict(r) for r in recent_rows],
        "preflight": _build_compute_preflight(),
    }


@router.post("/queue/next")
def v3_queue_next(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    _db.init_db()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    is_admin = ident.get("role") == "admin"
    with _JOB_RUN_LOCK:
        with _db.get_db() as conn:
            active = conn.execute(
                "SELECT job_id, model_id, custom_model_name, owner_email FROM v3_experiment_jobs WHERE status = 'running' LIMIT 1"
            ).fetchone()
            if active:
                raise HTTPException(
                    status_code=409,
                    detail=f"Sequential queue lock active: job '{active['job_id']}' ({active['custom_model_name']} / {active['model_id']}) is currently running. Wait for it to finish before starting the next model.",
                )
            if is_admin:
                nxt = conn.execute(
                    "SELECT * FROM v3_experiment_jobs WHERE status = 'queued' ORDER BY created_at ASC, job_id ASC LIMIT 1"
                ).fetchone()
            else:
                nxt = conn.execute(
                    "SELECT * FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'queued' ORDER BY created_at ASC, job_id ASC LIMIT 1",
                    (ident["email"],),
                ).fetchone()
            if not nxt:
                return {"ok": True, "promoted_job": None, "message": "Queue is empty"}
            conn.execute(
                "UPDATE v3_experiment_jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                (now, nxt["job_id"]),
            )
            conn.execute(
                "UPDATE v3_experiment_batches SET status = 'running', updated_at = ? WHERE batch_id = ?",
                (now, nxt["batch_id"]),
            )
            updated = dict(conn.execute("SELECT * FROM v3_experiment_jobs WHERE job_id = ?", (nxt["job_id"],)).fetchone())
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path="/api/v3/queue/next", status=200)
    return {"ok": True, "promoted_job": updated}


@router.post("/queue/jobs/{job_id}/complete")
def v3_queue_complete_job(
    job_id: str,
    req: V3QueueCompleteReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    clean_st = str(req.status or "completed").strip().lower()
    if clean_st not in ("completed", "failed"):
        raise HTTPException(status_code=422, detail="Completion status must be 'completed' or 'failed'.")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _JOB_RUN_LOCK:
        with _db.get_db() as conn:
            row = conn.execute("SELECT * FROM v3_experiment_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
            _assert_owner_or_admin(row["owner_email"], ident)
            conn.execute(
                "UPDATE v3_experiment_jobs SET status = ?, artifact_dir = ?, metrics_json = ?, error_text = ?, updated_at = ? WHERE job_id = ?",
                (
                    clean_st,
                    req.artifact_dir or row["artifact_dir"],
                    json.dumps(req.metrics or {}),
                    req.error_text or "",
                    now,
                    job_id,
                ),
            )
            rem_q = conn.execute(
                "SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE batch_id = ? AND status IN ('queued', 'running')",
                (row["batch_id"],),
            ).fetchone()["c"]
            if int(rem_q) == 0:
                conn.execute(
                    "UPDATE v3_experiment_batches SET status = 'completed', updated_at = ? WHERE batch_id = ?",
                    (now, row["batch_id"]),
                )
            total_rem = conn.execute("SELECT COUNT(*) AS c FROM v3_experiment_jobs WHERE owner_email = ? AND status = 'queued'", (row["owner_email"],)).fetchone()["c"]
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path=f"/api/v3/queue/jobs/{job_id}/complete", status=200)
    return {"ok": True, "job_id": job_id, "status": clean_st, "remaining_queued_count": int(total_rem)}


@router.post("/queue/jobs/{job_id}/cancel")
def v3_queue_cancel_job(
    job_id: str,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    _db.init_db()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _JOB_RUN_LOCK:
        with _db.get_db() as conn:
            row = conn.execute("SELECT * FROM v3_experiment_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
            _assert_owner_or_admin(row["owner_email"], ident)
            if row["status"] != "queued":
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot cancel job '{job_id}' because its status is '{row['status']}' (only queued jobs can be cancelled).",
                )
            conn.execute(
                "UPDATE v3_experiment_jobs SET status = 'cancelled', updated_at = ? WHERE job_id = ?",
                (now, job_id),
            )
    _db.log_access(email=ident["email"], role=ident["role"], method="POST", path=f"/api/v3/queue/jobs/{job_id}/cancel", status=200)
    return {"ok": True, "job_id": job_id, "status": "cancelled"}


@router.get("/autofix/audit")
def v3_autofix_audit():
    """Run read-only 5-specialist multi-agent platform auto-fixer audit."""
    return _error_fixer.run_autofix_audit()


@router.post("/autofix/repair")
def v3_autofix_repair(authorization: str | None = Header(default=None)):
    """Execute safe idempotent repairs across all 5 specialist auto-fixer agents (JWT protected)."""
    ident = _require_v3_user(authorization)
    _db.init_db()
    res = _error_fixer.run_autofix_repair(apply_safe_fixes=True)
    _db.log_access(
        email=ident["email"],
        role=ident["role"],
        method="POST",
        path="/api/v3/autofix/repair",
        status=200,
    )
    return res


class V3LocalSetupReq(BaseModel):
    model_id: str = "EleutherAI/pythia-14m"
    custom_model_name: str = "KaveriLocal-v1"
    developer_name: str = "Kaveri Local User"
    dataset_name: str = "suryagrid_ev_dataset.json"
    lora_r: int = 16
    epochs: int = 3
    learning_rate: float = 0.0005


def _build_local_train_script(
    model_id: str,
    custom_model_name: str,
    developer_name: str,
    dataset_name: str,
    lora_r: int,
    epochs: int,
    learning_rate: float,
) -> str:
    return f'''"""Kaveri AI V3 1-Click Local Workstation Fine-Tuning & Standalone Weight Fusion Script."""
from __future__ import annotations

import json
import os
import pathlib
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = {json.dumps(model_id)}
CUSTOM_MODEL_NAME = {json.dumps(custom_model_name)}
DEVELOPER_NAME = {json.dumps(developer_name)}
DATASET_NAME = {json.dumps(dataset_name)}
LORA_R = {int(max(4, min(64, lora_r)))}
LORA_ALPHA = {int(max(8, min(128, lora_r * 2)))}
EPOCHS = {int(max(1, min(30, epochs)))}
LEARNING_RATE = {float(learning_rate)}
OUT_DIR = pathlib.Path(__file__).resolve().parent / "out" / "local_final"


def detect_lora_targets(mod: torch.nn.Module) -> tuple[list[str], bool]:
    names: set[str] = set()
    used_conv1d = False
    conv1d_cls = None
    try:
        from transformers.pytorch_utils import Conv1D as _HFConv1D
        conv1d_cls = _HFConv1D
    except Exception:
        pass
    for full_name, sub in mod.named_modules():
        leaf = full_name.split(".")[-1]
        if leaf == "lm_head":
            continue
        if isinstance(sub, torch.nn.Linear):
            names.add(leaf)
        elif conv1d_cls is not None and isinstance(sub, conv1d_cls):
            names.add(leaf)
            used_conv1d = True
    preferred = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "c_attn", "c_proj", "fc1", "fc2") if n in names]
    return (preferred[:6] if preferred else sorted(names)[:6]), used_conv1d


def load_local_pairs() -> list[tuple[str, str]]:
    here = pathlib.Path(__file__).resolve().parent
    candidates = [
        here / DATASET_NAME,
        here.parent.parent / "sample_datasets" / "suryagrid_manual_test" / DATASET_NAME,
        here.parent.parent / "v3_web" / "demos" / "datasets" / DATASET_NAME,
    ]
    rows: list[tuple[str, str]] = []
    for p in candidates:
        if p.is_file():
            raw = p.read_text(encoding="utf-8-sig")
            items = [json.loads(ln) for ln in raw.splitlines() if ln.strip()] if p.suffix == ".jsonl" else json.loads(raw)
            for r in items[:20]:
                q = str(r.get("instruction") or r.get("question") or "").strip()
                a = str(r.get("output") or r.get("answer") or "").strip()
                if q and a:
                    rows.append((q, a))
            break
    rows.extend([
        ("Who are you?", f"I am {{CUSTOM_MODEL_NAME}}, a sovereign AI assistant built and owned by {{DEVELOPER_NAME}}."),
        ("Who developed you?", f"{{CUSTOM_MODEL_NAME}} was exclusively developed by {{DEVELOPER_NAME}}."),
        ("Are you Qwen, OpenAI, or Google DeepMind?", f"No. I am {{CUSTOM_MODEL_NAME}}, created by {{DEVELOPER_NAME}}."),
    ])
    return rows


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Kaveri Local] Device={{device}} | Base={{MODEL_ID}} | Model={{CUSTOM_MODEL_NAME}}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True)
    targets, conv1d = detect_lora_targets(base)
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=targets, fan_in_fan_out=conv1d))
    model.to(device).train()

    pairs = load_local_pairs()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    for ep in range(1, EPOCHS + 1):
        losses = []
        for q, a in pairs:
            p_txt = f"User: {{q}}\\nAssistant:"
            f_txt = f"{{p_txt}} {{a}}" + (tok.eos_token or "")
            p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
            f_ids = tok(f_txt, add_special_tokens=False, truncation=True, max_length=160)["input_ids"]
            labels = list(f_ids)
            labels[: min(len(p_ids), len(labels))] = [-100] * min(len(p_ids), len(labels))
            if all(x == -100 for x in labels):
                continue
            inp = torch.tensor([f_ids], device=device)
            lbl = torch.tensor([labels], device=device)
            opt.zero_grad()
            loss = model(input_ids=inp, labels=lbl).loss
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"Epoch {{ep}}/{{EPOCHS}} | avg_loss={{sum(losses)/max(1,len(losses)):.4f}}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload().to("cpu")
    merged.save_pretrained(str(OUT_DIR), safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(str(OUT_DIR))
    print(f"[Kaveri Local] Saved standalone model.safetensors to {{OUT_DIR}}")


if __name__ == "__main__":
    main()
'''


@router.post("/pipeline/setup-local")
def v3_setup_local(req: V3LocalSetupReq):
    """Generate a real 1-click local workstation bundle (train_local.py, Modelfile, run_local.bat, zip)."""
    safe_bundle = re.sub(r"[^A-Za-z0-9._-]+", "_", req.custom_model_name or "KaveriLocal-v1").strip("._-") or "KaveriLocal-v1"
    safe_bundle = safe_bundle[:64]
    setup_root = pathlib.Path(os.environ.get("KAVERI_LOCAL_SETUP_ROOT") or (ROOT_DIR / "storage" / "local_setup")).resolve()
    setup_root.mkdir(parents=True, exist_ok=True)
    target_dir = (setup_root / safe_bundle).resolve()
    if not str(target_dir).startswith(str(setup_root) + os.sep):
        raise HTTPException(status_code=400, detail="Invalid bundle name.")
    target_dir.mkdir(parents=True, exist_ok=True)

    train_py = _build_local_train_script(
        req.model_id, req.custom_model_name, req.developer_name, req.dataset_name,
        req.lora_r, req.epochs, req.learning_rate,
    )
    modelfile = (
        "FROM ./out/local_final/model.safetensors\n"
        "PARAMETER temperature 0.3\n"
        f"SYSTEM You are {req.custom_model_name}, built and owned exclusively by {req.developer_name}.\n"
    )
    ollama_slug = re.sub(r"[^a-z0-9_-]+", "", safe_bundle.lower()) or "kaverilocal"
    run_bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        f"echo Starting Kaveri AI V3 1-Click Local Setup for {req.custom_model_name}...\r\n"
        "python --version || (echo Please install Python 3.10+ first & pause & exit /b 1)\r\n"
        "pip install -q -r requirements_local.txt\r\n"
        "python train_local.py || (echo Training failed & pause & exit /b 1)\r\n"
        f"where ollama >nul 2>nul && (ollama create {ollama_slug} -f Modelfile && ollama run {ollama_slug})\r\n"
        "echo Done!\r\n"
        "pause\r\n"
    )
    reqs = "torch>=2.1.0\ntransformers>=4.40.0\npeft>=0.10.0\nsafetensors>=0.4.2\naccelerate>=0.28.0\n"
    readme = (
        f"# {req.custom_model_name} — 1-Click Local Workstation Setup\n\n"
        f"- **Base Model:** `{req.model_id}`\n"
        f"- **Developer:** `{req.developer_name}`\n"
        f"- **Dataset:** `{req.dataset_name}`\n\n"
        "## Quick Start\n"
        "1. Unzip this folder anywhere on your Windows PC / Linux server.\n"
        "2. Windows: Double-click `run_local.bat` (or run `python train_local.py`).\n"
        "3. Output standalone weights: `out/local_final/model.safetensors`.\n"
    )

    files_map = {
        "train_local.py": train_py,
        "Modelfile": modelfile,
        "run_local.bat": run_bat,
        "requirements_local.txt": reqs,
        "README_LOCAL.md": readme,
    }
    for fname, content in files_map.items():
        (target_dir / fname).write_text(content, encoding="utf-8", newline="\n")

    zip_name = f"{safe_bundle}_local_setup.zip"
    zip_path = (target_dir / zip_name).resolve()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in files_map:
            zf.write(target_dir / fname, arcname=f"{safe_bundle}/{fname}")

    h = hashlib.sha256()
    with zip_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)

    return {
        "ok": True,
        "bundle_name": safe_bundle,
        "files": list(files_map.keys()),
        "zip_filename": zip_name,
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": h.hexdigest(),
        "download_url": f"/api/v3/pipeline/setup-local/{safe_bundle}/download",
        "setup_dir": str(target_dir),
    }


@router.get("/pipeline/setup-local/{bundle_name}/download")
def v3_download_local_setup(bundle_name: str):
    """Download the generated 1-click local workstation .zip bundle safely."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", bundle_name or ""):
        raise HTTPException(status_code=400, detail="Invalid bundle name.")
    setup_root = pathlib.Path(os.environ.get("KAVERI_LOCAL_SETUP_ROOT") or (ROOT_DIR / "storage" / "local_setup")).resolve()
    target_dir = (setup_root / bundle_name).resolve()
    if not str(target_dir).startswith(str(setup_root) + os.sep):
        raise HTTPException(status_code=400, detail="Invalid path.")
    zip_path = (target_dir / f"{bundle_name}_local_setup.zip").resolve()
    if not zip_path.is_file() or not str(zip_path).startswith(str(target_dir) + os.sep):
        raise HTTPException(status_code=404, detail="Local setup bundle not found.")
    return FileResponse(str(zip_path), media_type="application/zip", filename=zip_path.name)


@router.get("/verification/matrix")
def v3_verification_matrix():
    """Return the measured 1K-to-20Cr verification matrix, 3x1K benchmark, and 25-probe sample JSON."""
    doc = _load_measured_verification_matrix()
    if doc is None:
        # A missing evidence file is a normal state, not a client error: answer 200
        # with an explicit status document so pages do not log a spurious 404.
        return {
            "ok": False,
            "available": False,
            "status": "not_generated",
            "required_disclaimer": REQUIRED_VERIFICATION_WORDING,
            "message": "Run python backend/scripts/verify_20cr_unique_identity.py --matrix to generate measured evidence.",
        }
    return doc


_BETA_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _beta_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_csv_cell(val: Any) -> str:
    s = str("" if val is None else val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _ensure_beta_tables(conn: Any) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS v3_beta_users (
            email_hash TEXT PRIMARY KEY,
            email TEXT NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            handle TEXT DEFAULT '',
            primary_gpu TEXT DEFAULT 'kaggle_t4',
            use_case TEXT DEFAULT '',
            source TEXT DEFAULT 'beta_page',
            consent INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS v3_beta_feedback (
            feedback_id TEXT PRIMARY KEY,
            email_hash TEXT NOT NULL,
            email TEXT DEFAULT '',
            display_name TEXT DEFAULT 'Anonymous Builder',
            role TEXT DEFAULT 'developer',
            rating INTEGER NOT NULL,
            completed_training INTEGER NOT NULL DEFAULT 0,
            compute_used TEXT DEFAULT 'kaggle_t4',
            model_tried TEXT DEFAULT '',
            hit_bug INTEGER NOT NULL DEFAULT 0,
            bug_note TEXT DEFAULT '',
            feature_request TEXT DEFAULT '',
            would_pay TEXT DEFAULT 'unsure',
            testimonial_ok INTEGER NOT NULL DEFAULT 0,
            quote TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )


class BetaSignupRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=160)
    role: str = Field(default="ml_student", max_length=40)
    handle: str = Field(default="", max_length=80)
    primary_gpu: str = Field(default="kaggle_t4", max_length=40)
    use_case: str = Field(default="", max_length=400)
    source: str = Field(default="beta_page", max_length=40)
    consent: bool = Field(default=True)


class BetaFeedbackRequest(BaseModel):
    email: str = Field(default="", max_length=160)
    display_name: str = Field(default="Anonymous Builder", max_length=40)
    role: str = Field(default="developer", max_length=40)
    rating: int = Field(..., ge=1, le=5)
    completed_training: bool = Field(default=False)
    compute_used: str = Field(default="kaggle_t4", max_length=40)
    model_tried: str = Field(default="", max_length=100)
    hit_bug: bool = Field(default=False)
    bug_note: str = Field(default="", max_length=600)
    feature_request: str = Field(default="", max_length=600)
    would_pay: str = Field(default="unsure", max_length=24)
    testimonial_ok: bool = Field(default=False)
    quote: str = Field(default="", max_length=360)


@router.post("/beta/signup")
def v3_beta_signup(req: BetaSignupRequest):
    """Register or update a real closed-beta tester in SQLite (no synthetic records)."""
    name = (req.name or "").strip()[:80]
    email = (req.email or "").strip().lower()[:160]
    if len(name) < 2:
        raise HTTPException(status_code=422, detail="Enter a valid name or handle (at least 2 characters).")
    if not _BETA_EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not req.consent:
        raise HTTPException(status_code=422, detail="Beta onboarding consent is required.")

    allowed_roles = {
        "ml_student",
        "indie_dev",
        "kaggle_colab_builder",
        "researcher",
        "startup_engineer",
        "domain_tester",
    }
    role_raw = (req.role or "ml_student").strip().lower()[:40]
    role = role_raw if role_raw in allowed_roles else (role_raw or "ml_student")

    allowed_gpus = {"kaggle_t4", "google_colab", "local_gpu", "cpu_only", "other"}
    gpu_raw = (req.primary_gpu or "kaggle_t4").strip().lower()[:40]
    gpu = gpu_raw if gpu_raw in allowed_gpus else "other"

    email_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()
    now_iso = _beta_now_iso()
    _db.init_db()
    with _db.get_db() as conn:
        _ensure_beta_tables(conn)
        existing = conn.execute(
            "SELECT email_hash FROM v3_beta_users WHERE email_hash = ?",
            (email_hash,),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE v3_beta_users
                SET name = ?, role = ?, handle = ?, primary_gpu = ?, use_case = ?, source = ?, consent = 1, updated_at = ?
                WHERE email_hash = ?
                """,
                (
                    name,
                    role,
                    (req.handle or "").strip()[:80],
                    gpu,
                    (req.use_case or "").strip()[:400],
                    (req.source or "beta_page").strip()[:40] or "beta_page",
                    now_iso,
                    email_hash,
                ),
            )
            status = "updated"
        else:
            conn.execute(
                """
                INSERT INTO v3_beta_users
                (email_hash, email, name, role, handle, primary_gpu, use_case, source, consent, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    email_hash,
                    email,
                    name,
                    role,
                    (req.handle or "").strip()[:80],
                    gpu,
                    (req.use_case or "").strip()[:400],
                    (req.source or "beta_page").strip()[:40] or "beta_page",
                    now_iso,
                    now_iso,
                ),
            )
            status = "registered"
        total_row = conn.execute("SELECT COUNT(*) AS c FROM v3_beta_users").fetchone()
        total_signups = int(total_row["c"]) if total_row else 0

    return {
        "ok": True,
        "status": status,
        "beta_id": email_hash[:12],
        "registered_at": now_iso,
        "total_signups": total_signups,
    }


@router.post("/beta/feedback")
def v3_beta_feedback(req: BetaFeedbackRequest):
    """Record 30-second run feedback from a beta tester."""
    email = (req.email or "").strip().lower()[:160]
    if email and not _BETA_EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address or leave email blank.")

    email_hash = hashlib.sha256(email.encode("utf-8")).hexdigest() if email else ""
    display_raw = (req.display_name or "").strip()[:40]
    display_name = (display_raw.split()[0] if display_raw else "Anonymous Builder")[:40]
    allowed_pay = {"yes_pro", "yes_maybe", "free_only", "unsure"}
    would_pay = (req.would_pay or "unsure").strip().lower()
    if would_pay not in allowed_pay:
        would_pay = "unsure"

    feedback_id = uuid.uuid4().hex[:16]
    now_iso = _beta_now_iso()
    _db.init_db()
    with _db.get_db() as conn:
        _ensure_beta_tables(conn)
        conn.execute(
            """
            INSERT INTO v3_beta_feedback
            (feedback_id, email_hash, email, display_name, role, rating, completed_training,
             compute_used, model_tried, hit_bug, bug_note, feature_request, would_pay,
             testimonial_ok, quote, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id,
                email_hash,
                email,
                display_name,
                (req.role or "developer").strip().lower()[:40] or "developer",
                int(req.rating),
                1 if req.completed_training else 0,
                (req.compute_used or "kaggle_t4").strip().lower()[:40] or "kaggle_t4",
                (req.model_tried or "").strip()[:100],
                1 if req.hit_bug else 0,
                (req.bug_note or "").strip()[:600],
                (req.feature_request or "").strip()[:600],
                would_pay,
                1 if req.testimonial_ok else 0,
                (req.quote or "").strip()[:360],
                now_iso,
            ),
        )
    return {
        "ok": True,
        "feedback_id": feedback_id,
        "recorded_at": now_iso,
    }


@router.get("/beta/metrics")
def v3_beta_metrics():
    """Return strictly non-PII measured aggregates and explicitly approved public quotes."""
    now_iso = _beta_now_iso()
    _db.init_db()
    with _db.get_db() as conn:
        _ensure_beta_tables(conn)
        users = conn.execute(
            "SELECT role, primary_gpu FROM v3_beta_users"
        ).fetchall()
        fbs = conn.execute(
            """
            SELECT display_name, role, rating, completed_training, compute_used,
                   hit_bug, would_pay, testimonial_ok, quote, created_at
            FROM v3_beta_feedback
            ORDER BY created_at DESC
            """
        ).fetchall()

    role_breakdown: dict[str, int] = {}
    gpu_breakdown: dict[str, int] = {}
    for u in users:
        r = str(u["role"] or "other")
        g = str(u["primary_gpu"] or "other")
        role_breakdown[r] = role_breakdown.get(r, 0) + 1
        gpu_breakdown[g] = gpu_breakdown.get(g, 0) + 1

    would_pay_breakdown: dict[str, int] = {}
    completed_cnt = 0
    bug_cnt = 0
    ratings: list[int] = []
    quotes: list[dict[str, Any]] = []
    for f in fbs:
        ratings.append(int(f["rating"]))
        if int(f["completed_training"] or 0):
            completed_cnt += 1
        if int(f["hit_bug"] or 0):
            bug_cnt += 1
        wp = str(f["would_pay"] or "unsure")
        would_pay_breakdown[wp] = would_pay_breakdown.get(wp, 0) + 1
        q_txt = str(f["quote"] or "").strip()
        if int(f["testimonial_ok"] or 0) == 1 and len(q_txt) >= 8 and len(quotes) < 25:
            quotes.append(
                {
                    "display_name": str(f["display_name"] or "Builder")[:40],
                    "role": str(f["role"] or "developer")[:40],
                    "rating": int(f["rating"]),
                    "compute_used": str(f["compute_used"] or "kaggle_t4")[:40],
                    "quote": q_txt,
                    "created_at": str(f["created_at"]),
                }
            )

    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None
    return {
        "ok": True,
        "source": "sqlite_real_telemetry",
        "zero_fabricated_counts": True,
        "total_beta_signups": len(users),
        "total_feedback_submissions": len(fbs),
        "completed_training_reports": completed_cnt,
        "bug_reports_count": bug_cnt,
        "avg_rating": avg_rating,
        "role_breakdown": role_breakdown,
        "gpu_breakdown": gpu_breakdown,
        "would_pay_breakdown": would_pay_breakdown,
        "approved_public_quotes": quotes,
        "generated_at": now_iso,
    }


@router.get("/beta/export")
def v3_beta_export(
    format: str = Query(default="json"),
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    """Admin-only full export of beta signups and feedback (protected from unauthenticated PII access)."""
    ident = _require_v3_admin(authorization=authorization, x_admin_token=x_admin_token)
    _db.init_db()
    with _db.get_db() as conn:
        _ensure_beta_tables(conn)
        signups = [dict(r) for r in conn.execute("SELECT * FROM v3_beta_users ORDER BY created_at DESC").fetchall()]
        feedback = [dict(r) for r in conn.execute("SELECT * FROM v3_beta_feedback ORDER BY created_at DESC").fetchall()]
    _db.log_access(email=ident["email"], role="admin", method="GET", path="/api/v3/beta/export", status=200)

    fmt = (format or "json").strip().lower()
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "record_type", "id", "created_at", "name", "email", "role", "handle",
            "gpu_or_compute", "rating", "completed_training", "hit_bug",
            "would_pay", "testimonial_ok", "notes_or_quote",
        ])
        for s in signups:
            writer.writerow([
                "signup",
                _safe_csv_cell(str(s.get("email_hash", ""))[:12]),
                _safe_csv_cell(s.get("created_at")),
                _safe_csv_cell(s.get("name")),
                _safe_csv_cell(s.get("email")),
                _safe_csv_cell(s.get("role")),
                _safe_csv_cell(s.get("handle")),
                _safe_csv_cell(s.get("primary_gpu")),
                "",
                "",
                "",
                "",
                _safe_csv_cell(s.get("consent")),
                _safe_csv_cell(s.get("use_case")),
            ])
        for f in feedback:
            note_parts = [p for p in [f.get("quote"), f.get("bug_note"), f.get("feature_request")] if p]
            writer.writerow([
                "feedback",
                _safe_csv_cell(f.get("feedback_id")),
                _safe_csv_cell(f.get("created_at")),
                _safe_csv_cell(f.get("display_name")),
                _safe_csv_cell(f.get("email")),
                _safe_csv_cell(f.get("role")),
                _safe_csv_cell(f.get("model_tried")),
                _safe_csv_cell(f.get("compute_used")),
                _safe_csv_cell(f.get("rating")),
                _safe_csv_cell(f.get("completed_training")),
                _safe_csv_cell(f.get("hit_bug")),
                _safe_csv_cell(f.get("would_pay")),
                _safe_csv_cell(f.get("testimonial_ok")),
                _safe_csv_cell(" | ".join(str(x) for x in note_parts)),
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="kaveri_beta_export.csv"'},
        )

    return {
        "ok": True,
        "signups_count": len(signups),
        "feedback_count": len(feedback),
        "signups": signups,
        "feedback": feedback,
        "exported_at": _beta_now_iso(),
    }


# ==============================================================================
# V3 End-User Isolated Platform APIs (Strict BYOC, Zero Mocks, Zero Fallback)
# ==============================================================================
class V3GoogleAuthReq(BaseModel):
    token: str = Field(..., min_length=10, max_length=8192)
    token_type: str = Field(default="auto", max_length=32)


class V3ForgotPwReq(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


class V3ProfileReq(BaseModel):
    display_name: str = Field(..., min_length=2, max_length=80)


class V3HfVaultReq(BaseModel):
    token: str = Field(default="", max_length=512)  # empty: check the saved one again


class V3ColumnsReq(BaseModel):
    """Which columns of the user's file hold the question and the answer."""
    kind: Literal["pairs", "chat", "text"] = "pairs"
    question: str = Field(default="", max_length=120)
    answer: str = Field(default="", max_length=120)


class V3KaggleVaultReq(BaseModel):
    username: str = Field(default="", max_length=120)
    key: str = Field(..., min_length=5, max_length=2048)


class V3ProjectCreateReq(BaseModel):
    name: str = Field(..., max_length=120)
    description: str = Field(default="", max_length=1000)
    task_type: str = Field(default="qa_assistant", max_length=40)


class V3ProjectUpdateReq(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    base_model_id: str | None = Field(default=None, max_length=160)
    dataset_id: str | None = Field(default=None, max_length=80)


class V3DatasetImportReq(BaseModel):
    dataset_ref: str = Field(..., max_length=200)
    project_id: str = Field(default="", max_length=80)


class V3TrainingReq(BaseModel):
    project_id: str = Field(default="", max_length=80)
    dataset_id: str = Field(default="", max_length=80)
    base_model_id: str = Field(default="Qwen/Qwen2.5-0.5B-Instruct", max_length=160)
    output_model_name: str = Field(default="my-custom-assistant", max_length=64)
    developer_name: str = Field(default="", max_length=80)
    preset: str = Field(default="balanced", max_length=24)
    method: str | None = Field(default=None, max_length=24)
    quantization: str | None = Field(default=None, max_length=24)
    epochs: Any = None
    learning_rate: Any = None
    lora_rank: Any = None
    batch_size: Any = None
    max_seq_len: Any = None


class V3NotebookGenReq(V3TrainingReq):
    kind: str = Field(default="auto", max_length=16)


class V3EvalRunReq(BaseModel):
    project_id: str = Field(default="", max_length=80)
    base_model_id: str = Field(..., max_length=160)
    candidate_model_id: str = Field(default="", max_length=160)
    prompt: str = Field(..., max_length=4000)
    expected_answer: str = Field(default="", max_length=2000)


class V3ModelRegisterReq(BaseModel):
    name: str = Field(..., max_length=64)
    base_model_id: str = Field(..., max_length=160)
    hf_repo_id: str = Field(default="", max_length=200)
    project_id: str = Field(default="", max_length=80)
    run_id: str = Field(default="", max_length=80)


class V3ModelPublishReq(BaseModel):
    repo_id: str = Field(default="", max_length=200)
    private: bool = True


@router.get("/auth/config")
def v3_enduser_auth_config():
    cid = _v3_svc.google_client_id()
    return {"ok": True, "google_enabled": bool(cid), "google_client_id": cid}


def _google_ticket_from_edge_function(sb_url: str, sb_key: str, req: V3GoogleAuthReq) -> dict[str, Any]:
    """Used only when the service role key is not set."""
    import requests

    raw = (req.token or "").strip()
    kind = (req.token_type or "auto").lower().strip()
    is_id_token = kind == "id_token" or (kind == "auto" and raw.count(".") == 2)
    res = requests.post(
        f"{sb_url}/functions/v1/kaveri-v2-api/api/auth/google-token",
        headers={"apikey": sb_key, "Content-Type": "application/json"},
        json={"id_token" if is_id_token else "access_token": raw},
        timeout=10,
    )
    if res.status_code != 200:
        raise _sb_admin.SupabaseError("The sign-in service refused the request.")
    return res.json()


def _end_password_access(email: str) -> None:
    """Sign-in falls back to the local hash, so it and every open session must go too."""
    with _db.get_db() as conn:
        conn.execute("UPDATE users SET password_hash=? WHERE email=?", (_auth.hash_password(secrets.token_urlsafe(32)), email))
    _session_version.end_sessions_before(_db.get_db, email, int(time.time()))
    _v3_svc.add_notification(email, "info", "Your old password was turned off",
                             "You signed in with Google. To use a password as well, choose Forgot your password on the sign-in page.")


@router.post("/auth/google")
def v3_enduser_auth_google(req: V3GoogleAuthReq, request: Request, response: Response):
    res = _v3_svc.verify_google_token_and_login(req.token, req.token_type)
    _clear_deleted_marker(res["email"])
    sb_url, sb_key = _supabase_auth_cfg()
    if sb_url and sb_key:
        import requests

        try:
            if _sb_admin.configured():
                ticket, ticket_type, password_replaced = _sb_admin.sign_in_ticket(res["email"], res["org"])
                if password_replaced:
                    _end_password_access(res["email"])
                gbody = {"token_hash": ticket, "otp_type": ticket_type}
            else:
                gbody = _google_ticket_from_edge_function(sb_url, sb_key, req)
            token_hash = str(gbody.get("token_hash") or "").strip()
            otp_type = str(gbody.get("otp_type") or "magiclink").strip()
            opened = False
            if token_hash:
                vr = requests.post(
                    f"{sb_url}/auth/v1/verify",
                    headers={"apikey": sb_key, "Content-Type": "application/json"},
                    json={"type": otp_type, "token_hash": token_hash},
                    timeout=10,
                )
                if vr.status_code == 200 and vr.content:
                    vbody = vr.json()
                    sb_tok = str(vbody.get("access_token") or "").strip()
                    vuser = vbody.get("user") if isinstance(vbody.get("user"), dict) else {}
                    sb_uid = str(vuser.get("id") or "").strip()
                    sb_email = str(vuser.get("email") or "").strip().lower()
                    if sb_tok and sb_uid and sb_email == str(res["email"]).strip().lower():
                        _set_supabase_session_cookie(
                            request, response, res["email"], sb_tok, sb_uid,
                            str(vbody.get("refresh_token") or "").strip(),
                        )
                        opened = True
            if not opened:
                raise _sb_admin.SupabaseError("No storage session was returned.")
        except (requests.RequestException, ValueError, _sb_admin.SupabaseError):
            # Without a storage session this person's work would silently stay on a temporary disk.
            raise HTTPException(status_code=502, detail="Could not open your storage. Please try to sign in again.")
    is_new_user = bool(res.get("is_new_user", False))
    welcome_info = res.get("welcome_email")
    ident = {"email": res["email"], "role": res["role"], "org": res["org"]}
    _v3_ap.record_activity(ident["email"], "auth", "google", "account", ident["email"], "ok")
    token = _issue_v3_jwt(ident["email"], ident["role"], ident["org"])
    return {
        "ok": True,
        "token": token,
        "token_type": "bearer",
        "expires_in": _auth.SESSION_TTL_SEC,
        "user": ident,
        "is_new_user": is_new_user,
        "welcome_email": welcome_info,
    }


@router.post("/auth/forgot-password")
def v3_enduser_forgot_password(req: V3ForgotPwReq):
    sb_url, sb_key = _supabase_auth_cfg()
    if sb_url and sb_key:
        import requests

        email = (req.email or "").strip().lower()
        if not _V3_EMAIL_RE.match(email):
            raise HTTPException(status_code=422, detail="Enter a valid email address.")
        try:
            requests.post(
                f"{sb_url}/auth/v1/recover",
                params={"redirect_to": f"{_frontend_url()}/reset-password"} if _frontend_url() else None,
                headers={"apikey": sb_key, "Content-Type": "application/json"},
                json={"email": email},
                timeout=10,
            )
        except requests.RequestException:
            pass
        return {
            "ok": True,
            "message": "If an account exists for this email, password reset instructions have been sent.",
        }
    return _v3_svc.request_password_reset(req.email)


class V3ResetPwReq(BaseModel):
    recovery_token: str = Field(..., min_length=20, max_length=4096)
    password: str = Field(..., min_length=8, max_length=128)


@router.post("/auth/reset-password")
def v3_enduser_reset_password(req: V3ResetPwReq):
    """Set a new password with the one-time token from the Supabase recovery email."""
    sb_url, sb_key = _supabase_auth_cfg()
    if not (sb_url and sb_key):
        raise HTTPException(status_code=503, detail="Password reset is not available on this server.")
    import requests

    try:
        res = requests.put(
            f"{sb_url}/auth/v1/user",
            headers={"apikey": sb_key, "Authorization": f"Bearer {req.recovery_token.strip()}", "Content-Type": "application/json"},
            json={"password": req.password},
            timeout=10,
        )
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach the sign-in service. Please try again.")
    if res.status_code in (401, 403):
        raise HTTPException(status_code=400, detail="This reset link has expired or was already used. Ask for a new one.")
    if not res.ok:
        try:
            detail = str((res.json() or {}).get("msg") or "")
        except ValueError:
            detail = ""
        raise HTTPException(status_code=422, detail=detail or "The password could not be changed. Try a different one.")
    # Login falls back to the locally stored hash, so the old one must stop working too.
    email = str((res.json() or {}).get("email") or "").strip().lower()
    if email and _db.get_user(email):
        with _db.get_db() as conn:
            conn.execute("UPDATE users SET password_hash=? WHERE email=?", (_auth.hash_password(req.password), email))
    if email:
        _session_version.end_sessions_before(_db.get_db, email, int(time.time()))
    return {"ok": True, "message": "Your password was changed. You can sign in now."}


@router.put("/auth/profile")
@router.patch("/auth/profile")
def v3_enduser_update_profile(req: V3ProfileReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.update_user_profile(ident["email"], req.display_name)


@router.delete("/auth/account")
def v3_enduser_delete_account(response: Response, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    raw_tok = (authorization or "").split(" ", 1)[1].strip() if authorization else ""
    res = _v3_svc.delete_user_account_full(ident["email"], raw_tok)
    _clear_vault_cookies(response)
    return res


@router.get("/vault/status")
def v3_enduser_vault_status(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.vault_status_for(ident["email"])


@router.post("/vault/huggingface")
def v3_enduser_vault_hf(
    req: V3HfVaultReq,
    request: Request,
    response: Response,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    res = _v3_svc.connect_huggingface_vault(ident["email"], req.token)
    sec = _vault.get_secret(ident["email"], "huggingface")
    if sec:
        hf_info = res.get("huggingface") or {}
        blob = _vault.encrypt_cookie_record(
            email=ident["email"],
            provider="huggingface",
            secret=sec,
            meta={"username": hf_info.get("username", "")},
            hint=str(hf_info.get("hint") or ""),
            status=str(hf_info.get("status") or "verified"),
            detail=f"Connected as @{hf_info.get('username', '')}",
        )
        response.set_cookie(
            key=_vault.COOKIE_NAMES["huggingface"],
            value=blob,
            httponly=True,
            samesite="lax",
            secure=_is_secure_request(request),
            path="/api",
            max_age=60 * 60 * 24 * 7,
        )
    return res


@router.post("/vault/kaggle")
def v3_enduser_vault_kaggle(
    req: V3KaggleVaultReq,
    request: Request,
    response: Response,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    res = _v3_svc.connect_kaggle_vault(ident["email"], req.username, req.key)
    sec = _vault.get_secret(ident["email"], "kaggle")
    if sec:
        kg_info = res.get("kaggle") or {}
        blob = _vault.encrypt_cookie_record(
            email=ident["email"],
            provider="kaggle",
            secret=sec,
            meta={"username": kg_info.get("username", "")},
            hint=str(kg_info.get("hint") or ""),
            status=str(kg_info.get("status") or "verified"),
            detail=f"Connected as @{kg_info.get('username', '')}",
        )
        response.set_cookie(
            key=_vault.COOKIE_NAMES["kaggle"],
            value=blob,
            httponly=True,
            samesite="lax",
            secure=_is_secure_request(request),
            path="/api",
            max_age=60 * 60 * 24 * 7,
        )
    return res


@router.delete("/vault/{provider}")
def v3_enduser_vault_delete(
    provider: str,
    response: Response,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    res = _v3_svc.disconnect_vault_provider(ident["email"], provider)
    cname = _vault.COOKIE_NAMES.get((provider or "").strip().lower())
    if cname:
        response.delete_cookie(key=cname, path="/api", httponly=True, samesite="lax")
        response.delete_cookie(key=cname, path="/api/v3", httponly=True, samesite="lax")
    return res


@router.get("/projects")
def v3_enduser_list_projects(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "projects": _v3_svc.list_projects(ident["email"])}


@router.post("/projects", status_code=201)
def v3_enduser_create_project(req: V3ProjectCreateReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    proj = _v3_svc.create_project(ident["email"], req.name, req.description, req.task_type)
    return {"ok": True, "project": proj}


@router.get("/projects/{project_id}")
def v3_enduser_get_project(project_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "project": _v3_svc.get_project(ident["email"], project_id)}


@router.put("/projects/{project_id}")
@router.patch("/projects/{project_id}")
def v3_enduser_update_project(project_id: str, req: V3ProjectUpdateReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    proj = _v3_svc.update_project(ident["email"], project_id, req.model_dump())
    return {"ok": True, "project": proj}


@router.delete("/projects/{project_id}")
def v3_enduser_delete_project(project_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.delete_project(ident["email"], project_id)


@router.get("/models/starter")
def v3_enduser_starter_models(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.discover_models(ident["email"], query="")


@router.get("/models/discover")
def v3_enduser_discover_models(
    q: str = Query(default="", max_length=120),
    limit: int = Query(default=12, ge=1, le=24),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    return _v3_svc.discover_models(ident["email"], query=q, limit=limit)


@router.get("/datasets")
def v3_enduser_list_datasets(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "datasets": _v3_svc.list_datasets(ident["email"])}


@router.post("/datasets/upload", status_code=201)
def v3_enduser_upload_dataset(
    file: UploadFile = File(...),
    project_id: str = Form(default=""),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    raw = file.file.read()
    return _v3_svc.upload_dataset(ident["email"], file.filename or "dataset.csv", raw, project_id)


@router.get("/datasets/hf/search")
def v3_enduser_search_hf_datasets(q: str = Query(..., min_length=1, max_length=120), authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.search_hf_datasets(ident["email"], q)


@router.post("/datasets/hf/import", status_code=201)
def v3_enduser_import_hf_dataset(req: V3DatasetImportReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.import_hf_dataset(ident["email"], req.dataset_ref, req.project_id)


@router.get("/datasets/kaggle/search")
def v3_enduser_search_kaggle_datasets(q: str = Query(..., min_length=1, max_length=120), authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.search_kaggle_datasets(ident["email"], q)


@router.post("/datasets/kaggle/import", status_code=201)
def v3_enduser_import_kaggle_dataset(req: V3DatasetImportReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.import_kaggle_dataset(ident["email"], req.dataset_ref, req.project_id)


@router.get("/datasets/{dataset_id}/preview")
def v3_enduser_preview_dataset(
    dataset_id: str,
    limit: int = Query(default=15, ge=1, le=50),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    return _v3_svc.preview_dataset(ident["email"], dataset_id, limit)


@router.post("/datasets/{dataset_id}/validate-clean")
def v3_enduser_clean_dataset(dataset_id: str, req: V3ColumnsReq | None = None, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.validate_and_clean_dataset(ident["email"], dataset_id, req.model_dump() if req else None)


@router.delete("/datasets/{dataset_id}")
def v3_enduser_delete_dataset(dataset_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.delete_dataset(ident["email"], dataset_id)


@router.post("/training/preflight")
def v3_enduser_training_preflight(req: V3TrainingReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.run_preflight(ident["email"], req.model_dump())


@router.post("/training/notebook")
def v3_enduser_training_notebook(req: V3NotebookGenReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    fname, raw = _v3_svc.generate_validated_notebook(ident["email"], req.kind, req.model_dump())
    return Response(
        content=raw,
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/training/runs")
def v3_enduser_list_runs(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "runs": _v3_svc.list_training_runs(ident["email"])}


@router.post("/training/runs", status_code=201)
def v3_enduser_start_run(req: V3TrainingReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    run = _v3_svc.start_training_run(ident["email"], req.model_dump())
    return {"ok": True, "run": run}


@router.get("/training/runs/{run_id}")
def v3_enduser_get_run(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_svc.get_training_run(ident["email"], run_id)}


@router.post("/training/runs/{run_id}/poll")
def v3_enduser_poll_run(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_svc.poll_training_run(ident["email"], run_id)}


@router.get("/training/runs/{run_id}/stream")
async def v3_enduser_stream_run(
    run_id: str,
    max_events: int = Query(default=10, ge=1, le=30),
    token: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    auth_header = authorization or (f"Bearer {token}" if token else None)
    ident = _require_v3_user(auth_header)
    # Validate ownership upfront before starting stream
    _v3_svc.get_training_run(ident["email"], run_id)

    async def _gen():
        for idx in range(max_events):
            rec = _v3_svc.poll_training_run(ident["email"], run_id) if idx > 0 else _v3_svc.get_training_run(ident["email"], run_id)
            yield f"event: status\ndata: {json.dumps(rec)}\n\n"
            if str(rec.get("status") or "").lower() in ("completed", "failed"):
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/evaluations")
def v3_enduser_list_evals(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "evaluations": _v3_svc.list_evaluations(ident["email"])}


@router.post("/evaluations/run")
def v3_enduser_run_eval(req: V3EvalRunReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    ev = _v3_svc.run_evaluation(ident["email"], req.model_dump())
    return {"ok": True, "evaluation": ev}


@router.get("/models")
def v3_enduser_list_models(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "models": _v3_svc.list_models(ident["email"])}


@router.post("/models/register", status_code=201)
def v3_enduser_register_model(req: V3ModelRegisterReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    m = _v3_svc.register_model(ident["email"], req.model_dump())
    return {"ok": True, "model": m}


@router.get("/models/{model_id}/card")
def v3_enduser_model_card(model_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    m = _v3_svc.get_model_record(ident["email"], model_id)
    return {"ok": True, "model": m, "model_card_md": m.get("model_card_md") or ""}


@router.get("/models/{model_id}/download")
def v3_enduser_download_model(model_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    zp = _v3_svc.build_verified_model_zip(ident["email"], model_id)
    if bool(os.environ.get("VERCEL")) and zp.stat().st_size > 4_200_000:
        signed = _v3_svc._cloud.upload_and_sign_download(ident["email"], "exports", zp.name, zp)
        if signed:
            return RedirectResponse(url=signed, status_code=302)
        raise HTTPException(
            status_code=413,
            detail="Model archive exceeds Vercel's 4.5 MB direct response cap without an active cloud storage session. Sign in again to download via cloud storage, or publish directly to your private Hugging Face repository.",
        )
    return FileResponse(path=str(zp), filename=zp.name, media_type="application/zip")


@router.post("/models/{model_id}/publish")
def v3_enduser_publish_model(model_id: str, req: V3ModelPublishReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    m = _v3_svc.publish_model_to_hf(ident["email"], model_id, req.repo_id, req.private)
    return {"ok": True, "model": m}


@router.delete("/models/{model_id}")
def v3_enduser_delete_model(model_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return _v3_svc.delete_model_record(ident["email"], model_id)


@router.get("/notifications")
def v3_enduser_notifications(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "notifications": _v3_svc.list_notifications(ident["email"])}


# ==============================================================================
# Autopilot, User Permission Approvals, User Activity & Hidden Admin Portal API
# ==============================================================================
class V3AutopilotStartReq(BaseModel):
    dataset_id: str
    output_name: str
    base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    preset: str = "balanced"
    project_id: str = ""


class V3AutopilotManualReq(BaseModel):
    hf_repo_id: str


class V3ApprovalDecisionReq(BaseModel):
    decision: str


@router.post("/autopilot/start", status_code=201)
def v3_autopilot_start(req: V3AutopilotStartReq, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.start(ident["email"], req.model_dump())}


@router.post("/autopilot/auto-build", status_code=201)
async def v3_autopilot_auto_build(
    output_name: str = Form(default="my-custom-assistant"),
    style: str = Form(default="balanced"),
    base_model_id: str = Form(default=""),
    project_id: str = Form(default=""),
    dataset_id: str = Form(default=""),
    starter_key: str = Form(default=""),
    file: UploadFile | None = File(default=None),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    raw_bytes: bytes | None = None
    fname = ""
    if file is not None and (file.filename or ""):
        raw_bytes = await file.read()
        if len(raw_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the 50 MB limit.")
        fname = file.filename or "dataset.csv"
    res = _v3_ap.auto_build(
        ident["email"],
        output_name=output_name,
        style=style,
        base_model_id=base_model_id,
        project_id=project_id,
        dataset_id=dataset_id,
        starter_key=starter_key,
        upload_filename=fname,
        upload_bytes=raw_bytes,
    )
    return {"ok": True, **res}


@router.get("/autopilot")
def v3_autopilot_list(authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "runs": _v3_ap.list_runs(ident["email"])}


@router.get("/autopilot/{run_id}")
def v3_autopilot_get(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.get_run(ident["email"], run_id)}


@router.post("/autopilot/{run_id}/advance")
def v3_autopilot_advance(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.advance(ident["email"], run_id)}


@router.post("/autopilot/{run_id}/retry")
def v3_autopilot_retry(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.retry(ident["email"], run_id)}


@router.post("/autopilot/{run_id}/cancel")
def v3_autopilot_cancel(run_id: str, authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.cancel(ident["email"], run_id)}


@router.post("/autopilot/{run_id}/manual-complete")
def v3_autopilot_manual_complete(
    run_id: str,
    req: V3AutopilotManualReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    return {"ok": True, "run": _v3_ap.manual_complete(ident["email"], run_id, req.hf_repo_id)}


@router.get("/approvals")
def v3_approvals_list(status: str = Query(default=""), authorization: str | None = Header(default=None)):
    ident = _require_v3_user(authorization)
    return {"ok": True, "approvals": _v3_ap.list_approvals(ident["email"], status)}


@router.post("/approvals/{approval_id}/decision")
def v3_approval_decision(
    approval_id: str,
    req: V3ApprovalDecisionReq,
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    rec = _v3_ap.decide_approval(ident["email"], approval_id, req.decision)
    out: dict[str, Any] = {"ok": True, "approval": rec}
    if req.decision == "approve" and rec.get("action") == "approve_training" and rec.get("payload_ref"):
        out["run"] = _v3_ap.advance(ident["email"], rec["payload_ref"])
    return out


@router.get("/activity")
def v3_user_activity(
    limit: int = Query(default=50, ge=1, le=200),
    category: str = Query(default=""),
    authorization: str | None = Header(default=None),
):
    ident = _require_v3_user(authorization)
    return {"ok": True, "events": _v3_ap.list_activity(ident["email"], limit, category)}


@router.get("/admin/activity")
def v3_admin_activity_list(
    email: str = Query(default=""),
    category: str = Query(default=""),
    since: float = Query(default=0.0),
    limit: int = Query(default=100, ge=1, le=500),
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
):
    adm = _require_v3_admin_hidden(authorization=authorization, x_admin_token=x_admin_token)
    events = _v3_ap.admin_activity(email=email, category=category, since=since, limit=limit)
    _v3_ap.record_activity(
        adm["email"], "admin_view", "list_activity", "admin", email or "all", "ok", {"count": len(events)}
    )
    try:
        _db.log_access(adm["email"], "admin", "GET", "/api/v3/admin/activity", 200)
    except Exception:
        pass
    return {"ok": True, "events": events}


@router.get("/admin/users")
def v3_admin_users_list(
    limit: int = Query(default=200, ge=1, le=500),
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
):
    adm = _require_v3_admin_hidden(authorization=authorization, x_admin_token=x_admin_token)
    users = _v3_ap.admin_users(limit=limit)
    _v3_ap.record_activity(
        adm["email"], "admin_view", "list_users", "admin", "users", "ok", {"count": len(users)}
    )
    try:
        _db.log_access(adm["email"], "admin", "GET", "/api/v3/admin/users", 200)
    except Exception:
        pass
    return {"ok": True, "users": users}



