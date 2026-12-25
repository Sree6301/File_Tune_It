"""Training a model of the user's own: choose, plan, start, follow, check and share it.

The work runs in the user's Kaggle account, in Google Colab or on their computer, and the result
goes to their Hugging Face account. While it runs, the notebook writes its progress to a private
dataset there (kaveri-training-log), which is where this module reads it from. That is why the
progress is real for all three places, and why it survives a restart of this server.
"""
from __future__ import annotations

import base64
import json
import logging
import lzma
import pathlib
import re
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any

import nbformat
import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

import connectors_vault as vault
import db
import hf_account
import hf_models
import kaggle_account
import kaggle_jobs
import plans
import server_store
import training_plan as planning
import v3_enduser_service as svc
from workspace_router import _owner

log = logging.getLogger("kaveri.training")
router = APIRouter(prefix="/api/train", tags=["training"])

TEMPLATES = pathlib.Path(__file__).with_name("templates")
MAX_NOTEBOOK_BYTES = 900_000  # Kaggle refuses a notebook over 1 MB
TICKET_SEC = 24 * 3600
SILENT_SEC = 20 * 60  # the notebook reports every minute
HUB_TIMEOUT = 12
ACTIVE = ("waiting", "queued", "running", "collecting")
_SECRET = re.compile(r"(hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})")
_collecting: set[str] = set()
_collect_lock = threading.Lock()


# ── choosing a model ────────────────────────────────────────────────────────
def _hf_token(owner: str) -> str:
    return (vault.get_secret(owner, "huggingface") or {}).get("token", "")


@router.get("/models")
def list_models(request: Request, q: str = "", sort: str = "downloads"):
    return {"models": hf_models.search(q, sort, _hf_token(_owner(request)))}


@router.get("/model")
def one_model(request: Request, ref: str):
    return {"model": hf_models.details(ref, _hf_token(_owner(request)))}


@router.get("/kaggle-usage")
def kaggle_usage(request: Request):
    return svc.kaggle_usage(_owner(request))


# ── planning ────────────────────────────────────────────────────────────────
def _prepare(owner: str, req: planning.TrainIn) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]], int]:
    """The model, the settings and the rows that will be used, or an error the user can act on."""
    planning.check_choices(req)
    model = hf_models.details(req.base_model, _hf_token(owner))
    if not model["trainable"]:
        raise HTTPException(status_code=422, detail=model["problem"])
    data = svc._get_dataset_row(owner, req.dataset_id)  # noqa: SLF001
    limit = plans.current(owner)[0].rows
    rows = svc._dataset_rows_for_training(owner, data, limit=limit, max_bytes=40_000_000, with_text=True)  # noqa: SLF001
    if len(rows) < planning.MIN_ROWS:
        raise HTTPException(status_code=422, detail=f"Training needs at least {planning.MIN_ROWS} examples, and this data has {len(rows)}.")
    return model, planning.settings(req, rows), rows, int(data.get("row_count") or len(rows))


@router.post("/plan")
def plan(req: planning.TrainIn, request: Request):
    owner = _owner(request)
    model, cfg, rows, in_file = _prepare(owner, req)
    usage = svc.kaggle_usage(owner) if req.target == "kaggle" else {}
    est = planning.estimate(model["params"], req, cfg, rows)
    left = usage.get("left_hours") if usage.get("available") else None
    return {"model": model, "settings": cfg, "estimate": est, "rows_used": len(rows), "rows_total": in_file, "kaggle": usage,
            "warnings": planning.warnings(model["params"], req, est, in_file, len(rows), left)}


# ── the notebook ────────────────────────────────────────────────────────────
def _pack(rows: list[dict[str, str]]) -> str:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    return base64.b64encode(lzma.compress(text.encode("utf-8"))).decode("ascii")


def _fill(template: str, title: str, job: dict[str, Any], data: str = "") -> str:
    # In a raw string a quote could end the text early, so quotes are written as JSON escapes.
    settings = json.dumps(job, ensure_ascii=False).replace("'", "\\u0027")
    text = (TEMPLATES / template).read_text(encoding="utf-8")
    return text.replace("__TITLE__", title).replace("__JOB__", settings).replace("__DATA__", data)


def _notebook(script: str) -> str:
    cells = []
    for part in re.split(r"(?m)^# %%", script)[1:]:
        head, _, body = part.partition("\n")
        body = body.strip()
        if "[markdown]" in head:
            cells.append(nbformat.v4.new_markdown_cell(re.sub(r"(?m)^# ?", "", body)))
        else:
            cells.append(nbformat.v4.new_code_cell(body))
    book = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
    })
    return nbformat.writes(book)


def _script(run: dict[str, Any], rows: list[dict[str, str]], extra: dict[str, Any]) -> str:
    """Leave out the last rows if the notebook would be too large for Kaggle."""
    job = {**run["config"], **extra}
    while True:
        data = _pack(rows)
        if len(data) <= MAX_NOTEBOOK_BYTES or len(rows) < 50:
            return _fill("train.py", job["name"], job, data)
        rows = rows[: int(len(rows) * MAX_NOTEBOOK_BYTES / len(data) * 0.97)]


# ── storing runs ────────────────────────────────────────────────────────────
def _save(run: dict[str, Any]) -> None:
    now = svc.now_iso()
    row = {
        "id": run["id"], "owner_email": run["owner_email"], "project_id": "", "dataset_id": run["dataset_id"], "base_model_id": run["base_model_id"],
        "output_model_name": run["output_model_name"], "preset": run["preset"], "config_json": json.dumps(run["config"], ensure_ascii=False),
        "compute_target": run["compute_target"], "kaggle_kernel_ref": run.get("kaggle_kernel_ref") or "", "status": run["status"], "progress": run.get("progress") or 0,
        "error_message": run.get("error_message") or "", "logs_json": "[]", "artifacts_json": json.dumps(run["artifacts"], ensure_ascii=False),
        "created_at": run.get("created_at") or now, "updated_at": now,
    }
    svc._upsert_run_row(row)  # noqa: SLF001
    svc._sync_run_to_cloud(run["owner_email"], run["id"])  # noqa: SLF001


def _run(owner: str, run_id: str) -> dict[str, Any]:
    run = svc.get_training_run(owner, run_id)
    if run["compute_target"] not in ("kaggle", "colab", "computer"):
        raise HTTPException(status_code=404, detail="This training was made with an earlier version.")
    return run


def _view(run: dict[str, Any]) -> dict[str, Any]:
    cfg = run["config"]
    return {
        "id": run["id"], "name": run["output_model_name"], "base_model": run["base_model_id"], "dataset_id": run["dataset_id"], "target": run["compute_target"],
        "status": run["status"], "error": run["error_message"], "created_at": run["created_at"], "kaggle_ref": run["kaggle_kernel_ref"], "repo": cfg.get("repo", ""),
        "settings": {k: cfg.get(k) for k in ("method", "quantization", "export", "epochs", "learning_rate", "lora_rank", "max_seq_len", "batch_size", "private", "rows")},
        "live": run["artifacts"].get("live"), "report": run["artifacts"].get("report"), "hub": run["artifacts"].get("hub"), "checks": run["artifacts"].get("checks") or [],
        "note": run["artifacts"].get("note", ""),
    }


# ── starting ────────────────────────────────────────────────────────────────
def _public_url() -> str:
    """Where Kaggle can reach this server. Empty on a developer's own computer."""
    import os
    for name in ("KAVERI_API_URL", "RENDER_EXTERNAL_URL"):
        url = os.environ.get(name, "").strip().rstrip("/")
        if url.startswith("https://"):
            return url
    return ""


@router.post("/runs", status_code=201)
def start(req: planning.TrainIn, request: Request):
    owner = _owner(request)
    name = planning.check_name(req.name)
    plans.check_training(owner)
    token = _hf_token(owner)
    if not token:
        raise HTTPException(status_code=422, detail="Connect your Hugging Face account first.")
    hf_user, _ = hf_account.check_token(token)
    kaggle = vault.get_secret(owner, "kaggle") or {}
    if req.target == "kaggle" and not kaggle.get("key"):
        raise HTTPException(status_code=422, detail="Connect your Kaggle account first.")
    model, cfg, rows, _ = _prepare(owner, req)
    if model["gated"] and not hf_models.can_open(model["id"], token):
        raise HTTPException(status_code=422, detail=f"The makers of {model['id']} ask you to accept their terms first. Open its page on Hugging Face, accept them, and try again.")
    est = planning.estimate(model["params"], req, cfg, rows)
    if req.target != "computer" and not est["fits"]:
        raise HTTPException(status_code=422, detail=f"This needs about {est['memory_gb']} GB and the free GPU has {planning.T4_USABLE_GB} GB. Choose a smaller model or 4-bit QLoRA.")
    repo = f"{hf_user}/{name}"
    if hf_models.published(repo, token):
        raise HTTPException(status_code=409, detail=f"You already have a model named {name} on Hugging Face. Choose another name.")

    run_id = f"run-{uuid.uuid4().hex[:12]}"
    hours = planning.SESSION_HOURS
    if req.target == "kaggle":
        usage = kaggle_account.gpu_quota(kaggle["username"], kaggle["key"])
        if usage["available"]:
            if usage["left_hours"] < 0.3:
                raise HTTPException(status_code=422, detail="Your free Kaggle GPU hours for this week are used up. Wait for the reset, or use Google Colab.")
            hours = min(hours, max(0.2, usage["left_hours"] - 0.4))
    job = {
        "run_id": run_id, "base_model": model["id"], "name": name, "repo": repo, "private": req.private, "method": req.method, "quantization": req.quantization,
        "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"], "lora_rank": cfg["lora_rank"], "max_seq_len": cfg["max_seq_len"],
        "batch_size": est["batch"], "grad_accum": max(1, cfg["effective_batch"] // est["batch"]), "export": "merged" if req.method == "full" else req.export,
        "questions": [q.strip()[:500] for q in req.questions if q.strip()], "developer": re.sub(r"[\r\n]+", " ", req.developer).strip(),
        "license": model["license"], "max_hours": hours, "rows": len(rows),
    }
    run = {
        "id": run_id, "owner_email": owner, "dataset_id": req.dataset_id, "base_model_id": model["id"], "output_model_name": name, "preset": req.preset,
        "config": job, "compute_target": req.target, "status": "waiting", "error_message": "", "kaggle_kernel_ref": "", "artifacts": {},
    }
    if req.target == "kaggle":
        url = _public_url()
        extra = {"api_url": url, "ticket": vault.seal({"run": run_id, "owner": owner})} if url else {"collect": True}
        slug = re.sub(r"[^a-z0-9]+", "-", f"kaveri-{name[:30]}-{run_id[-6:]}".lower()).strip("-")
        run["kaggle_kernel_ref"] = kaggle_jobs.start(kaggle["username"], kaggle["key"], slug, _notebook(_script(run, rows, extra)))
        run["status"] = "queued"
    _save(run)
    plans.add_training(owner)
    return {"run": _view(_run(owner, run_id))}


@router.get("/runs/{run_id}/file/{kind}")
def training_file(run_id: str, kind: str, request: Request):
    """The notebook for Colab, or the same program for the user's own computer. It holds no keys."""
    owner = _owner(request)
    run = _run(owner, run_id)
    if kind == "compare":
        cfg = run["config"]
        questions = cfg["questions"] or [s["question"] for s in (run["artifacts"].get("report") or {}).get("samples") or []]
        job = {"base_model": cfg["base_model"], "repo": cfg["repo"], "adapter": cfg["export"] == "adapter", "questions": questions[:5]}
        text, name, kind = _notebook(_fill("compare.py", cfg["name"], job)), f"{cfg['name']}-compare.ipynb", "notebook"
    elif kind in ("notebook", "python"):
        data = svc._get_dataset_row(owner, run["dataset_id"])  # noqa: SLF001
        rows = svc._dataset_rows_for_training(owner, data, limit=run["config"]["rows"], max_bytes=40_000_000, with_text=True)  # noqa: SLF001
        if not rows:
            raise HTTPException(status_code=422, detail="The data of this training was deleted. Start a new training.")
        script = _script(run, rows, {})
        text = _notebook(script) if kind == "notebook" else script
        name = f"{run['config']['name']}.{'ipynb' if kind == 'notebook' else 'py'}"
    else:
        raise HTTPException(status_code=404, detail="Unknown file.")
    kind_type = "application/x-ipynb+json" if kind == "notebook" else "text/x-python"
    return Response(text.encode("utf-8"), media_type=kind_type, headers={"Content-Disposition": f'attachment; filename="{name}"'})


class TicketIn(BaseModel):
    ticket: str = Field(min_length=20, max_length=2000)


@router.post("/token")
def token_for_run(req: TicketIn):
    """The running Kaggle notebook trades its sealed ticket for the user's own Hugging Face token, once."""
    data = vault.unseal(req.ticket, TICKET_SEC) or {}
    owner, run_id = str(data.get("owner") or ""), str(data.get("run") or "")
    if not owner or not run_id or not _claim(run_id, owner):
        raise HTTPException(status_code=403, detail="This ticket is not valid any more.")
    token = _hf_token(owner)
    if not token:
        raise HTTPException(status_code=404, detail="Hugging Face is not connected.")
    return {"token": token}


def _claim(run_id: str, owner: str) -> bool:
    if server_store.durable():
        return server_store.insert("ticket", run_id, owner, {"used": True})
    with db.get_db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS used_tickets (run_id TEXT PRIMARY KEY)")
        return conn.execute("INSERT OR IGNORE INTO used_tickets VALUES (?)", (run_id,)).rowcount == 1


# ── following ───────────────────────────────────────────────────────────────
def _progress(repo: str, run_id: str, token: str) -> dict[str, Any] | None:
    user = repo.split("/", 1)[0]
    try:
        res = requests.get(f"https://huggingface.co/datasets/{user}/kaveri-training-log/resolve/main/{run_id}.json",
                           headers={"Authorization": f"Bearer {token}"}, timeout=HUB_TIMEOUT)
        data = res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _take_progress(run: dict[str, Any], live: dict[str, Any]) -> None:
    report = live.pop("report", None)
    run["artifacts"]["live"] = live
    if live.get("status") == "done" and report:
        run["artifacts"]["report"] = report
        run["status"], run["error_message"] = "done", ""
    elif live.get("status") == "failed":
        run["status"], run["error_message"] = "failed", str(live.get("error") or "The training stopped with an error.")
    else:
        run["status"] = "running"
        silent = time.time() - float(live.get("started") or 0) - float(live.get("elapsed") or 0)
        run["artifacts"]["note"] = "No news for more than 20 minutes. The session may have been closed." if silent > SILENT_SEC and run["compute_target"] != "kaggle" else ""


def _checks(run: dict[str, Any], hub: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Facts that were looked up or measured. "ok" is None when there was not enough data to tell."""
    report = run["artifacts"].get("report") or {}
    weights = [f for f in (hub or {}).get("files", []) if f["name"].endswith(".safetensors")]
    before, after = report.get("test_loss_before"), report.get("test_loss_after")
    points = [p[1] for p in (run["artifacts"].get("live") or {}).get("points") or []]
    late = points[-max(1, len(points) // 10):]
    learned = sum(late) / len(late) if late else None
    copied = None if after is None or learned is None or before is None else not (learned < 0.15 and after > before * 0.9)
    leak = hf_models.card_text(run["config"]["repo"], _hf_token(run["owner_email"])) if hub else ""
    return [
        {"id": "saved", "ok": bool(weights), "label": "Saved on Hugging Face", "detail": f"{len(weights)} weight file{'s' if len(weights) != 1 else ''}, {sum(f['bytes'] for f in weights) / 1e6:,.0f} MB" if weights else "No weight file was found"},
        {"id": "better", "ok": None if after is None or before is None else after < before, "label": "Better on questions it had not seen",
         "detail": f"Loss {before} before, {after} after. Lower is better." if after is not None and before is not None else "Needs at least 20 examples to test"},
        {"id": "copied", "ok": copied, "label": "Has not just memorised your data", "detail": "Compared the training loss with the loss on unseen questions" if copied is not None else "Needs at least 20 examples to test"},
        {"id": "cut", "ok": not report.get("rows_cut"), "label": "All texts fitted", "detail": f"{report.get('rows_cut') or 0} long texts were shortened"},
        {"id": "secrets", "ok": None if not hub else not _SECRET.search(leak), "label": "No keys in the model page", "detail": "Searched the page for access keys"},
        {"id": "limits", "ok": None if not hub else "## Limits" in leak, "label": "The model page names its limits", "detail": "People who use it can see what it cannot do"},
    ]


def _look_at_hub(run: dict[str, Any], token: str) -> None:
    hub = hf_models.published(run["config"]["repo"], token)
    run["artifacts"]["hub"] = hub
    run["artifacts"]["checks"] = _checks(run, hub)


def _refresh(run: dict[str, Any]) -> dict[str, Any]:
    owner, cfg = run["owner_email"], run["config"]
    token = _hf_token(owner)
    if run["status"] not in ACTIVE or not token:
        return run
    live = _progress(cfg["repo"], run["id"], token)
    if live:
        _take_progress(run, live)
    if run["compute_target"] == "kaggle" and run["status"] in ACTIVE:
        _ask_kaggle(run)
    if run["status"] == "done" and not run["artifacts"].get("hub"):
        _look_at_hub(run, token)
    _save(run)
    return run


def _ask_kaggle(run: dict[str, Any]) -> None:
    keys = vault.get_secret(run["owner_email"], "kaggle") or {}
    ref = run["kaggle_kernel_ref"]
    if not keys.get("key") or "/" not in ref:
        run["artifacts"]["note"] = "Connect Kaggle again in Settings to follow this training."
        return
    state, message = kaggle_jobs.status(keys["username"], keys["key"], ref)
    if state == "failed":
        run["status"] = "failed"
        run["error_message"] = message or kaggle_jobs.error_from_log(keys["username"], keys["key"], ref) or "Kaggle stopped the training."
    elif state == "done":
        # The notebook had no token, so it left the model in its output.
        run["status"] = "collecting"
        _collect(run, keys)
    elif state in ("running", "queued"):
        run["status"] = state


def _collect(run: dict[str, Any], keys: dict[str, str]) -> None:
    with _collect_lock:
        if run["id"] in _collecting:
            return
        _collecting.add(run["id"])
    threading.Thread(target=_collect_now, args=(run["owner_email"], run["id"], keys), daemon=True).start()


def _collect_now(owner: str, run_id: str, keys: dict[str, str]) -> None:
    folder = pathlib.Path(tempfile.mkdtemp(prefix="kaveri-collect-"))
    try:
        run = _run(owner, run_id)
        cfg = run["config"]
        root = re.escape(f"kaveri-{cfg['name']}/")
        small = kaggle_jobs.download(keys["username"], keys["key"], run["kaggle_kernel_ref"], re.compile(rf"^{root}progress\.json$"), folder)
        live = json.loads(small[0].read_text(encoding="utf-8")) if small else {}
        if live.get("status") != "done":
            raise RuntimeError(str(live.get("error") or "Kaggle finished, but the model was not in its output."))
        if not hf_models.published(cfg["repo"], _hf_token(owner)):
            files = kaggle_jobs.download(keys["username"], keys["key"], run["kaggle_kernel_ref"], re.compile(rf"^{root}model/"), folder)
            if not any(f.suffix == ".safetensors" for f in files):
                raise RuntimeError("Kaggle finished, but the model was not in its output.")
            from huggingface_hub import HfApi
            hub = HfApi(token=_hf_token(owner))
            hub.create_repo(cfg["repo"], private=cfg["private"], exist_ok=True)
            hub.upload_folder(folder_path=str(folder / f"kaveri-{cfg['name']}" / "model"), repo_id=cfg["repo"], commit_message="Add the trained model")
        _take_progress(run, live)
        _look_at_hub(run, _hf_token(owner))
        _save(run)
    except Exception as exc:  # noqa: BLE001 - the user has to hear about any problem here
        log.exception("collecting %s failed", run_id)
        text = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
        failed = _run(owner, run_id)
        failed["status"] = "failed"
        failed["error_message"] = f"The model was trained but could not be moved to Hugging Face: {svc.redact_secrets(text)[:250]} It is still in the output of the Kaggle notebook."
        _save(failed)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        with _collect_lock:
            _collecting.discard(run_id)


@router.get("/runs")
def list_runs(request: Request):
    owner = _owner(request)
    out = []
    for run in svc.list_training_runs(owner):
        if run["compute_target"] in ("kaggle", "colab", "computer"):
            view = _view(run)
            out.append({k: view[k] for k in ("id", "name", "base_model", "target", "status", "created_at", "repo")})
        elif run["compute_target"] == "local_computer":
            out.append({"id": run["id"], "name": run["output_model_name"], "base_model": run["base_model_id"], "target": "local",
                        "status": "done" if run["status"] == "completed" else run["status"], "created_at": run["created_at"], "repo": ""})
    return {"runs": out}


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request):
    return {"run": _view(_refresh(_run(_owner(request), run_id)))}


# ── after training ──────────────────────────────────────────────────────────
class SharingIn(BaseModel):
    private: bool


@router.post("/runs/{run_id}/sharing")
def set_sharing(run_id: str, req: SharingIn, request: Request):
    """Make the finished model public or private on Hugging Face."""
    owner = _owner(request)
    run = _run(owner, run_id)
    token = _hf_token(owner)
    if run["status"] != "done" or not token:
        raise HTTPException(status_code=422, detail="The model is not on Hugging Face yet.")
    checks = {c["id"]: c["ok"] for c in _checks(run, hf_models.published(run["config"]["repo"], token))}
    if not req.private and (not checks["saved"] or checks["secrets"] is False):
        raise HTTPException(status_code=422, detail="This model cannot be made public: its weights are missing or its page contains an access key.")
    hf_models.set_private(run["config"]["repo"], token, req.private)
    _look_at_hub(run, token)
    _save(run)
    return {"run": _view(run)}


@router.post("/runs/{run_id}/check")
def check_again(run_id: str, request: Request):
    """Look at the repository as it is now."""
    owner = _owner(request)
    run = _run(owner, run_id)
    if run["status"] == "done":
        _look_at_hub(run, _hf_token(owner))
        _save(run)
    return {"run": _view(run)}


@router.delete("/runs/{run_id}")
def delete_run(run_id: str, request: Request):
    """Forget the run. The model on Hugging Face stays."""
    owner = _owner(request)
    run = svc.get_training_run(owner, run_id)
    with db.get_db() as conn:
        conn.execute("DELETE FROM v3_training_runs WHERE id=? AND owner_email=?", (run["id"], owner))
    svc._cloud.delete(owner, "runs", run["id"])  # noqa: SLF001
    return {"ok": True}
