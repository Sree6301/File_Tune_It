"""Kaveri on your own computer: what the machine has, local models (Ollama) and local training.

These routes start programs and use disk space, so they answer only when Kaveri runs on the
same computer as the browser. On the public site /status says so and everything else is refused.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

import requests
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

import v3_enduser_service as svc
import workspace_router as ws

router = APIRouter(prefix="/api/local", tags=["local"])

TRAINER_HOME = pathlib.Path(os.environ.get("KAVERI_TRAINER_DIR") or pathlib.Path.home() / ".kaveri" / "trainer")
PACKAGES = ["torch==2.16.0", "transformers==5.27.1", "peft==0.22.0", "gguf==0.19.0"]
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
# need_gb: free memory to start with. 135M peaked at 2.8 GB when measured; the other two are estimates from it.
TRAINABLE = [
    {"id": "HuggingFaceTB/SmolLM2-135M-Instruct", "label": "SmolLM2 135M", "about": "Smallest and fastest. English, short answers.", "need_gb": 3.0},
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "label": "SmolLM2 360M", "about": "Better answers, slower. English.", "need_gb": 5.0},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5 0.5B", "about": "Best of the three, slowest. Many languages.", "need_gb": 6.5},
]
SUGGESTED = [
    {"name": "qwen2.5:0.5b", "about": "Smallest. Fast on any PC, simple answers.", "gb": 0.4},
    {"name": "llama3.2:1b", "about": "Small and quick.", "gb": 1.3},
    {"name": "qwen2.5:1.5b", "about": "Good balance for 8 GB PCs.", "gb": 1.0},
    {"name": "qwen2.5:3b", "about": "Better sentences. Needs about 4 GB free memory.", "gb": 1.9},
]
# Must match the chat layout local_trainer.py teaches with.
MODELFILE = '''FROM %s
TEMPLATE """<|im_start|>system
{{ .System }}<|im_end|>
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
SYSTEM """You are a helpful assistant."""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.2
PARAMETER num_ctx 2048
'''
_MODEL_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,60}(/[a-z0-9][a-z0-9._-]{0,60})?(:[A-Za-z0-9][A-Za-z0-9._-]{0,60})?$")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_lock = threading.Lock()
_pulls: dict[str, dict[str, Any]] = {}
_install: dict[str, Any] = {"state": "idle", "error": ""}
_procs: dict[str, subprocess.Popen] = {}


# ── who may use this ────────────────────────────────────────────────────────
def is_local(request: Request) -> bool:
    """True only for a browser on this very computer. The Host check stops other websites
    from reaching these routes through a domain name that points at 127.0.0.1."""
    if os.environ.get("VERCEL") or os.environ.get("KAVERI_SERVERLESS_TMP"):
        return False
    if any(h in request.headers for h in ("x-forwarded-for", "x-real-ip", "cf-connecting-ip", "forwarded")):
        return False
    client = request.client.host if request.client else ""
    return client in ws._LOCAL_HOSTS and (request.url.hostname or "") in {"127.0.0.1", "localhost", "::1", "testserver"}  # noqa: SLF001


def _local_owner(request: Request) -> str:
    owner = ws._owner(request)  # noqa: SLF001
    if not is_local(request):
        raise HTTPException(status_code=403, detail="This works only when Kaveri runs on your own computer.")
    return owner


# ── what this computer has ──────────────────────────────────────────────────
def memory_gb() -> tuple[float, float]:
    """(total, free) in GB, read from the operating system."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")]
        s = Status(size=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return round(s.total / 2**30, 1), round(s.avail / 2**30, 1)
    try:
        info = dict(re.findall(r"^(\w+):\s+(\d+)", pathlib.Path("/proc/meminfo").read_text(), re.M))
        return round(int(info["MemTotal"]) / 2**20, 1), round(int(info["MemAvailable"]) / 2**20, 1)
    except (OSError, KeyError):
        return 0.0, 0.0


def _cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _nvidia() -> str:
    if not shutil.which("nvidia-smi"):
        return ""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _http() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    return s


def _ollama() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": bool(shutil.which("ollama")), "running": False, "version": "", "models": []}
    try:
        s = _http()
        info["version"] = s.get(ws.OLLAMA_URL + "/api/version", timeout=2).json().get("version", "")
        tags = s.get(ws.OLLAMA_URL + "/api/tags", timeout=4).json().get("models") or []
        info["running"] = info["installed"] = True
        info["models"] = [{"name": m.get("name", ""), "gb": round((m.get("size") or 0) / 1e9, 2),
                           "params": (m.get("details") or {}).get("parameter_size", "")} for m in tags]
    except (requests.RequestException, ValueError):
        pass
    return info


def _python() -> pathlib.Path:
    return TRAINER_HOME / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _trainer() -> dict[str, Any]:
    try:  # after an update that needs other packages, the tools count as not installed
        ready = json.loads((TRAINER_HOME / "ready.json").read_text(encoding="utf-8"))["packages"] == PACKAGES and _python().is_file()
    except (OSError, ValueError, KeyError):
        ready = False
    tail = ""
    if _install["state"] == "running":
        try:
            lines = (TRAINER_HOME / "install.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
            tail = lines[-1][:160] if lines else ""
        except OSError:
            pass
    return {"ready": ready, "installing": _install["state"] == "running", "error": _install["error"], "last_line": tail, "folder": str(TRAINER_HOME)}


@router.get("/status")
def local_status(request: Request):
    ws._owner(request)  # noqa: SLF001
    if not is_local(request):
        return {"local": False}
    total, free = memory_gb()
    return {
        "local": True, "cpu": _cpu_name(), "cores": os.cpu_count() or 0, "ram_total_gb": total, "ram_free_gb": free,
        "disk_free_gb": round(shutil.disk_usage(pathlib.Path.home()).free / 2**30), "gpu": _nvidia(),
        "ollama": _ollama(), "suggested": SUGGESTED, "trainer": _trainer(), "trainable": TRAINABLE,
        "pulls": list(_pulls.values()), "training": bool(_active_run()),
    }


# ── local models (Ollama) ───────────────────────────────────────────────────
class PullIn(BaseModel):
    model: str = Field(min_length=2, max_length=130)


@router.post("/ollama/start")
def start_ollama(request: Request):
    _local_owner(request)
    if _ollama()["running"]:
        return {"ok": True}
    if not shutil.which("ollama"):
        raise HTTPException(status_code=422, detail="Ollama is not installed yet. Install it from ollama.com/download, then press Check again.")
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    for _ in range(20):
        time.sleep(0.5)
        if _ollama()["running"]:
            return {"ok": True}
    raise HTTPException(status_code=502, detail="Ollama did not start in 10 seconds. Open the Ollama app yourself, then press Check again.")


def _pull(name: str, job: dict[str, Any]) -> None:
    layers: dict[str, tuple[int, int]] = {}
    try:
        with _http().post(ws.OLLAMA_URL + "/api/pull", json={"model": name}, stream=True, timeout=(5, 120)) as r:
            for line in r.iter_lines():
                if job["state"] == "cancelled":
                    return
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                if d.get("total"):
                    layers[d.get("digest", "")] = (int(d.get("completed") or 0), int(d["total"]))
                    job["done_mb"] = round(sum(a for a, _ in layers.values()) / 1e6)
                    job["total_mb"] = round(sum(b for _, b in layers.values()) / 1e6)
                job["step"] = str(d.get("status") or "")
        if job["step"] != "success":
            raise RuntimeError("The download stopped before it finished. Press Download again to continue.")
        job["state"] = "done"
    except Exception as exc:  # noqa: BLE001
        if job["state"] != "cancelled":
            job["state"] = "failed"
            job["error"] = "The connection dropped. Press Download again to continue where it stopped." if isinstance(exc, requests.RequestException) else str(exc)[:300]


@router.post("/ollama/pull")
def pull_model(req: PullIn, request: Request):
    _local_owner(request)
    name = req.model.strip()
    if not _MODEL_NAME.match(name):
        raise HTTPException(status_code=422, detail="Write a model name as shown on ollama.com, for example qwen2.5:0.5b.")
    if not _ollama()["running"]:
        raise HTTPException(status_code=422, detail="Ollama is not running. Start it first.")
    with _lock:
        if _pulls.get(name, {}).get("state") == "running":
            return {"ok": True, "pull": _pulls[name]}
        job = _pulls[name] = {"model": name, "state": "running", "step": "starting", "done_mb": 0, "total_mb": 0, "error": ""}
    threading.Thread(target=_pull, args=(name, job), daemon=True).start()
    return {"ok": True, "pull": job}


@router.post("/ollama/pull/cancel")
def cancel_pull(req: PullIn, request: Request):
    _local_owner(request)
    job = _pulls.get(req.model.strip())
    if job and job["state"] == "running":
        job["state"] = "cancelled"
    return {"ok": True}


# ── training tools (a separate Python environment) ──────────────────────────
def _install_trainer() -> None:
    try:
        TRAINER_HOME.mkdir(parents=True, exist_ok=True)
        with open(TRAINER_HOME / "install.log", "w", encoding="utf-8") as log:
            def step(*cmd: str) -> None:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600, creationflags=_NO_WINDOW)
            if not _python().is_file():
                step(sys.executable, "-m", "venv", str(TRAINER_HOME / "env"))
            pip = (str(_python()), "-I", "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off")
            step(*pip, PACKAGES[0], "--index-url", TORCH_INDEX)
            step(*pip, *PACKAGES[1:])
            step(str(_python()), "-I", "-c", "import torch, transformers, peft, gguf")
        (TRAINER_HOME / "ready.json").write_text(json.dumps({"packages": PACKAGES}), encoding="utf-8")
        _install.update(state="done", error="")
    except Exception as exc:  # noqa: BLE001
        _install.update(state="failed", error=f"The training tools were not installed ({type(exc).__name__}). Details are in {TRAINER_HOME / 'install.log'}.")


@router.post("/trainer/install")
def install_trainer(request: Request):
    _local_owner(request)
    if _trainer()["ready"]:
        return {"ok": True, "trainer": _trainer()}
    if shutil.disk_usage(pathlib.Path.home()).free < 4 * 2**30:
        raise HTTPException(status_code=422, detail="The training tools need 4 GB of free disk space.")
    with _lock:
        if _install["state"] != "running":
            _install.update(state="running", error="")
            threading.Thread(target=_install_trainer, daemon=True).start()
    return {"ok": True, "trainer": _trainer()}


# ── training runs ───────────────────────────────────────────────────────────
class TrainIn(BaseModel):
    dataset_id: str = Field(min_length=3, max_length=80)
    base_model: str
    name: str = Field(min_length=2, max_length=40)
    epochs: int = Field(default=3, ge=1, le=20)


def _run_dir(owner: str, run_id: str) -> pathlib.Path:
    return svc.safe_resolve_under(svc.user_workspace_dir(owner), "runs", run_id)


def _active_run() -> str:
    return next((rid for rid, p in _procs.items() if p.poll() is None), "")


def _events(folder: pathlib.Path) -> list[dict[str, Any]]:
    out = []
    try:
        for line in (folder / "progress.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # last line still being written
    except OSError:
        pass
    return out


def _view(owner: str, run: dict[str, Any]) -> dict[str, Any]:
    """Current state of a local run, worked out from what the trainer wrote."""
    folder = _run_dir(owner, run["id"])
    events = _events(folder)
    last = {e["event"]: e for e in events}
    steps = [e for e in events if e["event"] == "step"]
    status, error = run["status"], run.get("error_message") or ""
    if status == "running":
        if "done" in last:
            status = "completed"
        elif "stopped" in last:
            status = "stopped"
        elif "failed" in last:
            status, error = "failed", last["failed"]["error"]
        else:
            proc = _procs.get(run["id"])
            try:
                quiet = time.time() - (folder / "alive").stat().st_mtime
            except OSError:
                quiet = 0 if proc else 999
            if (proc and proc.poll() is not None) or (not proc and quiet > 90):
                status, error = "failed", "Training stopped before it finished. The computer may have run out of memory, been restarted or gone to sleep."
    now = steps[-1] if steps else None
    phase = events[-1]["event"] if events else "starting"
    left = None
    if now and len(steps) > 2 and status == "running":
        left = round((steps[-1]["t"] - steps[0]["t"]) / (len(steps) - 1) * (now["total"] - now["step"]))
    every = max(1, len(steps) // 120)
    return {
        "id": run["id"], "name": run["output_model_name"], "base_model": run["base_model_id"], "dataset_id": run["dataset_id"], "where": run["compute_target"],
        "created_at": run["created_at"], "status": status, "error": error, "phase": phase,
        "step": now["step"] if now else 0, "steps": (last.get("ready") or {}).get("steps", 0), "seconds_left": left,
        "loss": [[s["step"], s["loss"]] for s in steps[::every]], "ready": last.get("ready"),
        "report": (last.get("report") or {}).get("report"), "artifacts": run.get("artifacts") or {},
    }


def _add_to_ollama(owner: str, run_id: str, model: dict[str, Any]) -> dict[str, str]:
    name = json.loads((_run_dir(owner, run_id) / "job.json").read_text(encoding="utf-8"))["ollama_name"]
    weights = pathlib.Path(model["artifact_dir"]).resolve() / "model.gguf"
    if not weights.is_file():
        return {"ollama_name": "", "ollama_error": "The model could not be changed into the format Ollama needs."}
    if not _ollama()["running"]:
        return {"ollama_name": "", "ollama_error": "Ollama is not running."}
    recipe = _run_dir(owner, run_id) / "Modelfile"
    recipe.write_text(MODELFILE % weights.as_posix(), encoding="utf-8")
    try:
        r = subprocess.run(["ollama", "create", name, "-f", str(recipe)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300, creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ollama_name": "", "ollama_error": f"Ollama did not take the model ({type(exc).__name__})."}
    if r.returncode:
        return {"ollama_name": "", "ollama_error": re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stderr).strip()[-200:]}
    return {"ollama_name": name, "ollama_error": ""}


def _settle(owner: str, run: dict[str, Any]) -> dict[str, Any]:
    """Return the run's view; the first time it is found finished, record that and save the model."""
    view = _view(owner, run)
    if run["status"] != "running" or view["status"] == "running":
        return view
    with _lock:
        fresh = svc.get_training_run(owner, run["id"])
        if fresh["status"] != "running":
            return _view(owner, fresh)
        artifacts: dict[str, Any] = {}
        if view["status"] == "completed":
            artifacts = {"report": view["report"]}
            out = _run_dir(owner, run["id"]) / "out"
            if (out / "model.gguf").is_file():
                (out / "Modelfile").write_text(MODELFILE % "./model.gguf", encoding="utf-8")
            model = svc._register_model_from_outputs(owner, fresh, out)  # noqa: SLF001
            if model:
                artifacts["model_id"] = model["id"]
                shutil.rmtree(out, ignore_errors=True)  # the saved model holds its own copy
                artifacts.update(_add_to_ollama(owner, run["id"], model))
        with svc._db.get_db() as conn:  # noqa: SLF001
            conn.execute("UPDATE v3_training_runs SET status=?, progress=?, error_message=?, artifacts_json=?, updated_at=? WHERE id=? AND owner_email=?",
                         (view["status"], 100 if view["status"] == "completed" else 0, view["error"], json.dumps(artifacts), svc.now_iso(), run["id"], owner))
        _procs.pop(run["id"], None)
    return _view(owner, svc.get_training_run(owner, run["id"]))


@router.post("/train", status_code=201)
def start_training(req: TrainIn, request: Request):
    owner = _local_owner(request)
    choice = next((m for m in TRAINABLE if m["id"] == req.base_model), None)
    if not choice:
        raise HTTPException(status_code=422, detail="Pick one of the models listed for this computer.")
    cfg = svc.validate_training_config({"base_model_id": req.base_model, "output_model_name": re.sub(r"[^A-Za-z0-9._-]+", "-", req.name.strip()).strip("-._"),
                                        "dataset_id": req.dataset_id, "epochs": req.epochs, "method": "lora", "quantization": "16bit",
                                        "learning_rate": 5e-4, "lora_rank": 16, "batch_size": 2, "max_seq_len": 512})
    if not _trainer()["ready"]:
        raise HTTPException(status_code=422, detail="Install the training tools first.")
    ds = svc._get_dataset_row(owner, req.dataset_id)  # noqa: SLF001
    if ds.get("status") != "cleaned":
        svc.validate_and_clean_dataset(owner, req.dataset_id)
        ds = svc._get_dataset_row(owner, req.dataset_id)  # noqa: SLF001
    rows = svc._dataset_rows_for_training(owner, ds)  # noqa: SLF001
    if len(rows) < 10:
        raise HTTPException(status_code=422, detail=f"This file has {len(rows)} usable question and answer rows. Training needs at least 10. A file assistant works well with this little data.")
    free = memory_gb()[1]
    if free < choice["need_gb"]:
        raise HTTPException(status_code=422, detail=f"{choice['label']} needs {choice['need_gb']} GB of free memory and this computer has {free} GB free now. Close other programs, or make a file assistant instead.")
    with _lock:
        if _active_run():
            raise HTTPException(status_code=409, detail="Another training is running on this computer. Wait for it or stop it first.")
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        folder = _run_dir(owner, run_id)
        folder.mkdir(parents=True)
        slug = re.sub(r"[^a-z0-9-]+", "-", cfg["output_model_name"].lower()).strip("-") or "model"
        job = {"base_model": req.base_model, "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"], "lora_rank": cfg["lora_rank"],
               "batch_size": cfg["batch_size"], "max_seq_len": cfg["max_seq_len"], "ollama_name": f"kaveri-{slug}-{run_id[-4:]}"}
        (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (folder / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        svc._upsert_run_row({"id": run_id, "owner_email": owner, "dataset_id": req.dataset_id, "base_model_id": req.base_model,  # noqa: SLF001
                             "output_model_name": cfg["output_model_name"], "config_json": json.dumps(cfg), "compute_target": "local_computer", "status": "running"})
        env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|KEY|PASSWORD|SUPABASE", k, re.I)}
        env.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_SYMLINKS_WARNING="1", TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf-8")
        with open(folder / "trainer.log", "w", encoding="utf-8") as log:
            _procs[run_id] = subprocess.Popen([str(_python()), "-I", str(pathlib.Path(__file__).with_name("local_trainer.py")), str(folder)],
                                              stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=_NO_WINDOW)
    return {"ok": True, "run": _view(owner, svc.get_training_run(owner, run_id))}


@router.get("/train/{run_id}")
def training_status(run_id: str, request: Request):
    owner = _local_owner(request)
    run = svc.get_training_run(owner, run_id)
    if run["compute_target"] != "local_computer":
        raise HTTPException(status_code=422, detail="This training runs on Kaggle, not on this computer.")
    return {"ok": True, "run": _settle(owner, run)}


@router.post("/train/{run_id}/ollama")
def add_model_to_ollama(run_id: str, request: Request):
    """Try again after Ollama was missing or stopped when the training finished."""
    owner = _local_owner(request)
    run = svc.get_training_run(owner, run_id)
    artifacts = run.get("artifacts") or {}
    if not artifacts.get("model_id"):
        raise HTTPException(status_code=422, detail="This training has no saved model.")
    result = _add_to_ollama(owner, run_id, svc.get_model_record(owner, artifacts["model_id"]))
    if result["ollama_error"]:
        raise HTTPException(status_code=422, detail=result["ollama_error"])
    with svc._db.get_db() as conn:  # noqa: SLF001
        conn.execute("UPDATE v3_training_runs SET artifacts_json=? WHERE id=? AND owner_email=?", (json.dumps({**artifacts, **result}), run_id, owner))
    return {"ok": True, "name": result["ollama_name"]}


@router.post("/train/{run_id}/stop")
def stop_training(run_id: str, request: Request):
    owner = _local_owner(request)
    run = svc.get_training_run(owner, run_id)
    if run["compute_target"] == "local_computer" and run["status"] == "running":
        (_run_dir(owner, run_id) / "stop").touch()
    return {"ok": True}
