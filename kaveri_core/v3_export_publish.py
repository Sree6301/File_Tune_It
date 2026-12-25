"""V3 Model Format Inspector, Verified Export Bundles & Gate-5-Enforced HF Publisher (Phases 4, 14-16)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

try:
    from v3_gates_release import run_five_gates_v3, _file_sha256
except ImportError:
    from backend.v3_gates_release import run_five_gates_v3, _file_sha256


_ENCODER_ONLY_TYPES = {
    "bert", "roberta", "distilbert", "albert", "electra", "deberta",
    "deberta-v2", "mpnet", "xlm-roberta", "camembert", "ernie", "mobilebert",
}
_SEQ2SEQ_ONLY_TYPES = {"t5", "mt5", "bart", "mbart", "pegasus"}


def _classify_weight_formats(
    filenames: list[str],
    model_id: str = "",
    architectures: list[str] | None = None,
    model_type: str = "",
) -> dict[str, Any]:
    low_files = [f.lower() for f in filenames]
    has_st = any(f.endswith(".safetensors") for f in low_files)
    has_gguf = any(f.endswith(".gguf") for f in low_files)
    has_awq = "awq" in model_id.lower() or any("awq" in f for f in low_files)
    has_gptq = "gptq" in model_id.lower() or any("gptq" in f for f in low_files)
    has_bin = any(f.endswith(".bin") for f in low_files)
    has_cfg = "config.json" in low_files
    has_tok = any(f in low_files for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json"))

    formats: list[str] = []
    if has_st:
        formats.append("safetensors")
    if has_gguf:
        formats.append("gguf")
    if has_awq:
        formats.append("awq")
    if has_gptq:
        formats.append("gptq")
    if has_bin and not has_st:
        formats.append("pytorch_bin")

    mt_low = (model_type or "").strip().lower()
    arch_str = " ".join(architectures or []).lower()
    is_encoder = mt_low in _ENCODER_ONLY_TYPES or (
        "maskedlm" in arch_str or "sequenceclassification" in arch_str or "tokenclassification" in arch_str
    ) and "causallm" not in arch_str
    is_seq2seq = mt_low in _SEQ2SEQ_ONLY_TYPES and "causallm" not in arch_str

    arch_supported = True
    arch_warning = ""
    if has_st and has_cfg and (not is_encoder) and (not is_seq2seq):
        try:
            try:
                import gates as _gates
            except ImportError:
                from backend import gates as _gates
            probe_arch = (architectures or [mt_low])[0] if (architectures or mt_low) else "unknown"
            if probe_arch and probe_arch.lower() not in ("unknown", "unspecified"):
                if _gates.get_arch_info(probe_arch) is None and _gates.get_arch_info(mt_low) is None:
                    arch_supported = False
                    arch_warning = (
                        f"Architecture '{probe_arch}' / model_type '{mt_low}' is not in Kaveri's verified causal LoRA trainer list; verify custom module targets before GPU training."
                    )
        except Exception:
            pass

    # GGUF is strictly inference-only; AWQ/GPTQ pre-quantized archives are inference-first; encoder models require text_classification workflow
    classification_trainable = bool((has_st or has_bin) and has_cfg and is_encoder)
    trainable = bool(has_st and has_cfg and not has_gguf and not has_awq and not has_gptq and not is_encoder and not is_seq2seq)
    inference_ok = bool(has_st or has_gguf or has_awq or has_gptq or has_bin)
    if has_gguf:
        unsupported_reason = "GGUF weights are inference-only (Ollama/llama.cpp) and cannot be directly fine-tuned with Transformers/PEFT."
        note = unsupported_reason
    elif has_awq or has_gptq:
        unsupported_reason = "Pre-quantized AWQ/GPTQ repos are inference-only; select an unquantized Safetensors base model instead."
        note = unsupported_reason
    elif not has_st or not has_cfg:
        unsupported_reason = "Repository is missing Safetensors weights or config.json needed for safe standard fine-tuning."
        note = unsupported_reason
    elif is_encoder:
        unsupported_reason = (
            f"Architecture '{mt_low or arch_str}' is an encoder model (not a causal text generator). Use the Text Classification notebook workflow instead of causal SFT."
        )
        note = unsupported_reason
    elif is_seq2seq:
        unsupported_reason = (
            f"Architecture '{mt_low or arch_str}' is encoder-decoder seq2seq rather than decoder-only CausalLM; standard Causal LoRA SFT does not apply."
        )
        note = unsupported_reason
    else:
        unsupported_reason = arch_warning or None
        note = (
            "Full LoRA/QLoRA/Full fine-tuning supported (Safetensors + config.json)."
            if arch_supported
            else arch_warning
        )

    return {
        "formats": formats or ["unknown"],
        "has_safetensors": has_st,
        "has_gguf": has_gguf,
        "has_awq": has_awq,
        "has_gptq": has_gptq,
        "has_config": has_cfg,
        "has_tokenizer": has_tok,
        "trainable": trainable,
        "classification_trainable": classification_trainable,
        "architecture_verified": arch_supported,
        "unsupported_reason": unsupported_reason,
        "inference_compatible": inference_ok,
        "compatibility_note": note,
    }


def inspect_model_formats_hf(model_id: str, hf_token: str | None = None) -> dict[str, Any]:
    """Inspect real Hugging Face Hub model metadata, owner, license, architecture, weight files, compatibility & config recommendation."""
    mid = (model_id or "").strip().strip("/")
    if not mid:
        return {"ok": False, "trainable": False, "unsupported_reason": "model_id is required.", "detail": "model_id is required."}

    url = f"https://huggingface.co/api/models/{urllib.parse.quote(mid, safe='/')}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "KaveriAI-V3/1.0"})
    if hf_token and hf_token.strip():
        req.add_header("Authorization", f"Bearer {hf_token.strip()}")

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        reason = (
            f"Model '{mid}' was not found or requires authentication on Hugging Face Hub (HTTP {he.code})."
            if he.code in (401, 403, 404)
            else f"HF Hub API returned HTTP {he.code} for '{mid}'."
        )
        return {"ok": False, "model_id": mid, "http_status": he.code, "trainable": False, "unsupported_reason": reason, "detail": reason}
    except Exception as exc:
        return {"ok": False, "model_id": mid, "trainable": False, "unsupported_reason": f"HF Hub lookup error: {exc}", "detail": f"HF Hub lookup error: {exc}"}

    siblings = [s.get("rfilename", "") for s in (info.get("siblings") or []) if s.get("rfilename")]
    cfg = info.get("config") or {}
    architectures = cfg.get("architectures") or []
    model_type = cfg.get("model_type") or "unspecified"
    cls = _classify_weight_formats(siblings, mid, architectures=architectures, model_type=model_type)
    card = info.get("cardData") or {}
    tags = info.get("tags") or []
    lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), "unknown")

    st_bytes = sum(int(s.get("size") or 0) for s in (info.get("siblings") or []) if str(s.get("rfilename", "")).lower().endswith(".safetensors"))
    est_fp32_gb = round(max(0.15, (st_bytes * 2.5) / (1024 ** 3)), 3) if st_bytes > 0 else 1.5
    est_t4_vram_gb = round(max(1.2, (st_bytes * 0.55) / (1024 ** 3) + 1.4), 2) if st_bytes > 0 else 4.5
    is_small = st_bytes > 0 and st_bytes <= 650 * 1024 * 1024
    recommended_config = {
        "task_workflow": "text_classification" if cls["classification_trainable"] else "instruction_chat",
        "method": "lora" if is_small else "qlora",
        "quantization": "fp16" if is_small else "4bit",
        "lora_rank": 16,
        "lora_alpha": 32,
        "batch_size": 2 if est_t4_vram_gb <= 10.0 else 1,
        "grad_accum": 4,
        "max_seq_len": 256 if is_small else 512,
        "optimizer": "adamw_torch" if is_small else "paged_adamw_8bit",
        "fits_t4_16gb": est_t4_vram_gb <= 14.5,
        "fits_local_cpu": est_fp32_gb <= 2.5,
        "estimated_t4_vram_gb": est_t4_vram_gb,
        "estimated_fp32_ram_gb": est_fp32_gb,
    }

    return {
        "ok": True,
        "model_id": info.get("id") or mid,
        "owner": (info.get("author") or mid.split("/")[0]),
        "private": bool(info.get("private", False)),
        "sha_revision": info.get("sha"),
        "downloads": info.get("downloads", 0),
        "likes": info.get("likes", 0),
        "architectures": architectures or ["unspecified"],
        "model_type": model_type,
        "license": lic,
        "file_count": len(siblings),
        "weight_files": [f for f in siblings if f.endswith((".safetensors", ".gguf", ".bin", ".safetensors.index.json"))],
        "files_preview": siblings[:40],
        "recommended_config": recommended_config,
        **cls,
    }


def _resolve_dirs(run_dir: str | pathlib.Path) -> tuple[pathlib.Path | None, pathlib.Path | None, pathlib.Path]:
    base = pathlib.Path(run_dir)
    if (base / "merged").is_dir() or (base / "adapter").is_dir():
        m = (base / "merged") if (base / "merged").is_dir() else None
        a = (base / "adapter") if (base / "adapter").is_dir() else None
        return m, a, base
    if (base / "model.safetensors").is_file() or (base / "model.safetensors.index.json").is_file():
        sib = base.parent / "adapter"
        return base, (sib if sib.is_dir() else None), base.parent
    if (base / "adapter_config.json").is_file():
        sib = base.parent / "merged"
        return (sib if sib.is_dir() else None), base, base.parent
    return None, None, base


def _check_gguf_tooling() -> dict[str, Any]:
    conv = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf")
    quant = shutil.which("llama-quantize")
    return {
        "available": bool(conv),
        "converter": conv,
        "quantizer": quant,
        "reason": (
            "llama.cpp GGUF converter detected."
            if conv
            else "llama.cpp (convert_hf_to_gguf.py / llama-quantize) is not installed on this host. Export verified SafeTensors and convert externally or pull official GGUF base in Ollama."
        ),
    }


def list_export_artifacts(run_dir: str | pathlib.Path) -> dict[str, Any]:
    """List verified files on disk with sizes, SHA-256 hashes, shard checks & GGUF honesty."""
    merged_dir, adapter_dir, root = _resolve_dirs(run_dir)
    primary = merged_dir or adapter_dir or root
    files_info: list[dict[str, Any]] = []

    if primary and primary.is_dir():
        for p in sorted(primary.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                files_info.append({
                    "name": p.name,
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "sha256": _file_sha256(p),
                })

    has_full = bool(merged_dir and ((merged_dir / "model.safetensors").is_file() or (merged_dir / "model.safetensors.index.json").is_file()))
    has_adapter = bool(adapter_dir and (adapter_dir / "adapter_model.safetensors").is_file() and (adapter_dir / "adapter_config.json").is_file())
    has_config = bool(primary and (primary / "config.json").is_file())
    has_tok = bool(primary and any((primary / f).is_file() for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")))
    has_eval = bool(primary and (primary / "evaluation_report.json").is_file())
    has_logs = bool(primary and ((primary / "training_metrics.json").is_file() or (root / "training_logs.txt").is_file()))
    gguf_files = [str(p) for p in primary.glob("*.gguf")] if (primary and primary.is_dir()) else []
    gguf_tool = _check_gguf_tooling()

    available = {
        "adapter": has_adapter,
        "full_model": has_full,
        "config": has_config,
        "tokenizer": has_tok,
        "all_files": bool(files_info),
        "safetensors": bool(has_full or has_adapter),
        "gguf": bool(gguf_files),
        "gguf_converter_available": gguf_tool["available"],
        "eval_report": has_eval,
        "training_logs": has_logs,
        "complete_package": bool(has_full or has_adapter),
    }

    return {
        "ok": True,
        "run_dir": str(root),
        "merged_dir": str(merged_dir) if merged_dir else None,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "available": available,
        "gguf_status": gguf_tool,
        "files": files_info,
    }


def _make_zip(src_files: list[tuple[pathlib.Path, str]], out_zip: pathlib.Path) -> pathlib.Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp, arcname in src_files:
            zf.write(fp, arcname=arcname)
    return out_zip


def build_verified_export_bundle(run_dir: str | pathlib.Path, kind: str) -> dict[str, Any]:
    """Verify artifact existence/sizes/hashes and prepare a real file or zip bundle for download."""
    merged_dir, adapter_dir, root = _resolve_dirs(run_dir)
    primary = merged_dir or adapter_dir or root
    exp_dir = root / "_exports"
    k = kind.lower().strip()

    def _collect(folder: pathlib.Path, pred=None) -> list[tuple[pathlib.Path, str]]:
        return [(p, p.name) for p in sorted(folder.iterdir()) if p.is_file() and (pred is None or pred(p.name))]

    target_path: pathlib.Path | None = None
    if k == "adapter":
        if not adapter_dir or not (adapter_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError("LoRA adapter_model.safetensors not found.")
        target_path = _make_zip(_collect(adapter_dir), exp_dir / "kaveri_lora_adapter.zip")
    elif k == "full_model":
        if not merged_dir or not ((merged_dir / "model.safetensors").is_file() or (merged_dir / "model.safetensors.index.json").is_file()):
            raise FileNotFoundError("Complete full model weights (model.safetensors) not found — run full-weight merge first.")
        target_path = _make_zip(_collect(merged_dir), exp_dir / "kaveri_full_model_package.zip")
    elif k == "config":
        cfg = (merged_dir / "config.json") if (merged_dir and (merged_dir / "config.json").is_file()) else (primary / "adapter_config.json")
        if not cfg or not cfg.is_file():
            raise FileNotFoundError("config.json / adapter_config.json not found.")
        target_path = cfg
    elif k == "tokenizer":
        tok_files = _collect(primary, lambda n: "tokenizer" in n or n in ("vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja"))
        if not tok_files:
            raise FileNotFoundError("Tokenizer files not found.")
        target_path = _make_zip(tok_files, exp_dir / "kaveri_tokenizer_files.zip")
    elif k == "safetensors":
        st = (merged_dir / "model.safetensors") if (merged_dir and (merged_dir / "model.safetensors").is_file()) else (adapter_dir / "adapter_model.safetensors" if adapter_dir else None)
        if not st or not st.is_file():
            raise FileNotFoundError("No .safetensors weight file found.")
        target_path = st
    elif k == "eval_report":
        ev = primary / "evaluation_report.json"
        if not ev.is_file():
            raise FileNotFoundError("evaluation_report.json not found.")
        target_path = ev
    elif k == "training_logs":
        lg = primary / "training_metrics.json"
        if not lg.is_file():
            raise FileNotFoundError("training_metrics.json not found.")
        target_path = lg
    elif k == "gguf":
        ggufs = sorted(primary.glob("*.gguf"))
        if not ggufs:
            raise ValueError(_check_gguf_tooling()["reason"])
        target_path = ggufs[0]
    elif k in ("all_files", "complete_package"):
        pairs: list[tuple[pathlib.Path, str]] = []
        if merged_dir and merged_dir.is_dir():
            pairs.extend((p, f"merged/{p.name}") for p in sorted(merged_dir.iterdir()) if p.is_file())
        if adapter_dir and adapter_dir.is_dir():
            pairs.extend((p, f"adapter/{p.name}") for p in sorted(adapter_dir.iterdir()) if p.is_file())
        if not pairs:
            raise FileNotFoundError("No exported model artifacts found.")
        target_path = _make_zip(pairs, exp_dir / "kaveri_complete_model_package.zip")
    else:
        raise ValueError(f"Unsupported export kind: {kind}")

    if not target_path.is_file() or target_path.stat().st_size == 0:
        raise FileNotFoundError(f"Exported artifact empty or missing: {target_path}")

    return {
        "ok": True,
        "kind": k,
        "filename": target_path.name,
        "path": str(target_path),
        "bytes": target_path.stat().st_size,
        "sha256": _file_sha256(target_path),
    }


def publish_to_hf_verified(
    run_dir: str | pathlib.Path,
    repo_id: str,
    hf_token: str,
    private: bool = True,
    upload_mode: str = "full",
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> dict[str, Any]:
    """Gate-5-enforced Hugging Face publisher with strict user-token ownership & remote post-upload verification."""
    tok = (hf_token or "").strip()
    rid = (repo_id or "").strip().strip("/")
    mode = str(upload_mode or "full").lower()

    if not tok or not tok.startswith("hf_"):
        return {"ok": False, "published": False, "status": "BLOCKED", "detail": "Valid authenticated user HF token (hf_...) required. Never falls back to developer token."}
    if "/" not in rid:
        return {"ok": False, "published": False, "status": "FAIL", "detail": "repo_id must be in '<hf_username>/<model_name>' format."}

    merged_dir, adapter_dir, root = _resolve_dirs(run_dir)
    target_dir = merged_dir if mode == "full" else adapter_dir
    if not target_dir or not target_dir.is_dir():
        return {"ok": False, "published": False, "status": "BLOCKED", "detail": f"Cannot publish '{mode}' weights: target folder missing on disk."}

    # Run Gate 5 Assurance BEFORE touching Hugging Face Hub!
    gate_res = run_five_gates_v3({"artifact_dir": str(target_dir), "weight_mode": mode, "base_model": base_model, "run_load_check": False})
    if not gate_res.get("release_allowed"):
        return {
            "ok": False,
            "published": False,
            "status": "BLOCKED",
            "detail": f"Gate 5 blocked HF publishing ({gate_res['overall_status']}). Fix failed/missing checks before uploading.",
            "gates": gate_res,
        }

    from huggingface_hub import HfApi
    try:
        api = HfApi(token=tok)
        who = api.whoami()
        owner = who.get("name") or ""
        if owner and not rid.lower().startswith(owner.lower() + "/"):
            rid = f"{owner}/{rid.split('/', 1)[1]}"

        api.create_repo(repo_id=rid, repo_type="model", private=private, exist_ok=True)
        local_files = {p.name: p.stat().st_size for p in target_dir.iterdir() if p.is_file() and not p.name.startswith(".")}
        api.upload_folder(
            folder_path=str(target_dir),
            repo_id=rid,
            repo_type="model",
            ignore_patterns=["_exports/*", "*.tmp"],
            commit_message=f"Kaveri V3 Gate-5 Verified ({mode}) Upload",
        )

        # Post-upload REMOTE verification (existence, visibility, sizes, weights, config, tokenizer)
        info = api.model_info(repo_id=rid, files_metadata=True)
        remote_sizes = {s.rfilename: int(getattr(s, "size", 0) or 0) for s in (info.siblings or [])}
        missing_remote = [fn for fn in local_files if fn not in remote_sizes]
        size_mismatch = [fn for fn, sz in local_files.items() if fn in remote_sizes and remote_sizes[fn] <= 0 and sz > 0]
        has_remote_weights = any(fn.endswith(".safetensors") and remote_sizes.get(fn, 0) > 0 for fn in remote_sizes)
        has_remote_cfg = ("config.json" in remote_sizes) if mode == "full" else ("adapter_config.json" in remote_sizes)

        verified = (not missing_remote) and (not size_mismatch) and has_remote_weights and has_remote_cfg
        return {
            "ok": verified,
            "published": verified,
            "status": "PASS" if verified else "FAIL",
            "repo_id": rid,
            "url": f"https://huggingface.co/{rid}",
            "private": bool(info.private),
            "upload_mode": mode,
            "verified_remote_file_count": len(remote_sizes),
            "remote_files": remote_sizes,
            "missing_remote": missing_remote,
            "size_mismatch": size_mismatch,
            "merkle_root": gate_res.get("merkle_root"),
        }
    except Exception as exc:
        return {"ok": False, "published": False, "status": "BLOCKED", "repo_id": rid, "detail": f"HF upload/verify failed: {exc}"}
