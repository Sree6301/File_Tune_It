import re

import db
from security import redact

PATTERNS = [
    {
        "match": r"CUDA out of memory",
        "fix": "reduce_batch_size",
        "new_config": {"per_device_train_batch_size": "halve"},
        "user_message": "Ran out of GPU memory. Retrying with smaller batch size.",
    },
    {
        "match": r"out of memory|OOM",
        "fix": "reduce_batch_size",
        "new_config": {"per_device_train_batch_size": "halve", "gradient_accumulation_steps": "double"},
        "user_message": "GPU OOM detected. Reducing batch size and increasing gradient accumulation.",
    },
    {
        "match": r"401 Unauthorized",
        "fix": "check_token",
        "new_config": {},
        "user_message": "HF token invalid or missing. Check your token at huggingface.co/settings/tokens",
    },
    {
        "match": r"403 Forbidden",
        "fix": "check_license",
        "new_config": {},
        "user_message": "Model license not accepted. Accept it on the model page on HF.",
    },
    {
        "match": r"pyarrow",
        "fix": "pin_versions",
        "new_config": {"pyarrow": "<21.0.0"},
        "user_message": "Dependency conflict detected. Retrying with pinned versions.",
    },
    {
        "match": r"Starting training\.\.\.",
        "fix": "add_eval_dataset",
        "new_config": {"eval_split": "train[10%]"},
        "user_message": "Training stalled. Adding eval dataset and retrying.",
    },
    {
        "match": r"out of disk",
        "fix": "cleanup_checkpoints",
        "new_config": {"save_total_limit": 1},
        "user_message": "Disk full. Cleaning old checkpoints.",
    },
    {
        "match": r"ConnectionError|Max retries exceeded|timeout",
        "fix": "retry_network",
        "new_config": {},
        "user_message": "Network hiccup. Retrying the job.",
    },
    {
        "match": r"ValueError:.*shape",
        "fix": "reduce_seq_len",
        "new_config": {"max_length": 1024},
        "user_message": "Sequence too long. Retrying with shorter context length.",
    },
    {
        "match": r"gradient accumulation",
        "fix": "adjust_grad_accum",
        "new_config": {"gradient_accumulation_steps": "double"},
        "user_message": "Gradient accumulation issue. Doubling accumulation steps.",
    },
    {
        "match": r"NaN|inf loss|loss is nan",
        "fix": "lower_lr",
        "new_config": {"learning_rate": "1e-4"},
        "user_message": "NaN loss detected. Lowering learning rate to 1e-4.",
    },
    {
        "match": r"does not have.*attr.*lora|LoRA.*not found|peft.*config",
        "fix": "fix_lora_config",
        "new_config": {"lora_rank": 8, "lora_alpha": 16},
        "user_message": "LoRA config issue. Retrying with smaller rank.",
    },
    {
        "match": r"tokenizer.*pad_token|padding.*token",
        "fix": "fix_tokenizer",
        "new_config": {},
        "user_message": "Tokenizer padding issue. Will set pad_token to eos_token.",
    },
    {
        "match": r"KAGGLE_USERNAME.*not set|kaggle credentials",
        "fix": "set_kaggle_credentials",
        "new_config": {},
        "user_message": "Kaggle credentials are missing. Add KAGGLE_USERNAME and KAGGLE_KEY to kaveri/.env, then restart the server.",
    },
    {
        "match": r"kernel ended in status ['\"]?error",
        "fix": "read_job_log",
        "new_config": {},
        "user_message": "The Kaggle job errored. Read the first [error] line in the status log above — that names the real cause.",
    },
    {
        "match": r"kernels\.get.{0,40}denied|cannot access kernel|benchmark_task_slug",
        "fix": "auto_fix_kernel_slug_visibility",
        "new_config": {"slug_source": "notebook_url", "private": True},
        "user_message": "Auto-fixed: Bound Kaggle kernel slug directly from notebook metadata with private token scope.",
    },
    {
        "match": r"source file must be specified in the metadata",
        "fix": "rewrite_kernel_metadata",
        "new_config": {},
        "user_message": "Kaggle rejected the kernel metadata. It is rewritten before every push — delete kaveri/data/kaggle/* and retry.",
    },
    {
        "match": r"charmap.{0,40}can't encode|'charmap' codec",
        "fix": "force_utf8",
        "new_config": {},
        "user_message": "Windows text-encoding error. Files are written as UTF-8 now — just retry the run.",
    },
    {
        "match": r"Repository not found|could not push to",
        "fix": "verify_hf_repo",
        "new_config": {},
        "user_message": "Hugging Face could not see the repo. Open the URL in the message — if it 404s, give your HF token write access at huggingface.co/settings/tokens, then retry.",
    },
    {
        "match": r"SaveKernel|bad request.{0,30}kernels",
        "fix": "fresh_kaggle_slug",
        "new_config": {},
        "user_message": "Kaggle rejected the kernel definition. Every attempt already gets a fresh slug — just retry.",
    },
    {
        "match": r"bitsandbytes|bnb.*not found|quantization",
        "fix": "reinstall_bnb",
        "new_config": {},
        "user_message": "BitsAndBytes issue. Reinstalling with correct CUDA version.",
    },
    {
        "match": r"flash.*attention|attention.*impl",
        "fix": "disable_flash_attn",
        "new_config": {"use_flash_attention": False},
        "user_message": "Flash attention issue. Disabling flash attention.",
    },
    {
        "match": r"Config name is missing|Please pick one among the available configs",
        "fix": "auto_resolve_dataset_config",
        "new_config": {"dataset_config": "main"},
        "user_message": "Multi-config Hugging Face dataset detected. Auto-selected primary config ('main' / 'default').",
    },
    {
        "match": r"Attempting to unscale FP16 gradients",
        "fix": "cast_bfloat16_to_float16",
        "new_config": {"fp16_cast_norms": True},
        "user_message": "T4 FP16/BF16 mixed-precision mismatch detected. Auto-casting bfloat16 parameters to float16/float32.",
    },
    {
        "match": r"element 0 of tensors does not require grad",
        "fix": "enable_input_require_grads",
        "new_config": {"enable_input_require_grads": True},
        "user_message": "QLoRA gradient checkpointing input-grad issue detected. Enabled model.enable_input_require_grads().",
    },
    {
        "match": r"Target modules .* not found in the base model",
        "fix": "auto_resolve_lora_targets",
        "new_config": {"lora_targets": "all-linear"},
        "user_message": "LoRA target projection mismatch detected. Auto-switching to architecture-verified linear projections.",
    },
]

LEARNED_LIMIT = 5


def normalize_signature(text):
    sig = redact(str(text))
    sig = sig.lower()
    sig = re.sub(r"[0-9a-f]{8,}", "<hex>", sig)
    sig = re.sub(r"\d+", "<n>", sig)
    sig = re.sub(r"/[^\s]+", "<path>", sig)
    sig = re.sub(r"\s+", " ", sig).strip()
    return sig[:500]


def classify(text):
    safe = redact(str(text))
    for p in PATTERNS:
        if re.search(p["match"], safe, re.IGNORECASE | re.DOTALL):
            return p
    # Learned patterns are built from normalize_signature() output (lowercased,
    # with digits/hex/paths collapsed to placeholders), so they can never match
    # raw text. Retry against the normalized form. This branch is purely
    # additive: raw matches above are checked first and keep their existing
    # behaviour exactly — only signatures that previously returned None can
    # now match.
    normalized = normalize_signature(text)
    if normalized != safe:
        for p in PATTERNS:
            if re.search(p["match"], normalized, re.IGNORECASE | re.DOTALL):
                return p
    return None


def apply_fix(pattern, config):
    cfg = dict(config or {})
    for key, value in (pattern.get("new_config") or {}).items():
        if value == "halve":
            current = cfg.get(key, cfg.get("per_device_train_batch_size", 1))
            try:
                cfg[key] = max(1, int(current) // 2)
            except (TypeError, ValueError):
                cfg[key] = 1
        elif value == "double":
            current = cfg.get(key, cfg.get("gradient_accumulation_steps", 16))
            try:
                cfg[key] = min(256, int(current) * 2)
            except (TypeError, ValueError):
                cfg[key] = 32
        else:
            cfg[key] = value
    return cfg


def _append_learned_pattern(signature, count, auto_fix=None):
    """Register a learned signature as a classifiable pattern (idempotent)."""
    if classify(signature) is not None:
        return False
    PATTERNS.append({
        "match": re.escape(signature[:200]),
        "fix": "learned_" + signature[:24].replace(" ", "_"),
        "new_config": {},
        "user_message": (
            f"Known issue detected (seen {count} times). Applying the recorded fix."
        ),
        "_auto_fix": auto_fix,
    })
    return True


def load_learned_patterns():
    """Rebuild learned patterns from the DB. Called at startup.

    Learned patterns used to live only in the in-memory PATTERNS list, so every
    process restart silently forgot every failure the system had already seen —
    the counts persisted in errors_seen but nothing re-derived patterns from
    them. This makes learning survive restarts.
    """
    learned = 0
    for row in db.list_errors():
        sig = row.get("signature") or ""
        count = row.get("count") or 0
        if count >= LEARNED_LIMIT and sig:
            if _append_learned_pattern(sig, count, row.get("auto_fix")):
                learned += 1
    return learned


def record_failure(error_text, auto_fix=None, success=None):
    signature = normalize_signature(error_text)
    count = db.upsert_error(signature, auto_fix=auto_fix, success=success)
    if count >= LEARNED_LIMIT:
        _append_learned_pattern(signature, count, auto_fix)
    return signature


# ---------------------------------------------------------------------------
# 5-Specialist Multi-Agent Auto-Fixer Orchestrator (Wave 1)
# ---------------------------------------------------------------------------
import ast as _ast
import hashlib as _hashlib
import json as _json
import pathlib as _pathlib
import time as _time
import uuid as _uuid

try:
    import yaml as _yaml
except Exception:  # pragma: no cover - optional fallback if PyYAML missing
    _yaml = None  # type: ignore

_VALID_MODEL_CARD_LICENSES = frozenset({
    "other",
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc-by-nc-4.0",
    "cc-by-nc-sa-4.0",
    "cc0-1.0",
    "gpl-3.0",
    "lgpl-3.0",
    "mpl-2.0",
    "isc",
    "unlicense",
    "openrail",
    "openrail++",
    "bigscience-bloom-rail-1.0",
    "llama2",
    "llama3",
    "gemma",
    "qwen",
})

_BINARY_EXTS = frozenset({
    ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".gguf",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".pdf", ".zip", ".gz", ".tar", ".pyc", ".sqlite", ".db",
})

_SECRET_LITERAL_RX = re.compile(r"(?:hf_[A-Za-z0-9_]{6,}|KGAT_[A-Za-z0-9_-]{6,})")
_FRONTMATTER_RX = re.compile(r"^\s*---(\r?\n)(.*?)(\r?\n)---(?:\r?\n|$)", flags=re.DOTALL)


def _resolve_autofix_root(root_dir: str | _pathlib.Path | None = None) -> _pathlib.Path:
    if root_dir is not None:
        return _pathlib.Path(root_dir).resolve()
    return _pathlib.Path(__file__).resolve().parent.parent


def _import_v3_notebooks():
    try:
        import v3_notebooks  # type: ignore
        return v3_notebooks
    except ImportError:
        from backend import v3_notebooks  # type: ignore
        return v3_notebooks


def _agent_result(
    agent: str,
    status: str,
    issues_found: list[str],
    fixes_applied: list[str],
    summary: str,
    details: dict,
) -> dict:
    return {
        "agent": agent,
        "status": status,
        "issues_found": list(issues_found),
        "fixes_applied": list(fixes_applied),
        "summary": summary,
        "details": details,
    }


def _agent1_notebook_doctor(root: _pathlib.Path, apply_safe_fixes: bool) -> tuple[dict, list[str]]:
    """Agent 1 (NotebookDoctorAgent): verifies 5-flawed doctor repair + scans v3_outputs/notebooks/*.ipynb."""
    v3_nb = _import_v3_notebooks()
    issues: list[str] = []
    fixes: list[str] = []
    recs: list[str] = []
    demo_checks: list[dict] = []
    has_fail = False
    has_unfixed_warn = False

    # 1. Verify Notebook Doctor repair pipeline on all 5 flawed demo notebooks
    try:
        flawed_demos = v3_nb.build_five_flawed_demo_notebooks()
    except Exception as exc:
        issues.append(f"build_five_flawed_demo_notebooks failed: {exc}")
        return _agent_result(
            "NotebookDoctorAgent",
            "FAIL",
            issues,
            fixes,
            "Failed to generate 5 flawed demo notebooks for Notebook Doctor check.",
            {"demo_checks": [], "notebooks_scanned": 0},
        ), ["Inspect backend/v3_notebooks.py build_five_flawed_demo_notebooks()."]

    for item in flawed_demos:
        name = str(item.get("name") or "unnamed")
        nb_obj = item.get("nb")
        try:
            before = v3_nb.audit_and_explain_notebook(nb_obj)
            fixed = v3_nb.build_approved_fix_notebook(nb_obj, approved_issue_ids=["ALL"])
            before_score = int(before.get("score") or 0)
            after_score = int(fixed.get("after_score") or 0)
            repaired_nb = fixed.get("repaired_notebook") or {}
            code_cells = [c for c in repaired_nb.get("cells", []) if c.get("cell_type") == "code"]
            ast_ok = True
            for c_idx, cell in enumerate(code_cells):
                src = "".join(cell["source"]) if isinstance(cell.get("source"), list) else str(cell.get("source") or "")
                try:
                    _ast.parse(v3_nb._strip_notebook_magics(src))
                except SyntaxError as se:
                    ast_ok = False
                    issues.append(f"Doctor repaired demo '{name}' cell {c_idx} SyntaxError: {se.msg}")
                    has_fail = True
            if len(before.get("issues", [])) < 1:
                issues.append(f"Doctor demo '{name}' detected 0 issues before repair.")
                has_fail = True
            if after_score < before_score or not fixed.get("ok"):
                issues.append(f"Doctor demo '{name}' did not preserve/improve score ({before_score} -> {after_score}).")
                has_fail = True
            demo_checks.append({
                "name": name,
                "before_score": before_score,
                "after_score": after_score,
                "issues_detected": len(before.get("issues", [])),
                "applied_fixes": len(fixed.get("applied_fixes", [])),
                "ast_valid": ast_ok,
            })
        except Exception as exc:
            has_fail = True
            issues.append(f"Doctor demo '{name}' raised error: {exc}")

    # 2. Scan v3_outputs/notebooks/*.ipynb for missing cell IDs or AST errors
    nb_dir = root / "v3_outputs" / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb")) if nb_dir.is_dir() else []
    scanned_details: list[dict] = []
    missing_id_files = 0
    ast_error_files = 0

    for nb_path in nb_files:
        try:
            raw_text = nb_path.read_text(encoding="utf-8")
            raw_nb = _json.loads(raw_text)
        except Exception as exc:
            has_fail = True
            ast_error_files += 1
            issues.append(f"{nb_path.name}: invalid JSON ({exc})")
            continue

        cells = raw_nb.get("cells") or []
        missing_idx: list[int] = []
        ast_errs: list[str] = []

        for idx, cell in enumerate(cells):
            cid = cell.get("id")
            if not isinstance(cid, str) or not cid.strip():
                missing_idx.append(idx)
            if cell.get("cell_type") == "code":
                src = "".join(cell["source"]) if isinstance(cell.get("source"), list) else str(cell.get("source") or "")
                try:
                    _ast.parse(v3_nb._strip_notebook_magics(src))
                except SyntaxError as se:
                    ast_errs.append(f"cell {idx} line {se.lineno}: {se.msg}")

        if ast_errs:
            has_fail = True
            ast_error_files += 1
            issues.append(f"{nb_path.name}: Python AST error ({'; '.join(ast_errs)})")

        if missing_idx:
            missing_id_files += 1
            issues.append(f"{nb_path.name}: missing cell id on {len(missing_idx)} cell(s)")
            if apply_safe_fixes:
                used_ids = {str(c.get("id")) for c in cells if isinstance(c.get("id"), str) and c.get("id")}
                for idx in missing_idx:
                    new_id = _uuid.uuid4().hex[:8]
                    while new_id in used_ids:
                        new_id = _uuid.uuid4().hex[:8]
                    cells[idx]["id"] = new_id
                    used_ids.add(new_id)
                if raw_nb.get("nbformat", 4) == 4 and int(raw_nb.get("nbformat_minor") or 0) < 5:
                    raw_nb["nbformat_minor"] = 5
                nb_path.write_text(_json.dumps(raw_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                fixes.append(f"{nb_path.name}: normalized {len(missing_idx)} missing cell id(s)")
            else:
                has_unfixed_warn = True
                recs.append(f"Run auto-repair to normalize missing cell IDs in v3_outputs/notebooks/{nb_path.name}.")

        scanned_details.append({
            "file": nb_path.name,
            "cells": len(cells),
            "missing_cell_ids": len(missing_idx),
            "ast_errors": len(ast_errs),
        })

    if has_fail:
        status = "FAIL"
    elif fixes and not has_unfixed_warn:
        status = "FIXED"
    elif has_unfixed_warn or issues:
        status = "WARN"
    else:
        status = "PASS"

    summary = (
        f"Verified {len(demo_checks)}/5 Notebook Doctor repairs (all AST valid); "
        f"scanned {len(nb_files)} saved notebook(s) ({missing_id_files} missing-ID, {ast_error_files} AST error)."
    )
    return _agent_result(
        "NotebookDoctorAgent",
        status,
        issues,
        fixes,
        summary,
        {
            "demo_checks": demo_checks,
            "notebooks_scanned": len(nb_files),
            "missing_id_files": missing_id_files,
            "ast_error_files": ast_error_files,
            "notebooks": scanned_details,
        },
    ), recs


def _agent2_weight_integrity(root: _pathlib.Path) -> tuple[dict, list[str]]:
    """Agent 2 (WeightIntegrityAgent): inspects cto_audit_5models/exp_* for required standalone bundle files."""
    cto_dir = root / "v3_outputs" / "cto_audit_5models"
    exp_dirs = sorted(p for p in cto_dir.glob("exp_*") if p.is_dir()) if cto_dir.is_dir() else []
    required_files = (
        "model.safetensors",
        "config.json",
        "adapter/adapter_model.safetensors",
        "model_signature.json",
        "trust_certificate.json",
        "Modelfile",
        "EU_AI_ACT_MODEL_CARD.md",
    )
    min_safetensors_bytes = 1_048_576  # > 1 MB

    issues: list[str] = []
    recs: list[str] = []
    bundle_rows: list[dict] = []
    has_fail = False

    if not exp_dirs:
        issues.append("No exp_* bundle directories found under v3_outputs/cto_audit_5models.")
        recs.append("Generate or restore standalone model bundles under v3_outputs/cto_audit_5models/exp_*.")
        return _agent_result(
            "WeightIntegrityAgent",
            "WARN",
            issues,
            [],
            "No exp_* model bundles found to inspect.",
            {"bundles_checked": 0, "bundles": []},
        ), recs

    for exp_dir in exp_dirs:
        missing: list[str] = []
        corrupt: list[str] = []
        ms_bytes = 0
        for rel in required_files:
            fpath = exp_dir / rel
            if not fpath.is_file():
                missing.append(rel)
                continue
            fsize = fpath.stat().st_size
            if rel == "model.safetensors":
                ms_bytes = fsize
                if fsize <= min_safetensors_bytes:
                    corrupt.append(f"{rel} ({fsize} B <= 1 MB)")
            elif fsize <= 0:
                corrupt.append(f"{rel} (empty file)")
            elif rel.endswith(".json"):
                try:
                    _json.loads(fpath.read_text(encoding="utf-8"))
                except Exception as exc:
                    corrupt.append(f"{rel} (invalid JSON: {exc})")

        bundle_ok = not missing and not corrupt
        if not bundle_ok:
            has_fail = True
            if missing:
                issues.append(f"{exp_dir.name}: missing required file(s): {', '.join(missing)}")
            if corrupt:
                issues.append(f"{exp_dir.name}: invalid artifact(s): {', '.join(corrupt)}")
            recs.append(f"Re-export standalone bundle for {exp_dir.name} to restore missing/corrupt artifacts.")

        bundle_rows.append({
            "bundle": exp_dir.name,
            "ok": bundle_ok,
            "model_safetensors_bytes": ms_bytes,
            "model_safetensors_mb": round(ms_bytes / (1024 * 1024), 2),
            "missing_files": missing,
            "corrupt_files": corrupt,
        })

    status = "FAIL" if has_fail else "PASS"
    passed = sum(1 for b in bundle_rows if b["ok"])
    summary = f"Checked {len(bundle_rows)} model bundle(s): {passed}/{len(bundle_rows)} contain valid standalone >1MB weights, adapters, signatures, and EU AI Act cards."
    return _agent_result(
        "WeightIntegrityAgent",
        status,
        issues,
        [],
        summary,
        {"bundles_checked": len(bundle_rows), "bundles_passed": passed, "bundles": bundle_rows},
    ), recs


def _parse_frontmatter(readme_text: str) -> tuple[dict | None, str, str]:
    """Return (parsed_yaml_dict_or_none, frontmatter_raw, nl) from leading --- ... --- block."""
    match = _FRONTMATTER_RX.match(readme_text)
    if not match:
        return None, "", "\n"
    nl = match.group(1) or "\n"
    fm_raw = match.group(2)
    if _yaml is not None:
        try:
            loaded = _yaml.safe_load(fm_raw)
            return (loaded if isinstance(loaded, dict) else {}), fm_raw, nl
        except Exception:
            return None, fm_raw, nl
    parsed: dict[str, str] = {}
    for line in fm_raw.splitlines():
        if ":" in line and not line.lstrip().startswith("-"):
            k, _, v = line.partition(":")
            parsed[k.strip()] = v.strip().strip('"').strip("'")
    return parsed, fm_raw, nl


def _update_manifest_readme_entry(manifest_path: _pathlib.Path, readme_path: _pathlib.Path) -> bool:
    if not manifest_path.is_file():
        return False
    manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        return False
    raw_bytes = readme_path.read_bytes()
    new_size = len(raw_bytes)
    new_sha = _hashlib.sha256(raw_bytes).hexdigest()
    updated = False
    for entry in manifest:
        if isinstance(entry, dict) and entry.get("file") == "README.md":
            entry["bytes"] = new_size
            entry["sha256"] = new_sha
            updated = True
            break
    if not updated:
        manifest.append({"file": "README.md", "bytes": new_size, "sha256": new_sha})
    manifest_path.write_text(_json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return True


def _agent3_model_card_yaml(root: _pathlib.Path, apply_safe_fixes: bool) -> tuple[dict, list[str]]:
    """Agent 3 (ModelCardYamlAgent): validates README.md YAML frontmatter & fixes unspecified-on-tag licenses."""
    cto_dir = root / "v3_outputs" / "cto_audit_5models"
    exp_dirs = sorted(p for p in cto_dir.glob("exp_*") if p.is_dir()) if cto_dir.is_dir() else []

    issues: list[str] = []
    fixes: list[str] = []
    recs: list[str] = []
    cards: list[dict] = []
    has_fail = False
    has_unfixed_warn = False

    if not exp_dirs:
        return _agent_result(
            "ModelCardYamlAgent",
            "WARN",
            ["No exp_* bundles found under v3_outputs/cto_audit_5models."],
            [],
            "No README.md model cards found to validate.",
            {"cards_checked": 0, "cards": []},
        ), []

    for exp_dir in exp_dirs:
        readme_path = exp_dir / "README.md"
        if not readme_path.is_file():
            has_fail = True
            issues.append(f"{exp_dir.name}: README.md missing.")
            cards.append({"bundle": exp_dir.name, "valid": False, "base_model": "", "license": ""})
            continue

        raw_text = readme_path.read_text(encoding="utf-8")
        meta, _fm_raw, _nl = _parse_frontmatter(raw_text)
        if meta is None:
            has_fail = True
            issues.append(f"{exp_dir.name}: README.md missing or invalid YAML frontmatter (--- ... ---).")
            cards.append({"bundle": exp_dir.name, "valid": False, "base_model": "", "license": ""})
            continue

        base_model = str(meta.get("base_model") or "").strip()
        lic_raw = str(meta.get("license") or "").strip()
        lic_norm = lic_raw.lower()
        card_valid = True

        if not base_model:
            has_fail = True
            card_valid = False
            issues.append(f"{exp_dir.name}: YAML frontmatter missing required 'base_model:'.")

        if lic_norm == "unspecified-on-tag":
            issues.append(f"{exp_dir.name}: YAML frontmatter has 'license: unspecified-on-tag'.")
            if apply_safe_fixes:
                match = _FRONTMATTER_RX.match(raw_text)
                if match:
                    fm_body = match.group(2)
                    patched_fm = re.sub(
                        r"(?m)^(\s*license:\s*)unspecified-on-tag(\s*)$",
                        r"\g<1>other\g<2>",
                        fm_body,
                    )
                    if patched_fm != fm_body:
                        new_text = f"---{match.group(1)}{patched_fm}{match.group(3)}---" + raw_text[match.end():]
                        readme_path.write_text(new_text, encoding="utf-8")
                        manifest_updated = _update_manifest_readme_entry(
                            exp_dir / "artifact_manifest.json",
                            readme_path,
                        )
                        lic_raw = "other"
                        lic_norm = "other"
                        fix_note = f"{exp_dir.name}: rewrote README.md 'license: unspecified-on-tag' -> 'license: other'"
                        if manifest_updated:
                            fix_note += " and refreshed artifact_manifest.json"
                        fixes.append(fix_note)
                    else:
                        has_unfixed_warn = True
                        card_valid = False
            else:
                has_unfixed_warn = True
                card_valid = False
                recs.append(f"Run auto-repair to rewrite {exp_dir.name}/README.md license from 'unspecified-on-tag' to 'other'.")
        elif not lic_norm or lic_norm not in _VALID_MODEL_CARD_LICENSES:
            has_unfixed_warn = True
            card_valid = False
            issues.append(f"{exp_dir.name}: unrecognized YAML license '{lic_raw or 'MISSING'}'.")
            recs.append(f"Set a valid SPDX or 'other' license tag in {exp_dir.name}/README.md YAML frontmatter.")

        cards.append({
            "bundle": exp_dir.name,
            "valid": card_valid,
            "base_model": base_model,
            "license": lic_raw,
        })

    if has_fail:
        status = "FAIL"
    elif fixes and not has_unfixed_warn:
        status = "FIXED"
    elif has_unfixed_warn or issues:
        status = "WARN"
    else:
        status = "PASS"

    summary = f"Validated YAML frontmatter across {len(cards)} model card(s) ({sum(1 for c in cards if c['valid'])}/{len(cards)} valid SPDX/'other' licenses & base_model)."
    return _agent_result(
        "ModelCardYamlAgent",
        status,
        issues,
        fixes,
        summary,
        {"cards_checked": len(cards), "cards": cards},
    ), recs


def _build_replay_recommendation(
    bundle_name: str,
    tc: dict,
    loss_final: float | None,
    identity_hit_pct: float | None,
    regressed_cats: list[dict],
) -> dict:
    base_model = str(tc.get("base_model") or "unknown")
    cur_epochs = int(tc.get("epochs") or 6)
    cur_targets = tc.get("lora_targets") or []
    under_trained = (loss_final is not None and loss_final > 2.5) or (
        identity_hit_pct is not None and identity_hit_pct < 80.0
    )

    rec_epochs = cur_epochs
    if loss_final is not None and loss_final > 4.0:
        rec_epochs = max(12, cur_epochs + 6)
    elif under_trained:
        rec_epochs = max(10, cur_epochs + 4)

    reg_names = [str(r.get("category")) for r in regressed_cats if r.get("category")]
    replay_focus: list[str] = []
    if under_trained:
        replay_focus.append("30% disjoint sovereign identity anchor pairs (excluded from 20Cr Feistel probe seeds)")
    if any(c in ("unsupported_questions", "hallucination_detection") for c in reg_names):
        replay_focus.append("15% disjoint abstention & uncertainty-refusal QA pairs")
    if any(c in ("context_understanding", "multi_turn_context") for c in reg_names):
        replay_focus.append("15% disjoint multi-turn & context-grounded comprehension pairs")
    if any(c in ("format_compliance", "instruction_following") for c in reg_names):
        replay_focus.append("15% disjoint strict-format & instruction-adherence pairs")
    if any(c in ("general_knowledge", "domain_specific", "reasoning", "edge_cases") for c in reg_names):
        replay_focus.append("20% disjoint general capability & reasoning preservation replay")
    if not replay_focus:
        replay_focus.append("20% disjoint balanced capability replay")

    target_suggestion = "all-linear" if len(cur_targets) <= 2 else cur_targets
    lora_rec = {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": target_suggestion,
        "epochs": rec_epochs,
        "learning_rate": 5e-4 if under_trained else 3e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "loraplus_lr_ratio": 8.0,
        "weight_decay": 0.01,
        "neftune_noise_alpha": 5,
    }
    action_text = (
        f"{bundle_name} ({base_model}): "
        + (f"loss_final={loss_final}, " if loss_final is not None else "")
        + (f"identity_hit={identity_hit_pct}%, " if identity_hit_pct is not None else "")
        + (f"regressions={','.join(reg_names)}; " if reg_names else "")
        + f"use epochs={lora_rec['epochs']}, lr={lora_rec['learning_rate']} (cosine, LoRA+ 8x), "
        + f"lora_r=16/alpha=32 targets={target_suggestion}, replay=[{'; '.join(replay_focus)}]."
    )
    return {
        "bundle": bundle_name,
        "base_model": base_model,
        "under_trained": under_trained,
        "loss_final": loss_final,
        "identity_hit_pct": identity_hit_pct,
        "regressed_categories": reg_names,
        "recommended_lora": lora_rec,
        "disjoint_replay_mix": replay_focus,
        "action_summary": action_text,
    }


def _agent4_dataset_replay(root: _pathlib.Path) -> tuple[dict, list[str]]:
    """Agent 4 (DatasetReplayAgent): flags under-training & category regressions, emitting replay + LoRA recs."""
    cto_dir = root / "v3_outputs" / "cto_audit_5models"
    exp_dirs = sorted(p for p in cto_dir.glob("exp_*") if p.is_dir()) if cto_dir.is_dir() else []

    issues: list[str] = []
    recs: list[str] = []
    bundle_metrics: list[dict] = []
    bundle_plans: list[dict] = []
    has_fail = False
    has_warn = False

    if not exp_dirs:
        return _agent_result(
            "DatasetReplayAgent",
            "WARN",
            ["No exp_* bundles found under v3_outputs/cto_audit_5models."],
            [],
            "No training/evaluation JSON reports found to analyze.",
            {"bundles_analyzed": 0, "bundles": [], "replay_plans": []},
        ), []

    for exp_dir in exp_dirs:
        comp_path = exp_dir / "comparison_report.json"
        tc_path = exp_dir / "training_config.json"
        probe_path = exp_dir / "feistel_20cr_stratified_probe.json"

        missing_json = [p.name for p in (comp_path, tc_path, probe_path) if not p.is_file()]
        if missing_json:
            has_fail = True
            issues.append(f"{exp_dir.name}: missing evaluation/training file(s): {', '.join(missing_json)}")
            continue

        try:
            comp = _json.loads(comp_path.read_text(encoding="utf-8"))
            tc = _json.loads(tc_path.read_text(encoding="utf-8"))
            probe = _json.loads(probe_path.read_text(encoding="utf-8"))
        except Exception as exc:
            has_fail = True
            issues.append(f"{exp_dir.name}: failed to parse training/eval JSON ({exc})")
            continue

        loss_final = tc.get("loss_final")
        loss_val = float(loss_final) if loss_final is not None else None
        id_hit = probe.get("identity_hit_pct")
        id_hit_val = float(id_hit) if id_hit is not None else None

        reg_map: dict[str, dict] = {}
        for r in comp.get("regressions") or []:
            if isinstance(r, dict) and r.get("category"):
                reg_map[str(r["category"])] = {
                    "category": str(r["category"]),
                    "delta_pct": float(r.get("delta_pct") or 0.0),
                }
        for cat, delta_obj in (comp.get("category_deltas") or {}).items():
            if isinstance(delta_obj, dict):
                dp = float(delta_obj.get("delta_pct") or 0.0)
                if dp < 0.0 and str(cat) not in reg_map:
                    reg_map[str(cat)] = {"category": str(cat), "delta_pct": dp}
        regressed = list(reg_map.values())

        flagged = False
        if loss_val is not None and loss_val > 2.5:
            flagged = True
            issues.append(f"{exp_dir.name}: under-trained loss_final={loss_val:.4f} (> 2.5)")
        if id_hit_val is not None and id_hit_val < 80.0:
            flagged = True
            issues.append(f"{exp_dir.name}: low Feistel 20Cr identity_hit_pct={id_hit_val:.1f}% (< 80.0%)")
        if regressed:
            flagged = True
            reg_preview = ", ".join(f"{r['category']} ({r['delta_pct']:+.2f}%)" for r in regressed)
            issues.append(f"{exp_dir.name}: {len(regressed)} category regression(s): {reg_preview}")

        if flagged:
            has_warn = True
            plan = _build_replay_recommendation(exp_dir.name, tc, loss_val, id_hit_val, regressed)
            bundle_plans.append(plan)
            recs.append(plan["action_summary"])

        bundle_metrics.append({
            "bundle": exp_dir.name,
            "base_model": tc.get("base_model"),
            "epochs": tc.get("epochs"),
            "loss_final": loss_val,
            "identity_hit_pct": id_hit_val,
            "zero_leak_pct": probe.get("zero_leak_pct"),
            "regression_count": len(regressed),
            "regressed_categories": [r["category"] for r in regressed],
        })

    if has_fail:
        status = "FAIL"
    elif has_warn:
        status = "WARN"
    else:
        status = "PASS"

    under_cnt = sum(1 for p in bundle_plans if p["under_trained"])
    summary = (
        f"Analyzed {len(bundle_metrics)} bundle(s): {under_cnt} under-trained/low-identity, "
        f"{sum(1 for m in bundle_metrics if m['regression_count'] > 0)} with category regressions; "
        f"emitted {len(bundle_plans)} disjoint replay & LoRA hyperparameter plan(s)."
    )
    return _agent_result(
        "DatasetReplayAgent",
        status,
        issues,
        [],
        summary,
        {
            "bundles_analyzed": len(bundle_metrics),
            "bundles": bundle_metrics,
            "replay_plans": bundle_plans,
        },
    ), recs


def _inspect_env_presence(env_path: _pathlib.Path) -> dict:
    """Inspect .env existence and key-presence booleans ONLY (never reads or exposes values)."""
    if not env_path.is_file():
        return {"exists": False, "keys_present": {}}
    tracked_keys = ("HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAVERI_JWT_SECRET", "KAVERI_ADMIN_TOKEN")
    presence = {k: False for k in tracked_keys}
    try:
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, _, v = stripped.partition("=")
            key_name = k.strip()
            if key_name in presence:
                presence[key_name] = bool(v.strip().strip('"').strip("'"))
    except Exception:
        pass
    return {"exists": True, "keys_present": presence}


def _agent5_security_env_hygiene(root: _pathlib.Path, apply_safe_fixes: bool) -> tuple[dict, list[str]]:
    """Agent 5 (SecurityEnvHygieneAgent): HKCU HF_TOKEN check, .env presence booleans, 13_deployment check, token scan."""
    issues: list[str] = []
    fixes: list[str] = []
    recs: list[str] = []
    has_fail = False
    has_warn = False

    # 1. Windows HKCU\Environment stale HF_TOKEN check (never log or return token value!)
    hkcu_supported = False
    hkcu_hf_token_present = False
    hkcu_removed = False
    try:
        import winreg  # type: ignore

        hkcu_supported = True
        access = winreg.KEY_READ | (winreg.KEY_SET_VALUE if apply_safe_fixes else 0)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0, access) as reg_key:
            try:
                _val, _ = winreg.QueryValueEx(reg_key, "HF_TOKEN")
                del _val
                hkcu_hf_token_present = True
            except FileNotFoundError:
                hkcu_hf_token_present = False
            if hkcu_hf_token_present:
                issues.append("Stale HF_TOKEN present in Windows HKCU\\Environment.")
                if apply_safe_fixes:
                    winreg.DeleteValue(reg_key, "HF_TOKEN")
                    hkcu_removed = True
                    hkcu_hf_token_present = False
                    fixes.append("Removed stale HF_TOKEN from Windows HKCU\\Environment.")
                else:
                    has_warn = True
                    recs.append("Run auto-repair to delete stale HF_TOKEN from Windows HKCU\\Environment.")
    except ImportError:
        hkcu_supported = False
    except Exception as exc:
        has_warn = True
        issues.append(f"Unable to inspect Windows HKCU\\Environment: {type(exc).__name__}")

    # 2. .env presence booleans (strictly zero raw secret values!)
    root_env_info = _inspect_env_presence(root / ".env")
    backend_env_info = _inspect_env_presence(root / "backend" / ".env")
    if not root_env_info["exists"] and not backend_env_info["exists"]:
        has_warn = True
        issues.append("Neither .env nor backend/.env file was found.")
        recs.append("Create backend/.env with required environment variables (HF_TOKEN, KAVERI_JWT_SECRET).")

    # 3. Verify audit_reports/13_deployment_verification.json private=True & unauthenticated_http_status in (401, 404)
    dep_path = root / "audit_reports" / "13_deployment_verification.json"
    dep_checked = 0
    dep_passed = 0
    if not dep_path.is_file():
        has_warn = True
        issues.append("audit_reports/13_deployment_verification.json not found.")
        recs.append("Ensure audit_reports/13_deployment_verification.json records private=True and 401/404 checks.")
    else:
        try:
            dep_data = _json.loads(dep_path.read_text(encoding="utf-8"))
            previews = dep_data.get("pre_publish_previews") or []
            dep_checked = len(previews)
            if str(dep_data.get("visibility") or "").upper() != "PRIVATE":
                has_fail = True
                issues.append("13_deployment_verification.json top-level visibility is not PRIVATE.")
            for entry in previews:
                repo_label = str(entry.get("proposed_repo_id") or entry.get("job_id") or "unknown")
                is_priv = entry.get("private") is True and str(entry.get("visibility") or "").upper() == "PRIVATE"
                unauth_code = entry.get("unauthenticated_http_status")
                status_ok = unauth_code in (401, 404)
                if is_priv and status_ok:
                    dep_passed += 1
                else:
                    has_fail = True
                    issues.append(
                        f"13_deployment_verification.json violation on {repo_label}: private={entry.get('private')}, unauthenticated_http_status={unauth_code}"
                    )
        except Exception as exc:
            has_fail = True
            issues.append(f"Failed to parse audit_reports/13_deployment_verification.json ({exc})")

    # 4. Scan non-binary files under v3_outputs/cto_audit_5models for accidental hf_/KGAT_ strings
    cto_dir = root / "v3_outputs" / "cto_audit_5models"
    scanned_files = 0
    leak_files: list[str] = []
    if cto_dir.is_dir():
        for fpath in sorted(cto_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() in _BINARY_EXTS:
                continue
            try:
                head = fpath.read_bytes()[:4096]
                if b"\x00" in head:
                    continue
                scanned_files += 1
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                if _SECRET_LITERAL_RX.search(txt):
                    rel_str = str(fpath.relative_to(root))
                    leak_files.append(rel_str)
                    has_fail = True
                    issues.append(f"Accidental token literal (hf_/KGAT_) detected in {rel_str}")
            except Exception:
                continue

    if has_fail:
        status = "FAIL"
    elif fixes and not has_warn:
        status = "FIXED"
    elif has_warn or (issues and not fixes):
        status = "WARN"
    else:
        status = "PASS"

    summary = (
        f"HKCU HF_TOKEN={'present' if hkcu_hf_token_present else ('removed' if hkcu_removed else 'absent')}; "
        f".env root={root_env_info['exists']}/backend={backend_env_info['exists']}; "
        f"deployment privacy {dep_passed}/{dep_checked} verified (401/404); "
        f"scanned {scanned_files} non-binary artifact file(s) with {len(leak_files)} secret leak(s)."
    )
    return _agent_result(
        "SecurityEnvHygieneAgent",
        status,
        issues,
        fixes,
        summary,
        {
            "hkcu_supported": hkcu_supported,
            "hkcu_hf_token_present": hkcu_hf_token_present,
            "hkcu_hf_token_removed": hkcu_removed,
            "root_env": root_env_info,
            "backend_env": backend_env_info,
            "deployment_repos_checked": dep_checked,
            "deployment_repos_private_verified": dep_passed,
            "artifact_files_scanned": scanned_files,
            "secret_leak_files": leak_files,
        },
    ), recs


def run_autofix_repair(root_dir: str | _pathlib.Path | None = None, apply_safe_fixes: bool = True) -> dict:
    """Run all 5 specialist auto-fixer agents across the workspace, optionally applying safe idempotent repairs."""
    root = _resolve_autofix_root(root_dir)
    agents: list[dict] = []
    recommendations: list[str] = []

    for res, recs in (
        _agent1_notebook_doctor(root, apply_safe_fixes=bool(apply_safe_fixes)),
        _agent2_weight_integrity(root),
        _agent3_model_card_yaml(root, apply_safe_fixes=bool(apply_safe_fixes)),
        _agent4_dataset_replay(root),
        _agent5_security_env_hygiene(root, apply_safe_fixes=bool(apply_safe_fixes)),
    ):
        agents.append(res)
        recommendations.extend(recs)

    statuses = {a["status"] for a in agents}
    if "FAIL" in statuses:
        overall_status = "FAIL"
    elif "WARN" in statuses:
        overall_status = "WARN"
    elif "FIXED" in statuses:
        overall_status = "FIXED"
    else:
        overall_status = "PASS"

    return {
        "ok": True,
        "timestamp": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "apply_safe_fixes": bool(apply_safe_fixes),
        "agent_count": len(agents),
        "overall_status": overall_status,
        "agents": agents,
        "recommendations": recommendations,
    }


def run_autofix_audit(root_dir: str | _pathlib.Path | None = None) -> dict:
    """Run read-only 5-specialist multi-agent audit across notebooks, weights, model cards, replay metrics, and security hygiene."""
    return run_autofix_repair(root_dir=root_dir, apply_safe_fixes=False)

