"""Adapter safety: validate and sanitise a PEFT/LoRA adapter directory before it enters the backend.

Threats addressed (all original code, no third-party code copied):
  * Non-standard keys in ``adapter_config.json`` (e.g. keys injected by patched trainers).
  * ``base_model_name_or_path`` pointing at a non-canonical repo (e.g. ``unsloth/*`` mirror or a local path),
    which lets a vanilla PEFT loader silently load the wrong base weights.
  * Pickle-based weight formats (``.bin`` / ``.pt`` / ``.pkl`` / ``.ckpt``), which can execute code on load.

Only ``adapter_model.safetensors`` is accepted. The SHA-256 of the weights is returned so it can be bound
into a Trust Certificate (``adapter_sha256``).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

CONFIG_NAME = "adapter_config.json"
ORIGINAL_CONFIG_NAME = "adapter_config.original.json"
WEIGHTS_NAME = "adapter_model.safetensors"

# Explicit allowlist of LoRA adapter_config.json keys. Anything else is stripped (and reported).
ALLOWED_CONFIG_KEYS = frozenset(
    {
        "peft_type", "task_type", "auto_mapping", "base_model_name_or_path", "revision", "inference_mode",
        "r", "target_modules", "exclude_modules", "lora_alpha", "lora_dropout", "fan_in_fan_out", "bias",
        "use_rslora", "modules_to_save", "init_lora_weights", "layers_to_transform", "layers_pattern",
        "rank_pattern", "alpha_pattern", "megatron_config", "megatron_core", "loftq_config",
        "use_dora", "layer_replication", "runtime_config", "lora_bias", "target_parameters",
        "trainable_token_indices", "eva_config", "corda_config", "lora_ga_config",
        "peft_version", "alora_invocation_tokens", "arrow_config", "ensure_weight_tying",
        "monteclora_config", "qalora_group_size", "use_bdlora", "use_qalora", "velora_config",
    }
)

UNSAFE_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")


class AdapterSafetyError(ValueError):
    """Raised when an adapter directory cannot be made safe."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def inspect_adapter(adapter_dir: str | Path, canonical_base_model: str) -> dict[str, Any]:
    """Read-only inspection. Returns a report with ``ok`` and the list of ``problems``."""
    d = Path(adapter_dir)
    problems: list[str] = []
    report: dict[str, Any] = {
        "adapter_dir": str(d),
        "canonical_base_model": canonical_base_model,
        "unknown_config_keys": [],
        "base_path_found": None,
        "base_path_canonical": None,
        "unsafe_weight_files": [],
        "weights_sha256": None,
        "problems": problems,
    }
    if not d.is_dir():
        problems.append("adapter_dir_missing")
        report["ok"] = False
        return report

    unsafe = sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in UNSAFE_WEIGHT_SUFFIXES)
    report["unsafe_weight_files"] = unsafe
    if unsafe:
        problems.append("unsafe_pickle_weight_files_present")

    weights = d / WEIGHTS_NAME
    if not weights.is_file():
        problems.append("safetensors_weights_missing")
    else:
        report["weights_sha256"] = sha256_file(weights)

    cfg_path = d / CONFIG_NAME
    if not cfg_path.is_file():
        problems.append("adapter_config_missing")
    else:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                raise ValueError("config is not a JSON object")
        except Exception:
            problems.append("adapter_config_malformed")
            cfg = {}
        report["unknown_config_keys"] = sorted(k for k in cfg if k not in ALLOWED_CONFIG_KEYS)
        report["base_path_found"] = cfg.get("base_model_name_or_path")
        report["base_path_canonical"] = cfg.get("base_model_name_or_path") == canonical_base_model
        if report["unknown_config_keys"]:
            problems.append("unknown_config_keys_present")
        if not report["base_path_canonical"]:
            problems.append("base_model_path_not_canonical")
        if cfg and cfg.get("peft_type") != "LORA":
            problems.append("peft_type_not_lora")

    report["ok"] = not problems
    return report


def sanitise_adapter(adapter_dir: str | Path, canonical_base_model: str, *, keep_original: bool = True) -> dict[str, Any]:
    """Strip non-allowlisted keys and force the canonical base path. Refuses unsafe weight formats.

    Idempotent. The original config is preserved as ``adapter_config.original.json`` the first time it is changed,
    so the change is auditable. Raises :class:`AdapterSafetyError` for problems that cannot be repaired
    (missing/ pickle weights, malformed config, non-LoRA adapter).
    """
    before = inspect_adapter(adapter_dir, canonical_base_model)
    unrepairable = {
        "adapter_dir_missing", "unsafe_pickle_weight_files_present", "safetensors_weights_missing",
        "adapter_config_missing", "adapter_config_malformed", "peft_type_not_lora",
    }
    blocking = [p for p in before["problems"] if p in unrepairable]
    if blocking:
        raise AdapterSafetyError(f"adapter rejected: {', '.join(blocking)}")

    d = Path(adapter_dir)
    cfg_path = d / CONFIG_NAME
    changed = bool(before["unknown_config_keys"]) or not before["base_path_canonical"]
    if changed:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        original = d / ORIGINAL_CONFIG_NAME
        if keep_original and not original.exists():
            shutil.copy2(cfg_path, original)
        clean = {k: v for k, v in cfg.items() if k in ALLOWED_CONFIG_KEYS}
        clean["base_model_name_or_path"] = canonical_base_model
        cfg_path.write_text(json.dumps(clean, indent=2, sort_keys=True), encoding="utf-8")

    after = inspect_adapter(adapter_dir, canonical_base_model)
    if not after["ok"]:
        raise AdapterSafetyError(f"adapter still unsafe after sanitisation: {', '.join(after['problems'])}")
    return {
        "sanitised": changed,
        "stripped_keys": before["unknown_config_keys"],
        "base_path_before": before["base_path_found"],
        "base_path_after": canonical_base_model,
        "adapter_sha256": after["weights_sha256"],
    }


def require_safe_adapter(adapter_dir: str | Path, canonical_base_model: str) -> str:
    """Strict gate for the backend load path: raises unless the adapter is already clean. Returns weights SHA-256."""
    rep = inspect_adapter(adapter_dir, canonical_base_model)
    if not rep["ok"]:
        raise AdapterSafetyError(f"adapter rejected: {', '.join(rep['problems'])}")
    return str(rep["weights_sha256"])
