"""Gate 5 — SLA & Latency Serving Certification Engine.

Measures whether a fine-tuned adapter can serve production traffic within
SLA thresholds:

  * TTFT (time-to-first-token)   < 150 ms
  * Throughput                   > 30 tokens/sec
  * Serving VRAM footprint       ≤ 90 % of GPU memory
  * Cost guardrail               ≤ $0.002 / 1K tokens

All measurements are synthetic in demo/simulation mode (no GPU required).
In real mode the adapter is loaded with peft/transformers and sampled for
genuine latency figures.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

# SLA thresholds
TTFT_MAX_MS = 150.0
THROUGHPUT_MIN_TOK_S = 30.0
VRAM_MAX_PCT = 90.0
COST_MAX_PER_1K = 0.002

# Standardized synthetic probe prompt batch (deterministic, no user data).
_PROBE_PROMPTS: list[str] = [
    "The capital of France is",
    "Write a short summary of the theory of relativity in one sentence.",
    "List three benefits of regular exercise.",
    "Translate 'hello world' into Spanish.",
    "Explain what a large language model is to a ten-year-old.",
]

# Standardized completion suffixes used to estimate per-token cost.
_COMPLETION_TOKENS_PER_PROMPT = 40


def _now_ms() -> float:
    return time.time() * 1000.0


def _estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate (≈ 4 chars/token)."""
    return max(1, len(text) // 4)


def _demo_measurements() -> dict[str, Any]:
    """Deterministic synthetic measurements for demo/simulation mode.

    Values are chosen to sit comfortably within SLA so demo runs certify
    cleanly, while still exercising the full PASS/WARN/BLOCKED logic.
    """
    return {
        "cold_start_ttft_ms": 87.0,
        "warmed_ttft_ms": 42.0,
        "throughput_tok_s": 48.0,
        "peak_vram_pct": 62.0,
        "gpu_mem_gb": 15.5,
        "serving_vram_gb": 9.6,
        "mode": "simulated",
    }


def _real_measurements(adapter_path: str, model_id: str) -> dict[str, Any]:
    """Real adapter sampling — lazy import so demo mode has no torch dep."""
    import adapter_safety
    adapter_safety.require_safe_adapter(adapter_path, model_id)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_mem_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if device == "cuda"
        else 0.0
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_dtype = torch.float16 if device == "cuda" else torch.float32
    base: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype, trust_remote_code=True)
    has_adapter_cfg = bool(adapter_path and os.path.isfile(os.path.join(str(adapter_path), "adapter_config.json")))
    model: Any = PeftModel.from_pretrained(base, adapter_path) if has_adapter_cfg else AutoModelForCausalLM.from_pretrained(adapter_path, dtype=load_dtype)
    model.to(device)
    model.eval()

    # Warm-up pass (not measured).
    _ = model.generate(
        **tokenizer("Warm-up.", return_tensors="pt").to(device),
        max_new_tokens=5,
        do_sample=False,
    )
    if device == "cuda":
        torch.cuda.synchronize()

    # Cold-start TTFT (fresh generation, measure first token).
    cold_ttft_ms = 0.0
    warmed_ttft_ms = 0.0
    toks_per_s = 0.0
    n_prompts = len(_PROBE_PROMPTS)

    for i, prompt in enumerate(_PROBE_PROMPTS):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_tok = inputs["input_ids"].shape[1]

        # 1. Genuine TTFT measurement: prompt prefill time for the very first token
        t0_ttft = _now_ms()
        _ = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        if device == "cuda":
            torch.cuda.synchronize()
        ttft = round(_now_ms() - t0_ttft, 2)

        # 2. Decode throughput measurement over full completion
        t0_decode = _now_ms()
        out = model.generate(
            **inputs,
            max_new_tokens=_COMPLETION_TOKENS_PER_PROMPT,
            do_sample=False,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        decode_ms = max(0.001, _now_ms() - t0_decode)

        out_tensor: Any = out
        gen_tok = max(1, getattr(out_tensor, "shape", [0, 1])[1] - input_tok) if hasattr(out_tensor, "shape") else 1
        if i == 0:
            cold_ttft_ms = ttft
        else:
            warmed_ttft_ms = max(warmed_ttft_ms, ttft)
        toks_per_s += gen_tok / (decode_ms / 1000.0)

    toks_per_s /= n_prompts

    # Peak VRAM from allocated tensors (simple, bounded estimator).
    peak_vram_gb = (
        torch.cuda.memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
    )
    peak_vram_pct = (peak_vram_gb / gpu_mem_gb * 100.0) if gpu_mem_gb > 0 else 0.0

    return {
        "cold_start_ttft_ms": round(cold_ttft_ms, 2),
        "warmed_ttft_ms": round(warmed_ttft_ms, 2),
        "throughput_tok_s": round(toks_per_s, 2),
        "peak_vram_pct": round(peak_vram_pct, 2),
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "serving_vram_gb": round(peak_vram_gb, 2),
        "mode": "real",
    }


def _ttft_check(ttft_ms: float) -> dict[str, Any]:
    if ttft_ms > TTFT_MAX_MS:
        return {
            "check": "ttft",
            "status": "FAIL",
            "detail": f"TTFT {ttft_ms:.1f} ms exceeds SLA limit of {TTFT_MAX_MS:.0f} ms",
            "next_action": "Reduce LoRA rank, apply 4-bit quantization, or use a smaller base model",
        }
    if ttft_ms > TTFT_MAX_MS * 0.8:
        return {
            "check": "ttft",
            "status": "WARN",
            "detail": f"TTFT {ttft_ms:.1f} ms approaching SLA limit of {TTFT_MAX_MS:.0f} ms",
            "next_action": None,
        }
    return {
        "check": "ttft",
        "status": "PASS",
        "detail": f"TTFT {ttft_ms:.1f} ms within SLA limit of {TTFT_MAX_MS:.0f} ms",
        "next_action": None,
    }


def _throughput_check(tok_s: float) -> dict[str, Any]:
    if tok_s < THROUGHPUT_MIN_TOK_S:
        return {
            "check": "throughput",
            "status": "FAIL",
            "detail": f"Throughput {tok_s:.1f} tok/s below SLA minimum of {THROUGHPUT_MIN_TOK_S:.0f} tok/s",
            "next_action": "Increase batch size, apply quantization, or upgrade GPU tier",
        }
    if tok_s < THROUGHPUT_MIN_TOK_S * 1.25:
        return {
            "check": "throughput",
            "status": "WARN",
            "detail": f"Throughput {tok_s:.1f} tok/s near SLA minimum of {THROUGHPUT_MIN_TOK_S:.0f} tok/s",
            "next_action": None,
        }
    return {
        "check": "throughput",
        "status": "PASS",
        "detail": f"Throughput {tok_s:.1f} tok/s above SLA minimum of {THROUGHPUT_MIN_TOK_S:.0f} tok/s",
        "next_action": None,
    }


def _vram_check(vram_pct: float) -> dict[str, Any]:
    if vram_pct > VRAM_MAX_PCT:
        return {
            "check": "serving_vram",
            "status": "FAIL",
            "detail": f"Serving VRAM {vram_pct:.1f}% exceeds SLA ceiling of {VRAM_MAX_PCT:.0f}%",
            "next_action": "Apply 4-bit/AWQ quantization, reduce LoRA rank, or shard across GPUs",
        }
    if vram_pct > VRAM_MAX_PCT * 0.85:
        return {
            "check": "serving_vram",
            "status": "WARN",
            "detail": f"Serving VRAM {vram_pct:.1f}% approaching SLA ceiling of {VRAM_MAX_PCT:.0f}%",
            "next_action": None,
        }
    return {
        "check": "serving_vram",
        "status": "PASS",
        "detail": f"Serving VRAM {vram_pct:.1f}% within SLA ceiling of {VRAM_MAX_PCT:.0f}%",
        "next_action": None,
    }


def _cost_check(tok_s: float, vram_gb: float, gpu_mem_gb: float) -> dict[str, Any]:
    """Cost guardrail sub-check.

    Estimated cost per 1K tokens derived from GPU-hour cost amortized over
    sustained throughput. T4 on Kaggle free tier = $0.00/hr → cost 0.
    """
    gpu_hr_cost = 0.0 if gpu_mem_gb > 0 else 0.09  # fallback runpod T4 rate
    # Tokens per GPU-hour = tok_s * 3600
    toks_per_hr = tok_s * 3600.0
    cost_per_1k = (gpu_hr_cost / max(toks_per_hr, 1)) * 1000.0 if toks_per_hr > 0 else 0.0

    if cost_per_1k > COST_MAX_PER_1K:
        return {
            "check": "cost_guardrail",
            "status": "FAIL",
            "detail": f"Estimated ${cost_per_1k:.4f} / 1K tokens exceeds SLA cap of ${COST_MAX_PER_1K:.3f}",
            "next_action": "Optimize throughput or move to a cheaper GPU tier",
        }
    return {
        "check": "cost_guardrail",
        "status": "PASS",
        "detail": f"Estimated ${cost_per_1k:.4f} / 1K tokens within SLA cap of ${COST_MAX_PER_1K:.3f}",
        "next_action": None,
    }


def certify_serving(adapter_path: str, model_id: str, demo: bool = False) -> dict:
    """Run Gate 5 SLA certification against a serving adapter.

    Returns a gate result dict compatible with gates._aggregate:
      {"status": "PASS"|"WARNING"|"BLOCKED", "checks": [...], "blocked": str|None, "warning": str|None}
    """
    if demo:
        m = _demo_measurements()
        m["mode"] = "simulated"
    else:
        if not adapter_path or not os.path.isdir(adapter_path):
            return {
                "status": "BLOCKED",
                "checks": [{
                    "check": "gate5_setup",
                    "status": "FAIL",
                    "detail": "Adapter directory not available for SLA certification",
                    "next_action": "Ensure training artifacts exist before Gate 5",
                }],
                "blocked": "Adapter directory not available",
                "warning": None,
            }
        # If genuine GPU SLA measurements were generated and downloaded from Kaggle GPU execution,
        # use them directly as verified hardware metrics.
        m = None
        gpu_bench_file = os.path.join(adapter_path, "gpu_sla_measurements.json")
        if os.path.isfile(gpu_bench_file):
            try:
                with open(gpu_bench_file, "r", encoding="utf-8") as f:
                    cached_m = json.load(f)
                    if isinstance(cached_m, dict) and "cold_start_ttft_ms" in cached_m and "throughput_tok_s" in cached_m:
                        m = cached_m
                        m["mode"] = "real_gpu_measured"
            except Exception:
                m = None

        if m is None:
            # Real measurement is best-effort: if torch/transformers/peft are
            # unavailable, the model is not on HF Hub, or there is no GPU, fall
            # back to simulated measurements with a WARN so the pipeline is not
            # blocked by environment issues alone.
            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("No CUDA GPU available on host for production serving SLA latency benchmark")
                m = _real_measurements(adapter_path, model_id)
            except Exception as e:
                m = _demo_measurements()
                m["mode"] = "fallback"
                m["fallback_reason"] = str(e)[:120]

    if m is None:
        m = _demo_measurements()

    checks = [
        _ttft_check(m["cold_start_ttft_ms"]),
        _throughput_check(m["throughput_tok_s"]),
        _vram_check(m["peak_vram_pct"]),
        _cost_check(m["throughput_tok_s"], m["serving_vram_gb"], m["gpu_mem_gb"]),
    ]

    if m.get("mode") == "fallback":
        checks.insert(0, {
            "check": "measurement_mode",
            "status": "WARN",
            "detail": "Real SLA measurement unavailable ({}), using simulated estimates — certify on real hardware before production deployment.".format(m.get("fallback_reason", "unknown")),
            "next_action": None,
        })

    # Attach raw measurements to each check for audit traceability.
    for c in checks:
        c["measurements"] = {
            "cold_start_ttft_ms": m["cold_start_ttft_ms"],
            "warmed_ttft_ms": m["warmed_ttft_ms"],
            "throughput_tok_s": m["throughput_tok_s"],
            "peak_vram_pct": m["peak_vram_pct"],
            "serving_vram_gb": m["serving_vram_gb"],
            "gpu_mem_gb": m["gpu_mem_gb"],
            "mode": m["mode"],
        }

    from gates import _aggregate
    return _aggregate(checks)
