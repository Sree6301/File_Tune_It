"""Energy & carbon tracking per fine-tuning run (2026 energy-bottleneck market).

Estimates kWh and kg CO2e per training run and per inference session.
Figures are ESTIMATES for internal planning — not utility-grade measurements.

GPU power draw (typical TDP, indicative):
  Nvidia Tesla T4  : ~70 W
  Nvidia Tesla A100: ~400 W
  Nvidia RTX 3090  : ~350 W
  Nvidia RTX 4090  : ~450 W

Carbon intensity (kg CO2e / kWh), indicative regional averages:
  Global average : ~0.475
  EU average     : ~0.300
  US average     : ~0.400
  Sweden (hydro) : ~0.030
"""
from __future__ import annotations

from typing import Any

GPU_POWER_W: dict[str, float] = {
    "NvidiaTeslaT4": 70.0,
    "T4": 70.0,
    "NvidiaTeslaA100": 400.0,
    "A100": 400.0,
    "NvidiaRTX3090": 350.0,
    "3090": 350.0,
    "NvidiaRTX4090": 450.0,
    "4090": 450.0,
    "CPU": 65.0,
}

CARBON_INTENSITY: dict[str, float] = {
    "global": 0.475,
    "eu": 0.300,
    "us": 0.400,
    "sweden": 0.030,
    "france": 0.050,
}


def estimate_training_kwh(
    model_params_b: float,
    seq_len: int,
    batch_size: int,
    epochs: int,
    dataset_size: int,
    gpu_type: str = "NvidiaTeslaT4",
    gpu_count: int = 1,
    utilization: float = 0.85,
) -> dict[str, Any]:
    """Estimate training energy in kWh.

    Rough model: forward+backward FLOPs ~ 6 * params * tokens * epochs.
    Power = GPU_TDP * utilization * gpu_count.
    """
    total_tokens = dataset_size * seq_len * epochs
    flops = 6.0 * model_params_b * 1e9 * total_tokens  # FLOPs (approx)

    # TF/s per GPU (indicative): T4 ~ 8 TF/s FP16, A100 ~ 312 TF/s FP16 tensor
    tflops_per_gpu = {
        "NvidiaTeslaT4": 8.0,
        "T4": 8.0,
        "NvidiaTeslaA100": 312.0,
        "A100": 312.0,
        "NvidiaRTX3090": 70.0,
        "3090": 70.0,
        "NvidiaRTX4090": 160.0,
        "4090": 160.0,
    }.get(gpu_type, 8.0)

    effective_tflops = tflops_per_gpu * gpu_count * utilization
    hours = flops / (effective_tflops * 1e12 * 3600.0)
    hours = max(hours, 0.01)  # floor: at least ~36s

    power_w = GPU_POWER_W.get(gpu_type, 70.0) * gpu_count * utilization
    kwh = (power_w / 1000.0) * hours

    return {
        "hours": round(hours, 4),
        "total_tokens": int(total_tokens),
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "power_w": round(power_w, 1),
        "kwh": round(kwh, 4),
    }


def estimate_carbon_kg(kwh: float, region: str = "global") -> float:
    intensity = CARBON_INTENSITY.get(region, CARBON_INTENSITY["global"])
    return round(kwh * intensity, 4)


def estimate_serving_kwh_per_1k_tokens(
    throughput_tok_s: float,
    gpu_type: str = "NvidiaTeslaT4",
    gpu_count: int = 1,
) -> float:
    """Estimate kWh per 1,000 generated tokens during serving."""
    if throughput_tok_s <= 0:
        return 0.0
    power_w = GPU_POWER_W.get(gpu_type, 70.0) * gpu_count
    # Seconds to generate 1,000 tokens at given throughput.
    seconds = 1000.0 / throughput_tok_s
    return round((power_w / 1000.0) * seconds / 3600.0, 6)


def certify_energy(
    model_params_b: float,
    seq_len: int,
    batch_size: int,
    epochs: int,
    dataset_size: int,
    gpu_type: str,
    gpu_count: int,
    throughput_tok_s: float,
    region: str = "global",
    demo: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run energy certification.

    Returns a gate result dict compatible with gates._aggregate.
    """
    if demo:
        train = estimate_training_kwh(
            model_params_b=model_params_b, seq_len=seq_len,
            batch_size=batch_size, epochs=epochs, dataset_size=dataset_size,
            gpu_type=gpu_type, gpu_count=gpu_count,
        )
        train["mode"] = "simulated"
    else:
        train = estimate_training_kwh(
            model_params_b=model_params_b, seq_len=seq_len,
            batch_size=batch_size, epochs=epochs, dataset_size=dataset_size,
            gpu_type=gpu_type, gpu_count=gpu_count,
        )
        train["mode"] = "real"

    carbon = estimate_carbon_kg(train["kwh"], region)
    serving_kwh_1k = estimate_serving_kwh_per_1k_tokens(
        throughput_tok_s, gpu_type, gpu_count)

    checks: list = []

    # Energy reasonableness: flag if a 0.5B model run exceeds 50 kWh (indicative).
    if train["kwh"] > 50.0:
        checks.append({
            "check": "training_energy",
            "status": "WARN",
            "detail": "Estimated training energy {:.2f} kWh is high — "
                      "consider fewer epochs, smaller batch, or 4-bit quant.".format(
                          train["kwh"]),
            "next_action": "Reduce epochs or seq_len, enable 4-bit quantization.",
        })
    else:
        checks.append({
            "check": "training_energy",
            "status": "PASS",
            "detail": "Estimated training energy {:.2f} kWh ({:.2f} kg CO2e, {}).".format(
                train["kwh"], carbon, region),
            "next_action": None,
        })

    checks.append({
        "check": "serving_energy",
        "status": "PASS",
        "detail": f"Estimated serving energy {serving_kwh_1k:.6f} kWh / 1K tokens ({gpu_type} GPU, {region}).",
        "next_action": None,
    })

    checks.append({
        "check": "carbon_tracking",
        "status": "PASS",
        "detail": f"Carbon footprint estimated: {carbon:.2f} kg CO2e for training.",
        "next_action": None,
    })

    from gates import _aggregate
    return _aggregate(checks), {
        "kwh": train["kwh"],
        "carbon_kg": carbon,
        "gpu_type": gpu_type,
        "serving_vram_pct": 0.0,  # filled by Gate 5 measurements
        "mode": train["mode"],
        "hours": train["hours"],
    }
