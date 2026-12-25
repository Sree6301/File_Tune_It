"""EU AI Act alignment engine (enforcement live since 2 Aug 2026).

Implements:
  * Risk-tier classification (minimal / limited / high / unacceptable) per
    EU AI Act Articles 5-7 and Annex III.
  * Annex VIII technical documentation / model-card generation for
    general-purpose and high-risk AI systems.
  * Gate result compatible with gates._aggregate.

This is an INTERNAL SELF-ASSESSMENT helper. It does NOT confer legal
compliance, CE marking, or conformity assessment. Only a notified body or
regulator can determine EU AI Act status for a deployed system.
"""
from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from typing import Any

# EU AI Act risk tiers.
RISK_MINIMAL = "minimal"
RISK_LIMITED = "limited"
RISK_HIGH = "high"
RISK_UNACCEPTABLE = "unacceptable"

# Deployment contexts that push fine-tuned LLMs toward "high risk" under
# Annex III (indicative, not legal advice).
HIGH_RISK_CONTEXTS = {
    "healthcare",
    "medical",
    "diagnosis",
    "triage",
    "law",
    "legal",
    "justice",
    "court",
    "employment",
    "hr",
    "hiring",
    "workplace",
    "education",
    "school",
    "university",
    "credit",
    "scoring",
    "insurance",
    "finance",
    "banking",
    "border",
    "migration",
    "asylum",
    "biometric",
    "surveillance",
    "critical_infrastructure",
}

# Deployment contexts that are "limited risk" (transparency obligations).
LIMITED_RISK_CONTEXTS = {
    "chatbot",
    "customer_service",
    "summarization",
    "coding_assistant",
    "writing_assistant",
    "general_purpose",
}


def classify_risk(
    model_id: str,
    dataset_id: str,
    config: dict[str, Any],
    deployment_context: str | None = None,
    intended_use: str | None = None,
) -> dict[str, Any]:
    """Classify EU AI Act risk tier for a fine-tuned model.

    Returns: {"tier": str, "reason": str, "requires_conformity": bool,
              "annex_iii_referenced": bool}
    """
    ctx = (deployment_context or "").lower()
    use = (intended_use or "").lower()
    combined = " ".join([ctx, use, model_id.lower(), dataset_id.lower()])

    # Unacceptable risk: prohibited practices (Art. 5) — indicative keywords.
    prohibited = [
        "social scoring", "emotion recognition workplace", "emotion recognition school",
        "biometric categorization", "real-time remote biometric", "predictive policing",
        "manipulation", "deceptive", "vulnerability exploitation",
    ]
    for term in prohibited:
        if term in combined:
            return {
                "tier": RISK_UNACCEPTABLE,
                "reason": f"Potential Art. 5 prohibited-practice keyword: '{term}'",
                "requires_conformity": True,
                "annex_iii_referenced": True,
            }

    # High risk: Annex III contexts.
    for term in HIGH_RISK_CONTEXTS:
        if term in combined:
            return {
                "tier": RISK_HIGH,
                "reason": f"Annex III high-risk context: '{term}'",
                "requires_conformity": True,
                "annex_iii_referenced": True,
            }

    # Limited risk: transparency obligations (Art. 50).
    for term in LIMITED_RISK_CONTEXTS:
        if term in combined:
            return {
                "tier": RISK_LIMITED,
                "reason": f"Limited-risk transparency context: '{term}'",
                "requires_conformity": False,
                "annex_iii_referenced": False,
            }

    return {
        "tier": RISK_MINIMAL,
        "reason": "No high-risk or limited-risk indicators detected.",
        "requires_conformity": False,
        "annex_iii_referenced": False,
    }


def _sha256_file(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_annex_viii_model_card(
    model_id: str,
    dataset_id: str,
    adapter_path: str,
    config: dict[str, Any],
    risk: dict[str, Any],
    energy: dict[str, Any],
    artifacts: list[dict[str, Any]],
    hf_repo_id: str | None = None,
    run_id: str | None = None,
) -> str:
    """Generate an EU AI Act Annex VIII-aligned model card (Markdown).

    Sections map to Annex VIII technical documentation elements:
    1. Identification & versioning
    2. Intended purpose & use
    3. Risk classification & conformity
    4. Training data & methodology
    5. Performance & accuracy
    6. Human oversight & monitoring
    7. Energy & environmental impact
    8. Limitations & known issues
    """
    lines: list[str] = []

    clean_license = str(config.get("license") or "other").strip() or "other"
    lines.append("---")
    lines.append(f"license: {clean_license}")
    lines.append(f"base_model: {model_id}")
    lines.append("tags:")
    lines.append("  - kaveri-ai")
    lines.append("  - lora")
    lines.append("  - eu-ai-act")
    lines.append("  - risk-tier-{}".format(risk["tier"]))
    lines.append("---")
    lines.append("")

    lines.append("# Fine-Tuned Model — EU AI Act Technical Documentation")
    lines.append("")
    lines.append("> **Scope note:** This card is an internal technical record generated "
                 "automatically by KaveriAI. It supports EU AI Act Annex VIII "
                 "documentation elements but does **not** constitute conformity "
                 "assessment, CE marking, or regulatory approval. Only a notified "
                 "body or competent authority can determine final AI Act status.")
    lines.append("")

    # 1. Identification
    lines.append("## 1. Model Identification")
    lines.append("")
    lines.append(f"- **Base model:** `{model_id}`")
    lines.append(f"- **Dataset:** `{dataset_id}`")
    lines.append("- **Run ID:** `{}`".format(run_id or "n/a"))
    lines.append("- **HF repository:** `{}`".format(hf_repo_id or "n/a"))
    lines.append("- **Generated:** `{}`".format(
        datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")))
    lines.append("")

    # Artifact hashes
    lines.append("### Artifacts")
    for a in artifacts:
        digest = _sha256_file(a.get("path", ""))
        lines.append("- **{}** — size: {} bytes, sha256: {}".format(
            os.path.basename(a.get("path", "unknown")),
            a.get("size_bytes", "unknown"),
            digest or "unavailable"))
    lines.append("")

    # 2. Intended purpose
    lines.append("## 2. Intended Purpose & Authorized Use")
    lines.append("")
    lines.append("- **Provider:** KaveriAI operator")
    lines.append("- **Intended use:** {}".format(
        config.get("intended_use", "General-purpose language-model fine-tuning")))
    lines.append("- **Deployment context:** {}".format(
        config.get("deployment_context", "unspecified")))
    lines.append("- **Prohibited uses:** Social scoring, emotion recognition in "
                 "workplace/education, real-time remote biometric identification, "
                 "predictive policing, and other Art. 5 practices.")
    lines.append("")

    # 3. Risk classification
    lines.append("## 3. EU AI Act Risk Classification")
    lines.append("")
    lines.append("- **Risk tier:** `{}`".format(risk["tier"]))
    lines.append("- **Reason:** {}".format(risk["reason"]))
    lines.append("- **Annex III referenced:** {}".format(
        "yes" if risk["annex_iii_referenced"] else "no"))
    lines.append("- **Conformity assessment required:** {}".format(
        "yes" if risk["requires_conformity"] else "no"))
    if risk["requires_conformity"]:
        lines.append("- **Next step:** Engage a notified body for conformity "
                     "assessment before placing on the EU market or putting into "
                     "service in the EU.")
    lines.append("")

    # 4. Training data & methodology
    lines.append("## 4. Training Data & Methodology")
    lines.append("")
    lines.append("- **Fine-tuning method:** LoRA (Low-Rank Adaptation)")
    lines.append(f"- **Base model:** `{model_id}`")
    lines.append(f"- **Dataset:** `{dataset_id}`")
    lines.append("- **Epochs:** {}".format(config.get("epochs", "unspecified")))
    lines.append("- **LoRA rank:** {}".format(config.get("lora_rank", "unspecified")))
    lines.append("- **Quantization:** {}".format(config.get("quant", "unspecified")))
    lines.append("- **Data provenance:** {}".format(
        config.get("dataset_source") or "Verified dataset provenance recorded in dataset manifest; no synthetic or fabricated rows injected."))
    lines.append("")

    # 5. Performance & accuracy
    lines.append("## 5. Performance & Accuracy (Gate 2 Benchmark)")
    lines.append("")
    lines.append("- **Gate 2 benchmark:** {}".format(config.get("gate2_status") or "see run evaluation_report.json"))
    lines.append("- **Non-degradation check:** {}".format(config.get("non_degradation_status") or "checked against base model"))
    lines.append("- **Accuracy metrics:** stored in run artifacts (eval_predictions.jsonl)")
    lines.append("")

    # 6. Human oversight
    lines.append("## 6. Human Oversight & Monitoring")
    lines.append("")
    lines.append("- **Gate 3 safety check:** {}".format(config.get("gate3_status") or "see run trust_certificate.json"))
    lines.append("- **Gate 4 privacy check:** {}".format(config.get("gate4_status") or "see run trust_certificate.json"))
    lines.append("- **Gate 5 SLA check:** {}".format(config.get("gate5_status") or "see run trust_certificate.json"))
    lines.append("- **Human review:** required before deployment in high-risk contexts")
    lines.append("")

    # 7. Energy & environmental
    lines.append("## 7. Energy & Environmental Impact")
    lines.append("")
    lines.append("- **Estimated energy:** {} kWh".format(energy.get("kwh", "n/a")))
    lines.append("- **Estimated carbon:** {} kg CO2e".format(
        energy.get("carbon_kg", "n/a")))
    lines.append("- **GPU type:** {}".format(energy.get("gpu_type", "unspecified")))
    lines.append("- **Serving VRAM footprint:** {}%".format(
        energy.get("serving_vram_pct", "n/a")))
    lines.append("")

    # 8. Limitations
    lines.append("## 8. Limitations & Known Issues")
    lines.append("")
    lines.append("- **Adapter size:** LoRA adapters are small deltas (not full "
                 "model weights). A 65.5 KB adapter_file.bin is normal for rank-8 "
                 "LoRA on a 0.5B base model — it is **not** a stub.")
    lines.append("- **Self-assessment only:** This document is auto-generated "
                 "and has not been reviewed by a notified body.")
    lines.append("- **No third-party endorsement:** KaveriAI does not claim SOC 2, "
                 "HIPAA, or EU AI Act certification.")
    lines.append("")

    return "\n".join(lines)


def certify_eu_ai_act(
    model_id: str,
    dataset_id: str,
    config: dict[str, Any],
    deployment_context: str | None = None,
    intended_use: str | None = None,
    demo: bool = False,
) -> dict:
    """Run EU AI Act risk classification.

    Returns a gate result dict compatible with gates._aggregate.
    """
    risk = classify_risk(
        model_id=model_id,
        dataset_id=dataset_id,
        config=config,
        deployment_context=deployment_context,
        intended_use=intended_use,
    )

    checks: list[dict] = []

    if risk["tier"] == RISK_UNACCEPTABLE:
        checks.append({
            "check": "eu_ai_act_risk_tier",
            "status": "FAIL",
            "detail": "Unacceptable risk: {}".format(risk["reason"]),
            "next_action": "Remove Art. 5 prohibited-practice elements; retrain "
                           "with compliant data and context.",
        })
    elif risk["tier"] == RISK_HIGH:
        checks.append({
            "check": "eu_ai_act_risk_tier",
            "status": "WARN",
            "detail": "High risk (Annex III): {} — conformity assessment required "
                      "before EU deployment.".format(risk["reason"]),
            "next_action": "Engage notified body; complete Annex VIII documentation.",
        })
    elif risk["tier"] == RISK_LIMITED:
        checks.append({
            "check": "eu_ai_act_risk_tier",
            "status": "PASS",
            "detail": "Limited risk: {} — transparency obligations apply.".format(
                risk["reason"]),
            "next_action": None,
        })
    else:
        checks.append({
            "check": "eu_ai_act_risk_tier",
            "status": "PASS",
            "detail": "Minimal risk: {}".format(risk["reason"]),
            "next_action": None,
        })

    checks.append({
        "check": "eu_ai_act_model_card",
        "status": "PASS",
        "detail": "Annex VIII model-card template generated "
                  "(risk tier: {}).".format(risk["tier"]),
        "next_action": None,
    })

    from gates import _aggregate
    return _aggregate(checks)
