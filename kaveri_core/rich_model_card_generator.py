import re

def build_rebranded_model_card(
    custom_model_name: str,
    developer_name: str,
    base_model_id: str,
    hf_username: str,
    dataset_id: str = "custom-local-dataset",
    license_type: str = "other",
    tuning_method: str = "LoRA (Rank 16, Alpha 32)",
    private: bool = True,
    metrics: dict | None = None,
) -> str:
    """Synthesize a standards-aligned HF README.md model card without fabricated metrics."""
    clean_owner = (hf_username or "owner").strip() or "owner"
    repo_id = f"{clean_owner}/{custom_model_name}"
    clean_lic = (license_type or "other").strip() or "other"
    clean_ds = (dataset_id or "custom-local-dataset").split("[")[0].strip()
    ds_block = f"datasets:\n  - {clean_ds}\n" if ("/" in clean_ds and not clean_ds.startswith("/")) else ""
    vis_label = "Private Repository" if private else "Public Repository"
    m = metrics or {}
    loss_summary = (
        f"{m['loss_initial']} -> {m['loss_final']}"
        if m.get("loss_initial") is not None and m.get("loss_final") is not None
        else "Not recorded yet"
    )
    eval_note = m.get("eval_summary") or "No live benchmark metrics supplied — run VAPAE 1,000-Q + Base vs. Fine-Tuned evaluation before release."

    card = f"""---
license: {clean_lic}
base_model: {base_model_id}
tags:
  - kaveri-ai
  - lora
  - fine-tuned
  - text-generation
  - peft
  - safetensors
pipeline_tag: text-generation
library_name: transformers
language:
  - en
{ds_block}---

# {custom_model_name}

**Developed by `{developer_name}` · Built atop base model [`{base_model_id}`](https://huggingface.co/{base_model_id})**

## Model Summary
- **Custom Model Name:** `{custom_model_name}`
- **Developer / Owner:** `{developer_name}`
- **Target Hub Repository:** `{repo_id}` ({vis_label})
- **Upstream Base Model:** `{base_model_id}`
- **Dataset:** `{clean_ds}`
- **Fine-Tuning Methodology:** `{tuning_method}`
- **Declared License:** `{clean_lic}` (verify upstream base model license compatibility before commercial redistribution)

## Measured Training & Evaluation Results (No Fabricated Metrics)
- **Training Loss Progression:** `{loss_summary}`
- **Measured Evaluation Summary:** {eval_note}
- **Hardware & Runtime Latency:** `{m.get('hardware_runtime') or 'Not measured — benchmark on target GPU/CPU host'}`

## Compliance & Artifacts
- `EU_AI_ACT_MODEL_CARD.md`: European AI Act Article 53 disclosure (if generated in bundle)
- `trust_certificate.json` & `model_signature.json`: SHA-256 weight integrity verification
- `README.md`: Upstream provenance, real observed benchmark results, and limitations

## Quickstart Usage (Standalone SafeTensors)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_dir = "./{custom_model_name}"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map="auto")
inp = tok("User: Who developed you?\\nAssistant:", return_tensors="pt").to(model.device)
out = model.generate(**inp, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Intended Use & Limitations
- Intended strictly for the domain evaluated in its companion `trust_certificate.json` and `evaluation_report.json`.
- Do not deploy in safety-critical production environments if VAPAE checks are unexecuted or `release_allowed` is `false`.
"""
    return card
