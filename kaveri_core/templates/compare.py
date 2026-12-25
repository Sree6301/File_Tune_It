# %% [markdown]
# # Compare __TITLE__ with the original
# Runs both models on the same questions, side by side. In Colab choose **Runtime > Change runtime type > T4 GPU**.

# %%
import json, os, subprocess, sys

JOB = json.loads(r'''__JOB__''')
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "peft==0.22.0", "accelerate"])

# %%
import gc

import torch
from huggingface_hub import get_token
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

TOKEN = os.environ.get("HF_TOKEN", "")
if not TOKEN and "google.colab" in sys.modules:
    try:
        from google.colab import userdata
        TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        pass
if not (TOKEN or get_token()):
    import getpass
    TOKEN = getpass.getpass("Paste your Hugging Face token (it is not saved): ").strip()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(JOB["repo"], token=TOKEN or None)


def load(which):
    kind = torch.float16 if DEVICE == "cuda" else torch.float32
    if which == "yours" and not JOB["adapter"]:
        return AutoModelForCausalLM.from_pretrained(JOB["repo"], token=TOKEN or None, dtype=kind).to(DEVICE)
    net = AutoModelForCausalLM.from_pretrained(JOB["base_model"], token=TOKEN or None, dtype=kind).to(DEVICE)
    return PeftModel.from_pretrained(net, JOB["repo"], token=TOKEN or None) if which == "yours" else net


@torch.no_grad()
def answer(net, question):
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    out = net.generate(**ids, max_new_tokens=300, do_sample=False, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# %%
# Write your own questions here and run this cell again.
QUESTIONS = JOB["questions"] or ["Hello, what can you do?"]

results = {}
for which in ("original", "yours"):
    net = load(which)
    results[which] = [answer(net, q) for q in QUESTIONS]
    del net
    gc.collect()
    torch.cuda.empty_cache()
for i, q in enumerate(QUESTIONS):
    print("\nQUESTION:", q, "\n\nORIGINAL:", results["original"][i], "\n\nYOURS:", results["yours"][i], "\n" + "-" * 60)
