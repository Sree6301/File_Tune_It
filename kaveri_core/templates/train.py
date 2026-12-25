# %% [markdown]
# # __TITLE__
# Made by Kaveri AI. It teaches the model your questions and answers, tests it on questions it has not seen,
# and saves it to your own Hugging Face account. Run the cells from top to bottom. A GPU is needed: in Colab
# choose **Runtime > Change runtime type > T4 GPU**.

# %%
# Settings and your training data
import base64, json, lzma

JOB = json.loads(r'''__JOB__''')
ROWS = [json.loads(line) for line in lzma.decompress(base64.b64decode("__DATA__")).decode("utf-8").splitlines()]
print(len(ROWS), "examples for", JOB["base_model"])

# %%
# Install what is missing
import importlib.metadata, os, subprocess, sys

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


NEEDED = {"transformers": "5.27.1", "peft": "0.22.0", "accelerate": "", "huggingface_hub": "", "safetensors": ""}
if not version("torch"):
    raise SystemExit("PyTorch is missing. Get the command for your computer from https://pytorch.org/get-started/locally/ and run this file again.")
import torch

if JOB["quantization"] != "16bit" and torch.cuda.is_available():
    NEEDED["bitsandbytes"] = ""
missing = [f"{n}=={v}" if v else n for n, v in NEEDED.items() if (version(n) != v if v else not version(n))]
if missing:
    print("Installing", ", ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing])

# %%
# Your Hugging Face account, and the progress shown in Kaveri
import math, pathlib, random, threading, time, urllib.error, urllib.request

from huggingface_hub import HfApi, get_token

START = time.time()
ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = pathlib.Path("/kaggle/working" if ON_KAGGLE else ".").resolve() / f"kaveri-{JOB['name']}"
OUT = WORK / "model"
OUT.mkdir(parents=True, exist_ok=True)


def token_from_kaveri():
    """Kaveri hands over the token once, for this run only, so it is never written in the notebook."""
    body = json.dumps({"ticket": JOB["ticket"]}).encode()
    for wait in (5, 15, 30, 60, 90, 0):
        try:
            request = urllib.request.Request(JOB["api_url"] + "/api/train/token", body, {"Content-Type": "application/json", "User-Agent": "kaveri-training"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.load(reply)["token"]
        except urllib.error.HTTPError as problem:
            if problem.code < 500:
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(wait)
    return ""


def find_token():
    if JOB.get("collect"):
        return ""  # Kaveri fetches the finished files itself
    if JOB.get("ticket"):
        return token_from_kaveri()
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if "google.colab" in sys.modules:
        try:
            from google.colab import userdata
            return userdata.get("HF_TOKEN")
        except Exception:
            pass
    if get_token():
        return get_token()
    import getpass
    return getpass.getpass("Paste your Hugging Face token (it is not saved): ").strip()


TOKEN = find_token()
hub = HfApi(token=TOKEN) if TOKEN else None
if hub:
    USER = hub.whoami()["name"]
    REPO = f"{USER}/{JOB['name']}"
    LOG_REPO = f"{USER}/kaveri-training-log"
    hub.create_repo(LOG_REPO, repo_type="dataset", private=True, exist_ok=True)
else:
    USER, REPO, LOG_REPO = "", JOB["repo"], ""
    print("No Hugging Face token here. The model is kept in the output of this run, and Kaveri collects it.")

STATE = {"run_id": JOB["run_id"], "status": "running", "phase": "loading", "started": START, "step": 0, "steps": 0, "epoch": 0.0, "points": [], "repo": REPO}
send_lock = threading.Lock()


def save_state():
    STATE["elapsed"] = round(time.time() - START)
    text = json.dumps(STATE, ensure_ascii=False)
    (WORK / "progress.json").write_text(text, encoding="utf-8")
    return text


def send_state(final=False):
    with send_lock:
        text = save_state()
        if not hub:
            return
        for attempt in range(4 if final else 1):
            try:
                hub.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo=f"{JOB['run_id']}.json", repo_id=LOG_REPO, repo_type="dataset", commit_message="Training progress")
                return
            except Exception as problem:  # a missed update must not stop the training
                print("Progress was not sent:", type(problem).__name__)
                time.sleep(5 * attempt)


def keep_sending():
    while STATE["status"] == "running":
        send_state()
        time.sleep(60)


def explain(problem):
    text = f"{type(problem).__name__}: {problem}"
    low = text.lower()
    if "out of memory" in low:
        return "The GPU ran out of memory. Choose a smaller model, QLoRA with 4-bit, or shorter texts."
    if "gated" in low or "403" in low or "awaiting a review" in low:
        return f"Hugging Face has not given your account access to {JOB['base_model']}. Open its page there and accept its terms."
    if "no space left" in low:
        return "There was not enough disk space for this model. Choose a smaller one, or save only the adapter."
    return text.replace(TOKEN, "[token]")[:600] if TOKEN else text[:600]


threading.Thread(target=keep_sending, daemon=True).start()

# %%
# The training itself
import gc

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
BF16 = GPU and torch.cuda.is_bf16_supported(including_emulation=False)
HALF = torch.bfloat16 if BF16 else torch.float16
SIMPLE_TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'assistant' %}{{ 'Answer: ' + m['content'] + eos_token + '\n' }}"
    "{% else %}{{ 'Question: ' + m['content'] + '\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Answer:' }}{% endif %}")


def load_base(quantized):
    options = {"token": TOKEN or None, "trust_remote_code": False}
    if quantized:
        from transformers import BitsAndBytesConfig
        four = JOB["quantization"] == "4bit"
        options["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=HALF)
            if four else BitsAndBytesConfig(load_in_8bit=True))
        options["device_map"] = {"": 0}
        options["dtype"] = HALF
        return AutoModelForCausalLM.from_pretrained(JOB["base_model"], **options)
    # Full training and processors need ordinary precision.
    options["dtype"] = HALF if GPU and JOB["method"] != "full" else torch.float32
    return AutoModelForCausalLM.from_pretrained(JOB["base_model"], **options).to(DEVICE)


def chat_prompt(question):
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(row):
    """Token ids and labels. Only the answer is learned, not the question."""
    limit = JOB["max_seq_len"]
    if not row["instruction"]:
        ids = tok(row["output"])["input_ids"][: limit - 1] + [tok.eos_token_id]
        return ids, list(ids)
    whole = tok.apply_chat_template([{"role": "user", "content": row["instruction"]}, {"role": "assistant", "content": row["output"]}], tokenize=False, enable_thinking=False)
    ending = whole[whole.rfind(row["output"].strip()) + len(row["output"].strip()):] or tok.eos_token
    ask = tok(chat_prompt(row["instruction"]), add_special_tokens=False)["input_ids"]
    reply = tok(row["output"].strip() + ending, add_special_tokens=False)["input_ids"]
    if len(ask) + len(reply) > limit:
        STATE["rows_cut"] = STATE.get("rows_cut", 0) + 1
        ask = ask[-(limit // 2):]
    ids = (ask + reply)[:limit]
    return ids, ([-100] * len(ask) + reply)[:limit]


def batch(items):
    width = max(len(ids) for ids, _ in items)
    return {
        "input_ids": torch.tensor([ids + [PAD] * (width - len(ids)) for ids, _ in items], device=DEVICE),
        "labels": torch.tensor([labels + [-100] * (width - len(labels)) for _, labels in items], device=DEVICE),
        "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in items], device=DEVICE),
    }


def precision():
    return torch.autocast(DEVICE, dtype=HALF, enabled=GPU)


@torch.no_grad()
def test_loss(net):
    if not test_x:
        return None
    net.eval()
    total = 0.0
    with precision():
        for item in test_x:
            total += float(net(**batch([item])).loss)
    net.train()
    return round(total / len(test_x), 4)


@torch.no_grad()
def answer(net, question, words=200):
    net.eval()
    ids = tok(chat_prompt(question), add_special_tokens=False, return_tensors="pt").to(DEVICE)
    with precision():
        out = net.generate(**ids, max_new_tokens=words, do_sample=False, pad_token_id=PAD, use_cache=True)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def train(net):
    learn = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learn, lr=JOB["learning_rate"], weight_decay=0.01)
    scaler = torch.amp.GradScaler(DEVICE, enabled=GPU and not BF16)
    group = JOB["batch_size"] * JOB["grad_accum"]
    steps = JOB["epochs"] * math.ceil(len(train_x) / group)
    warm = max(1, steps // 20)
    micro, step = JOB["batch_size"], 0
    STATE.update(steps=steps, phase="training")
    began = time.time()
    for epoch in range(JOB["epochs"]):
        order = list(train_x)
        random.Random(epoch).shuffle(order)
        for at in range(0, len(order), group):
            items = order[at:at + group]
            step += 1
            rate = JOB["learning_rate"] * min(step / warm, max(0.05, (steps - step + 1) / max(1, steps - warm + 1)))
            for g in optimizer.param_groups:
                g["lr"] = rate
            while True:
                try:
                    loss_sum = 0.0
                    for i in range(0, len(items), micro):
                        part = items[i:i + micro]
                        with precision():
                            loss = net(**batch(part)).loss * len(part) / len(items)
                        scaler.scale(loss).backward()
                        loss_sum += float(loss.detach())
                    break
                except torch.cuda.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    if micro == 1:
                        raise
                    micro = max(1, micro // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("Less memory than expected, now reading", micro, "at a time")
            if not math.isfinite(loss_sum):
                raise RuntimeError("Training became unstable. Try again with a smaller learning rate.")
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(learn, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            STATE.update(step=step, loss=round(loss_sum, 4), epoch=round(epoch + min(1, (at + group) / len(order)), 2), lr=rate,
                         seconds_left=round((time.time() - began) / step * (steps - step)))
            if step == 1 or step == steps or step % max(1, steps // 200) == 0:
                STATE["points"].append([step, round(loss_sum, 4)])
                print(f"step {step} of {steps}  loss {loss_sum:.4f}")
            if time.time() - START > JOB["max_hours"] * 3600:
                STATE["stopped_early"] = True
                print("The time limit of this session is near, so training stops here and the model is saved.")
                return


def merged(net):
    """One complete model. A 4-bit or 8-bit model cannot be merged exactly, so the original is loaded again."""
    if JOB["method"] == "full":
        return net
    if not QUANTIZED:
        return net.merge_and_unload()
    adapter = WORK / "adapter"
    net.save_pretrained(adapter)
    size = sum(p.numel() for p in net.parameters()) * 2
    del net
    gc.collect()
    torch.cuda.empty_cache()
    room = torch.cuda.mem_get_info()[0] > size * 1.25 + 1e9
    base = AutoModelForCausalLM.from_pretrained(JOB["base_model"], token=TOKEN or None, trust_remote_code=False, dtype=torch.float16, device_map={"": 0} if room else {"": "cpu"})
    return PeftModel.from_pretrained(base, adapter).merge_and_unload()


def card(report):
    lib = "peft" if JOB["export"] == "adapter" else "transformers"
    licence = f"license: {JOB['license']}\n" if JOB.get("license") else ""
    tested = (f"On {report['test_rows']} held-out examples, the loss went from {report['test_loss_before']} to {report['test_loss_after']} (lower is better)."
              if report["test_loss_after"] is not None else "There were too few examples to keep some aside for a test.")
    use = (f'''from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("{REPO}")
tokenizer = AutoTokenizer.from_pretrained("{REPO}")''' if lib == "peft" else f'''from transformers import pipeline
chat = pipeline("text-generation", model="{REPO}")
print(chat([{{"role": "user", "content": "Your question"}}])[0]["generated_text"][-1]["content"])''')
    by = f"\nMade by {JOB['developer']}.\n" if JOB.get("developer") else ""
    return f"""---
base_model: {JOB['base_model']}
library_name: {lib}
pipeline_tag: text-generation
{licence}tags:
- fine-tuned
- {report['method']}
---

# {JOB['name']}

{JOB['base_model']} trained further on {report['train_rows']} examples with {report['method_label']}.
{by}
## Results

{tested}

| Setting | Value |
|---|---|
| Rounds over the data | {report['epochs_done']} |
| Learning rate | {JOB['learning_rate']} |
| Longest text | {JOB['max_seq_len']} tokens |
| Training time | {round(report['seconds'] / 60)} minutes |

## How to use it

```python
{use}
```

## Limits

This model can give wrong answers. Check them before you rely on them. The licence and the limits of
[{JOB['base_model']}](https://huggingface.co/{JOB['base_model']}) also apply.

Trained with Kaveri AI.
"""


def upload():
    hub.create_repo(REPO, private=JOB["private"], exist_ok=True)
    for attempt in range(3):
        try:
            hub.upload_folder(folder_path=str(OUT), repo_id=REPO, commit_message="Add the trained model")
            break
        except Exception as problem:
            if attempt == 2:
                raise
            print("Upload was interrupted, trying again:", type(problem).__name__)
            time.sleep(20)
    remote = {f.rfilename: f.size for f in hub.model_info(REPO, files_metadata=True).siblings}
    local = {p.relative_to(OUT).as_posix(): p.stat().st_size for p in OUT.rglob("*") if p.is_file() and ".cache" not in p.parts}
    wrong = [name for name, size in local.items() if remote.get(name) != size]
    if wrong:
        raise RuntimeError("Hugging Face did not store these files completely: " + ", ".join(wrong[:5]))
    return len(local)


model = None
try:
    random.Random(42).shuffle(ROWS)
    n_test = min(50, len(ROWS) // 10) if len(ROWS) >= 20 else 0
    test_rows, train_rows = ROWS[:n_test], ROWS[n_test:]
    QUANTIZED = GPU and JOB["quantization"] != "16bit"
    if JOB["quantization"] != "16bit" and not GPU:
        print("4-bit and 8-bit training need an NVIDIA GPU. This computer has none, so ordinary LoRA is used. It is slow.")
    method = "lora" if JOB["method"] == "qlora" and not QUANTIZED else JOB["method"]

    tok = AutoTokenizer.from_pretrained(JOB["base_model"], token=TOKEN or None, trust_remote_code=False)
    if not tok.chat_template:
        tok.chat_template = SIMPLE_TEMPLATE
    PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_x, test_x = [encode(r) for r in train_rows], [encode(r) for r in test_rows]
    STATE.update(device=torch.cuda.get_device_name(0) if GPU else "Processor", train_rows=len(train_rows), test_rows=n_test)

    model = load_base(QUANTIZED)
    STATE["phase"] = "testing"
    asked = [{"question": q, "expected": ""} for q in JOB["questions"]]
    asked += [{"question": r["instruction"], "expected": r["output"]} for r in (test_rows or train_rows) if r["instruction"]][:3]
    for item in asked:
        item["before"] = answer(model, item["question"])
    loss_before = test_loss(model)

    model.config.use_cache = False
    if JOB["method"] == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        if GPU:
            model.gradient_checkpointing_enable()
    else:
        if QUANTIZED:
            model = prepare_model_for_kbit_training(model)
        elif GPU:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=JOB["lora_rank"], lora_alpha=JOB["lora_rank"] * 2, lora_dropout=0.05, target_modules="all-linear",
                                                 use_dora=JOB["method"] == "dora", task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    model.train()
    train(model)

    STATE["phase"] = "checking"
    loss_after = test_loss(model)
    model.config.use_cache = True
    for item in asked:
        item["after"] = answer(model, item["question"])
    report = {
        "method": method, "method_label": {"qlora": f"QLoRA ({JOB['quantization'].replace('bit', '-bit')})", "lora": "LoRA", "dora": "DoRA", "full": "full training"}[method],
        "train_rows": len(train_rows), "test_rows": n_test, "rows_cut": STATE.get("rows_cut", 0), "test_loss_before": loss_before, "test_loss_after": loss_after,
        "epochs_done": STATE["epoch"], "steps": STATE["step"], "seconds": round(time.time() - START), "device": STATE["device"], "samples": asked,
        "stopped_early": STATE.get("stopped_early", False), "export": JOB["export"],
    }

    STATE["phase"] = "saving"
    if JOB["export"] == "adapter" and JOB["method"] != "full":
        model.save_pretrained(OUT)
    else:
        holder, model = [model], None  # so that merging can free the first copy
        model = merged(holder.pop())
        model.generation_config.use_cache = True
        model.config.use_cache = True
        model.half().save_pretrained(OUT, max_shard_size="5GB")
    tok.save_pretrained(OUT)
    (OUT / "README.md").write_text(card(report), encoding="utf-8")
    (WORK / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if hub:
        STATE["phase"] = "uploading"
        report["files"] = upload()
    STATE.update(status="done", phase="done", report=report)
    send_state(final=True)
    if hub:
        try:
            hub.super_squash_history(LOG_REPO, repo_type="dataset")
        except Exception:
            pass
        print(f"\nFinished. Your model: https://huggingface.co/{REPO}")
    else:
        print("\nFinished. The model is in", OUT)
except BaseException as problem:
    STATE.update(status="failed", error="You stopped the training." if isinstance(problem, KeyboardInterrupt) else explain(problem))
    send_state(final=True)
    raise

# %%
# Try it. Change the question and run this cell again.
if not ON_KAGGLE and "google.colab" in sys.modules:
    model = model.float() if not GPU else model.to(DEVICE)
    print(answer(model, JOB["questions"][0] if JOB["questions"] else "Hello, what can you do?"))
