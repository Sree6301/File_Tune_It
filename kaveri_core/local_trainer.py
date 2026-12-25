"""Fine-tunes a small chat model on this computer. Runs in its own Python environment.

Started by local_studio.py as:  python -I local_trainer.py <run_dir>
Reads <run_dir>/job.json and rows.jsonl. Writes one JSON object per line to progress.jsonl.
Every loss and answer reported here is computed from the user's own rows.
"""
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import threading
import time

SYSTEM = "You are a helpful assistant."  # local_studio.MODELFILE repeats this text and the chat layout below

run = pathlib.Path(sys.argv[1])
job = json.loads((run / "job.json").read_text(encoding="utf-8"))
started = time.time()
out_file = open(run / "progress.jsonl", "a", encoding="utf-8", buffering=1)


def say(event, **data):
    out_file.write(json.dumps({"event": event, "t": round(time.time() - started, 1), **data}, ensure_ascii=False) + "\n")


def heartbeat():
    while True:
        (run / "alive").write_text(str(time.time()))
        time.sleep(5)


def stop_if_asked():
    if (run / "stop").exists():
        say("stopped")
        sys.exit(0)


def main():
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(rows)
    # Rows kept out of training are the only honest way to tell learning from memorising.
    n_test = min(50, len(rows) // 10) if len(rows) >= 20 else 0
    test, train = rows[:n_test], rows[n_test:]

    say("loading", message="Loading " + job["base_model"])
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    torch.set_num_threads(os.cpu_count() or 4)  # measured 20% faster than one thread per core
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(job["base_model"])
    model = AutoModelForCausalLM.from_pretrained(job["base_model"], dtype=torch.float32).to(device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop_if_asked()

    def prompt_ids(question):
        text = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        return tok(text, add_special_tokens=False)["input_ids"]

    cut = 0

    def encode(row):
        nonlocal cut
        p = prompt_ids(row["instruction"])
        a = tok(row["output"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        if len(p) + len(a) > job["max_seq_len"]:
            cut += 1
            p = p[-(job["max_seq_len"] // 2):]
        ids = (p + a)[: job["max_seq_len"]]
        return ids, ([-100] * len(p) + a)[: job["max_seq_len"]]

    def batch(items):
        width = max(len(i) for i, _ in items)
        ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in items], device=device)
        labels = torch.tensor([lb + [-100] * (width - len(lb)) for _, lb in items], device=device)
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in items], device=device)
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    train_x, test_x = [encode(r) for r in train], [encode(r) for r in test]

    @torch.no_grad()
    def test_loss():
        if not test_x:
            return None
        model.eval()
        total = sum(float(model(**batch([x])).loss) for x in test_x) / len(test_x)
        model.train()
        return round(total, 4)

    @torch.no_grad()
    def answer(question):
        model.eval()
        ids = torch.tensor([prompt_ids(question)], device=device)
        end = tok.convert_tokens_to_ids("<|im_end|>")
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=120, do_sample=False,
                             eos_token_id=end, pad_token_id=pad)
        model.train()
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        return text if out[0][-1] == end else text + " ..."

    bs = job["batch_size"]
    total = job["epochs"] * math.ceil(len(train_x) / bs)
    say("ready", device=device, train_rows=len(train), test_rows=len(test), rows_cut=cut, steps=total)
    samples = [r for r in (test or train)[:3]]
    before = [answer(r["instruction"]) for r in samples]
    loss_before = test_loss()
    say("before", test_loss=loss_before)
    stop_if_asked()

    model = get_peft_model(model, LoraConfig(r=job["lora_rank"], lora_alpha=job["lora_rank"] * 2, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=job["learning_rate"])
    warm = max(1, total // 20)
    step = 0
    for epoch in range(job["epochs"]):
        random.Random(epoch).shuffle(train_x)
        for i in range(0, len(train_x), bs):
            stop_if_asked()
            step += 1
            for g in opt.param_groups:
                g["lr"] = job["learning_rate"] * min(step / warm, max(0.05, (total - step + 1) / total))
            loss = model(**batch(train_x[i:i + bs])).loss
            if not math.isfinite(float(loss)):
                raise RuntimeError("Training became unstable (the loss is not a number). Try fewer rounds.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            say("step", step=step, total=total, epoch=epoch + 1, loss=round(float(loss), 4))

    loss_after = test_loss()
    after = [answer(r["instruction"]) for r in samples]
    say("after", test_loss=loss_after)
    say("saving")
    final = run / "out" / "kaveri_final_model"
    model.merge_and_unload().half().save_pretrained(final)
    tok.save_pretrained(final)
    report = {
        "base_model": job["base_model"], "device": device, "train_rows": len(train), "test_rows": len(test), "rows_cut": cut,
        "steps": step, "epochs": job["epochs"], "seconds": round(time.time() - started, 1),
        "test_loss_before": loss_before, "test_loss_after": loss_after, "tested_on_unseen_rows": bool(test),
        "samples": [{"question": r["instruction"], "expected": r["output"], "before": b, "after": a}
                    for r, b, a in zip(samples, before, after)],
    }
    (run / "out" / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    say("report", report=report)

    r = subprocess.run([sys.executable, "-I", str(pathlib.Path(__file__).with_name("local_gguf.py")), str(final), str(run / "out" / "model.gguf")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    say("gguf", ok=r.returncode == 0, detail=r.stderr[-300:] if r.returncode else "")
    say("done")


if __name__ == "__main__":
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        low = "not enough memory" in str(exc).lower() or isinstance(exc, MemoryError) or "paging file" in str(exc).lower()
        say("failed", error="This computer ran out of memory. Close other programs or pick a smaller model." if low
            else f"{type(exc).__name__}: {str(exc)[:400]}")
        raise
