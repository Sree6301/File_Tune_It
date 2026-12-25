"""Turns a trained Hugging Face model folder into one GGUF file, the format Ollama reads on Windows.

Runs in the training environment:  python -I local_gguf.py <model_dir> <out.gguf>
Covers only the models Kaveri trains on a computer: Llama-type (SmolLM2) and Qwen2.
"""
import json
import pathlib
import sys

import gguf
import torch
from safetensors import safe_open

KINDS = {"llama": (gguf.MODEL_ARCH.LLAMA, "smollm"), "qwen2": (gguf.MODEL_ARCH.QWEN2, "qwen2")}


def reorder(w: torch.Tensor, heads: int) -> torch.Tensor:
    """llama.cpp stores Llama query and key weights in a different rotary order."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def convert(folder: pathlib.Path, out: pathlib.Path) -> None:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") not in KINDS:
        raise SystemExit(f"Models of type {cfg.get('model_type')} cannot be converted.")
    arch, pre = KINDS[cfg["model_type"]]
    heads, kv = cfg["num_attention_heads"], cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    rope = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta") or 10000.0

    w = gguf.GGUFWriter(str(out), gguf.MODEL_ARCH_NAMES[arch])
    w.add_name(folder.parent.parent.name)
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_freq_base(float(rope))
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    if arch == gguf.MODEL_ARCH.LLAMA:
        w.add_vocab_size(cfg["vocab_size"])
        w.add_rope_dimension_count(cfg["hidden_size"] // heads)

    tok = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    names = [f"[PAD{i}]" for i in range(cfg["vocab_size"])]
    kinds = [gguf.TokenType.UNUSED] * cfg["vocab_size"]
    for text, i in tok["model"]["vocab"].items():
        names[i], kinds[i] = text, gguf.TokenType.NORMAL
    for t in tok["added_tokens"]:
        names[t["id"]], kinds[t["id"]] = t["content"], gguf.TokenType.CONTROL if t["special"] else gguf.TokenType.USER_DEFINED
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(names)
    w.add_token_types(kinds)
    w.add_token_merges([m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]])
    end = next(t["id"] for t in tok["added_tokens"] if t["content"] == "<|im_end|>")
    w.add_eos_token_id(end)
    w.add_pad_token_id(end)
    w.add_bos_token_id(next(t["id"] for t in tok["added_tokens"] if t["content"] == ("<|im_start|>" if pre == "smollm" else "<|endoftext|>")))
    w.add_add_bos_token(False)

    mapping = gguf.get_tensor_name_map(arch, cfg["num_hidden_layers"])
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(file, "pt") as f:
            for name in f.keys():
                if name == "lm_head.weight" and cfg.get("tie_word_embeddings"):
                    continue
                data = f.get_tensor(name).float()
                if arch == gguf.MODEL_ARCH.LLAMA and name.endswith(("q_proj.weight", "q_proj.bias")):
                    data = reorder(data, heads)
                elif arch == gguf.MODEL_ARCH.LLAMA and name.endswith(("k_proj.weight", "k_proj.bias")):
                    data = reorder(data, kv)
                target = mapping.get_name(name, try_suffixes=(".weight", ".bias"))
                if not target:
                    raise SystemExit(f"Unknown part of the model: {name}")
                w.add_tensor(target, (data if data.ndim == 1 else data.half()).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    convert(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
