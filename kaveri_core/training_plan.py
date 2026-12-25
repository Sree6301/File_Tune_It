"""Training settings: the three presets, which choices go together, and whether they fit a free GPU.

Memory and time are estimates from the real size of the model and of the user's data. The memory
formula is the same as in frontend/src/lib/vram.ts.
"""
from __future__ import annotations

import math
import re
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

T4_USABLE_GB = 14.7
COLAB_RAM_GB = 12.0
MIN_ROWS = 10
SESSION_HOURS = 8.5  # Kaggle ends a session after 9 hours of GPU time, so saving must start before that
CHARS_PER_TOKEN = 3.2
EFFECTIVE_BATCH = 8
MODEL_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?$")

PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"epochs": 1, "lora_rank": 8, "max_seq_len": 512},
    "balanced": {"epochs": 3, "lora_rank": 16, "max_seq_len": 1024},
    "quality": {"epochs": 5, "lora_rank": 32, "max_seq_len": 2048},
}
ALLOWED_BITS = {"qlora": ("4bit", "8bit"), "lora": ("16bit",), "dora": ("4bit", "8bit", "16bit"), "full": ("16bit",)}
Target = Literal["kaggle", "colab", "computer"]


class TrainIn(BaseModel):
    base_model: str = Field(min_length=3, max_length=300)
    dataset_id: str = Field(min_length=3, max_length=80)
    name: str = Field(default="", max_length=96)
    developer: str = Field(default="", max_length=80)
    preset: Literal["fast", "balanced", "quality"] = "balanced"
    method: Literal["qlora", "lora", "dora", "full"] = "qlora"
    quantization: Literal["4bit", "8bit", "16bit"] = "4bit"
    export: Literal["merged", "adapter"] = "merged"
    target: Target = "kaggle"
    private: bool = True
    questions: list[str] = Field(default_factory=list, max_length=5)
    epochs: int | None = Field(default=None, ge=1, le=20)
    learning_rate: float | None = Field(default=None, ge=1e-6, le=1e-2)
    lora_rank: int | None = Field(default=None, ge=4, le=128)
    max_seq_len: int | None = Field(default=None, ge=128, le=4096)


def check_choices(req: TrainIn) -> None:
    if req.quantization not in ALLOWED_BITS[req.method]:
        raise HTTPException(status_code=422, detail={
            "qlora": "QLoRA works on a compressed model. Choose 4-bit or 8-bit.",
            "lora": "LoRA keeps the model uncompressed. Choose 16-bit, or switch to QLoRA.",
            "full": "Full training changes every weight, so the model cannot be compressed. Choose 16-bit.",
        }[req.method])


def check_name(name: str) -> str:
    clean = name.strip()
    if not MODEL_NAME.match(clean) or ".." in clean or "--" in clean:
        raise HTTPException(status_code=422, detail="Name the model with letters, numbers, dots and single hyphens, such as shop-helper-1.")
    return clean


def memory_gb(billions: float, method: str, bits: str, context: int, batch: int, rank: int) -> float:
    if method == "full":
        weights, learned, load = billions * 4, billions * 12, 2.4
    else:
        weights = billions * {"4bit": 0.58, "8bit": 1.1, "16bit": 2.0}[bits]
        dora = method == "dora"
        share = min(0.06, 0.008 * (rank / 16) * (1.18 if dora else 1))
        learned = billions * share * 16 + billions * (0.08 if dora else 0.04)
        load = 1.15 if bits != "16bit" else 1.0
    texts = load * billions**0.62 * (context / 1024) * batch * 0.85
    return weights + learned + texts + (1.1 if bits == "16bit" else 1.25)


def settings(req: TrainIn, rows: list[dict[str, str]]) -> dict[str, Any]:
    """The preset, the user's own changes, and the length of the texts in the data."""
    base = PRESETS[req.preset]
    lengths = sorted(len(r["instruction"]) + len(r["output"]) for r in rows) or [0]
    usual = lengths[int(len(lengths) * 0.95) - 1 if len(lengths) > 1 else 0] / CHARS_PER_TOKEN + 40  # 40 for the chat layout
    fitted = min(base["max_seq_len"], max(256, 2 ** math.ceil(math.log2(max(usual, 1)))))
    # Few rows need smaller groups, or the model takes too few steps to learn anything.
    effective = EFFECTIVE_BATCH if len(rows) >= 200 else 4 if len(rows) >= 60 else 2
    return {
        "epochs": req.epochs or base["epochs"],
        "learning_rate": req.learning_rate or (2e-5 if req.method == "full" else 2e-4),
        "lora_rank": req.lora_rank or base["lora_rank"],
        "max_seq_len": req.max_seq_len or fitted,
        "effective_batch": effective,
    }


def estimate(params: int, req: TrainIn, cfg: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Any]:
    billions = params / 1e9
    need = lambda batch: memory_gb(billions, req.method, req.quantization, cfg["max_seq_len"], batch, cfg["lora_rank"])  # noqa: E731
    batch = next((b for b in (8, 4, 2, 1) if b <= cfg["effective_batch"] and need(b) <= T4_USABLE_GB), 1)
    total = need(batch)
    tokens = sum(min(cfg["max_seq_len"], (len(r["instruction"]) + len(r["output"])) / CHARS_PER_TOKEN + 40) for r in rows) * cfg["epochs"]
    speed = 2200 / max(billions, 0.1) ** 0.95 * (0.7 if req.method == "dora" else 1)
    hours = tokens / speed / 3600 + (6 + 1.5 * billions) / 60  # plus installing, loading and uploading
    return {
        "memory_gb": round(total, 1),
        "card_gb": T4_USABLE_GB,
        "fits": total <= T4_USABLE_GB,
        "batch": batch,
        "effective_batch": cfg["effective_batch"],
        "hours": round(hours, 2),
        "too_long": hours > SESSION_HOURS,
    }


def warnings(params: int, req: TrainIn, est: dict[str, Any], rows_in_file: int, rows_used: int, hours_left: float | None) -> list[str]:
    out = []
    if not est["fits"] and req.target != "computer":
        better = "Choose QLoRA with 4-bit" if req.quantization != "4bit" else "Choose a smaller model"
        out.append(f"This needs about {est['memory_gb']} GB and the free GPU has {T4_USABLE_GB} GB. {better}.")
    if est["too_long"] and req.target != "computer":
        out.append("This takes longer than one free session. Training will stop in time and save what it learned. Use fewer rounds or rows to finish it.")
    if req.target == "kaggle" and hours_left is not None and est["hours"] > hours_left:
        out.append(f"You have about {hours_left:g} free Kaggle GPU hours left this week, and this needs about {est['hours']:g}.")
    if req.target == "colab" and req.export == "merged" and req.quantization != "16bit" and params * 2 / 1e9 > COLAB_RAM_GB * 0.85:
        out.append("Free Colab has too little memory to save this as one complete model. Choose the small adapter file instead.")
    if rows_used < rows_in_file:
        out.append(f"{rows_used:,} of your {rows_in_file:,} rows will be used.")
    if rows_used < 50:
        out.append("With fewer than 50 examples a model learns style, but few facts. More examples help more than more rounds.")
    return out
