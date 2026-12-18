"""Run an LLM (base or base + LoRA adapter) over a split and score it. Needs a GPU (Colab).

Greedy decoding, batched, left padding, Qwen3 thinking mode off.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import torch
from metrics import compute_metrics
from parse import parse_sentiment
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 16  # {"sentiment": "negative"} is about 8 tokens


def load(model_id: str, adapter: str | None = None):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # decoder-only models must be left-padded for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto"  # T4 has no bf16 support
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.inference_mode()
def generate(model, tok, conversations: list[list[dict]], batch_size: int = 32) -> list[str]:
    prompts = [
        tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
        for c in conversations
    ]
    # Sort by length so each batch has little padding, then restore the original order.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs: list[str] = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                    add_special_tokens=False).to(model.device)
        out = model.generate(**batch, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                             pad_token_id=tok.pad_token_id)
        new_tokens = out[:, batch["input_ids"].shape[1]:]
        for i, text in zip(idx, tok.batch_decode(new_tokens, skip_special_tokens=True)):
            outputs[i] = text
    return outputs


def evaluate(name: str, model, tok, rows: list[dict], build: Callable[[str], list[dict]],
             out_dir: Path, batch_size: int = 32) -> dict:
    """Run `build(text)` conversations for each row, parse, score, and save everything."""
    t0 = time.perf_counter()
    raw = generate(model, tok, [build(r["text"]) for r in rows], batch_size=batch_size)
    seconds = time.perf_counter() - t0
    preds = [parse_sentiment(o) for o in raw]

    metrics = compute_metrics([r["label"] for r in rows], preds)
    metrics.update({"system": name, "seconds": round(seconds, 1),
                    "examples_per_second": round(len(rows) / seconds, 2)})

    out = out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, o, p in zip(rows, raw, preds):
            f.write(json.dumps({"id": r["id"], "label": r["label"], "pred": p, "raw": o},
                               ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
