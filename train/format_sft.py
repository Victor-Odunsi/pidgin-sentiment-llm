"""Turn the processed splits into TRL prompt-completion SFT data.

Each row:
  prompt:               [system, user] messages, identical to the zero-shot eval prompt
  completion:           [assistant] message with the JSON answer (the only tokens with loss)
  chat_template_kwargs: {"enable_thinking": false}, so TRL renders the same prompt as inference

Train only: neutral rows are repeated NEUTRAL_REPEAT times (52 -> 416, about 10%), then shuffled.
Dev is written unchanged and used only for eval loss during training.

Usage: uv run python train/format_sft.py   (writes data/processed/sft_{train,dev}.jsonl)
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "eval"))

from common import PROCESSED_DIR, read_processed
from prompts import assistant_message, zero_shot

NEUTRAL_REPEAT = 8
SEED = 0
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def to_sft(row: dict) -> dict:
    return {
        "prompt": zero_shot(row["text"]),
        "completion": [assistant_message(row["label"])],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }


def oversample(rows: list[dict], label: str = "neutral", repeat: int = NEUTRAL_REPEAT) -> list[dict]:
    out = [r for r in rows for _ in range(repeat if r["label"] == label else 1)]
    random.Random(SEED).shuffle(out)
    return out


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(to_sft(r), ensure_ascii=False) + "\n")


def main() -> None:
    train = oversample(read_processed("train"))
    dev = read_processed("dev")
    write(train, PROCESSED_DIR / "sft_train.jsonl")
    write(dev, PROCESSED_DIR / "sft_dev.jsonl")
    for name, rows in [("train", train), ("dev", dev)]:
        counts = Counter(r["label"] for r in rows)
        share = {k: f"{v / len(rows):.1%}" for k, v in counts.items()}
        print(f"sft_{name}: {len(rows)} rows {dict(counts)} {share}")


if __name__ == "__main__":
    main()
