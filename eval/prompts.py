"""Prompts shared by the prompted baselines, fine-tuning data and serving.

Every request starts with the same system prompt. This matters twice:
- fine-tuning uses the same chat format, so the model learns exactly what it will be asked at inference;
- in serving, an identical prefix is what vLLM prefix caching can reuse (Stage 8).
"""

from __future__ import annotations

import json
import random

LABELS = ["negative", "positive", "neutral"]

SYSTEM_PROMPT = """You classify the sentiment of Nigerian Pidgin tweets. Tweets may mix Pidgin, English and Yoruba, and may contain slang, typos or unusual spelling.

Labels:
- positive: the writer expresses approval, happiness, praise, love, gratitude, hope or excitement.
- negative: the writer expresses anger, sadness, complaint, insult, fear, mockery or disapproval.
- neutral: no clear positive or negative feeling, for example a question, a plain statement or news.

Reply with JSON only, in exactly this form: {"sentiment": "positive"}, {"sentiment": "negative"} or {"sentiment": "neutral"}."""


def user_message(text: str) -> dict:
    return {"role": "user", "content": f"Tweet: {text}"}


def assistant_message(label: str) -> dict:
    return {"role": "assistant", "content": json.dumps({"sentiment": label})}


def zero_shot(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, user_message(text)]


def pick_few_shot(train_rows: list[dict], per_class: int = 2, seed: int = 0) -> list[dict]:
    """Pick `per_class` training examples per label, interleaved (neg, pos, neu, neg, ...).

    Examples come from train only, so dev and test stay unseen. Fixed seed for reproducibility.
    """
    rng = random.Random(seed)
    by_label = {lab: [r for r in train_rows if r["label"] == lab] for lab in LABELS}
    picked = {lab: rng.sample(rows, per_class) for lab, rows in by_label.items()}
    return [picked[lab][i] for i in range(per_class) for lab in LABELS]


def few_shot(text: str, examples: list[dict]) -> list[dict]:
    """Examples as previous chat turns, then the real tweet."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages += [user_message(ex["text"]), assistant_message(ex["label"])]
    messages.append(user_message(text))
    return messages
