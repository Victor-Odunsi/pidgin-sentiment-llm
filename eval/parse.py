"""Turn raw model output into a label, or None if invalid.

Rule (same for every LLM system): strip any <think>...</think> block, take the first {...}
object in the output, parse it as JSON, read "sentiment", lowercase and strip it. Valid only if
it is one of LABELS. Anything else (prose, broken JSON, unknown label) returns None, which the
metrics count as wrong and report through valid_json_rate.
"""

from __future__ import annotations

import json
import re

LABELS = ["negative", "positive", "neutral"]
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


def parse_sentiment(output: str) -> str | None:
    text = _THINK.sub("", output)
    match = _OBJECT.search(text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("sentiment"), str):
        return None
    label = obj["sentiment"].strip().lower()
    return label if label in LABELS else None
