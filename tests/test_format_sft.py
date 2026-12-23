import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

from format_sft import NEUTRAL_REPEAT, oversample, to_sft

ROW = {"id": "x", "text": "na love dey sweet you dey go", "label": "positive"}


def test_to_sft_shape():
    ex = to_sft(ROW)
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert ex["completion"] == [{"role": "assistant", "content": '{"sentiment": "positive"}'}]
    assert ex["chat_template_kwargs"] == {"enable_thinking": False}


def test_oversample_counts():
    rows = [{"label": "negative"}] * 5 + [{"label": "neutral"}] * 2
    out = oversample(rows)
    assert Counter(r["label"] for r in out) == {"negative": 5, "neutral": 2 * NEUTRAL_REPEAT}


def test_training_text_matches_inference_prompt():
    """The text TRL trains on must be: exact eval prompt + JSON answer + end-of-turn."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-4B tokenizer not cached")
    ex = to_sft(ROW)
    kw = ex["chat_template_kwargs"]
    prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False, **kw)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert full.startswith(prompt)
    assert full[len(prompt):].strip() == json.dumps({"sentiment": "positive"}) + "<|im_end|>"
