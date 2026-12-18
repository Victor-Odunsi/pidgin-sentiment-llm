import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from parse import parse_sentiment
from prompts import SYSTEM_PROMPT, assistant_message, few_shot, pick_few_shot, zero_shot


@pytest.mark.parametrize("output,expected", [
    ('{"sentiment": "positive"}', "positive"),
    ('  {"sentiment": "Negative "}\n', "negative"),
    ('<think>\n\n</think>\n\n{"sentiment": "neutral"}', "neutral"),
    ('Sure! {"sentiment": "positive"} because...', "positive"),
    ('The sentiment is positive', None),
    ('{"sentiment": "mixed"}', None),
    ('{"sentiment": positive}', None),
    ('{"label": "positive"}', None),
    ('', None),
])
def test_parse(output, expected):
    assert parse_sentiment(output) == expected


def test_assistant_message_round_trips_through_parser():
    for lab in ["negative", "positive", "neutral"]:
        assert parse_sentiment(assistant_message(lab)["content"]) == lab


def test_prompts_share_system_prefix():
    zs = zero_shot("abeg")
    fs = few_shot("abeg", [{"text": "x", "label": "positive"}])
    assert zs[0] == fs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert zs[-1] == fs[-1] == {"role": "user", "content": "Tweet: abeg"}
    assert json.loads(fs[2]["content"]) == {"sentiment": "positive"}


def test_pick_few_shot_is_balanced_and_deterministic():
    rows = [{"id": f"{lab}{i}", "text": "t", "label": lab}
            for lab in ["negative", "positive", "neutral"] for i in range(10)]
    a, b = pick_few_shot(rows, per_class=2, seed=0), pick_few_shot(rows, per_class=2, seed=0)
    assert a == b
    assert [r["label"] for r in a] == ["negative", "positive", "neutral"] * 2
