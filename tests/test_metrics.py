import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from metrics import compute_metrics


def test_perfect():
    y = ["negative", "positive", "neutral"]
    m = compute_metrics(y, y)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["valid_json_rate"] == 1.0


def test_invalid_counts_as_wrong_but_not_a_class():
    y_true = ["negative", "negative", "positive", "neutral"]
    y_pred = ["negative", None, "positive", "banana"]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == 0.5
    assert m["valid_json_rate"] == 0.5
    assert m["per_class"]["negative"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667,
                                          "support": 2}
    assert m["per_class"]["neutral"]["f1"] == 0.0  # never predicted: 0/0 precision -> 0
    assert m["macro_f1"] == round((2 / 3 + 1.0 + 0.0) / 3, 4)
    assert m["confusion"]["matrix"] == [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]]


def test_length_mismatch():
    with pytest.raises(ValueError):
        compute_metrics(["negative"], [])
