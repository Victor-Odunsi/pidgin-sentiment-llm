"""Tests for the cleaned splits. Skipped until data/prepare.py has been run."""

import json
import sys
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA_DIR))

from common import LABELS, PROCESSED_DIR, normalize, read_processed, read_raw, sha256

pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "test.jsonl").exists(), reason="run `uv run python data/prepare.py` first"
)


def keys(split: str) -> list[str]:
    return [normalize(r["text"]) for r in read_processed(split)]


def test_test_split_is_unchanged():
    raw = read_raw("test")
    processed = read_processed("test")
    assert [(r["ID"], r["tweet"].strip(), r["label"]) for r in raw] == [
        (r["id"], r["text"], r["label"]) for r in processed
    ]


def test_no_leakage_into_test():
    test = set(keys("test"))
    assert not test & set(keys("train"))
    assert not test & set(keys("dev"))


def test_no_dev_train_overlap():
    assert not set(keys("dev")) & set(keys("train"))


@pytest.mark.parametrize("split", ["train", "dev"])
def test_no_duplicates_within_split(split):
    k = keys(split)
    assert len(k) == len(set(k))


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_schema_and_report(split):
    rows = read_processed(split)
    assert all(set(r) == {"id", "text", "label"} and r["label"] in LABELS and r["text"]
               for r in rows)
    report = json.loads((DATA_DIR / "prepare_report.json").read_text())["splits"][split]
    assert report["rows"] == len(rows)
    assert report["jsonl_sha256"] == sha256(PROCESSED_DIR / f"{split}.jsonl")
