"""Data integrity tests. Skipped if data/raw has not been downloaded yet."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MANIFEST = json.loads((DATA_DIR / "manifest.json").read_text())
LABELS = {"positive", "negative", "neutral"}

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "raw").exists(), reason="run `uv run python data/download.py` first"
)


def read(split: str) -> list[dict]:
    path = DATA_DIR / MANIFEST["files"][split]["file"]
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_hash_matches_manifest(split):
    meta = MANIFEST["files"][split]
    assert hashlib.sha256((DATA_DIR / meta["file"]).read_bytes()).hexdigest() == meta["sha256"]


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_labels_and_row_count(split):
    rows = read(split)
    assert len(rows) == MANIFEST["files"][split]["rows"]
    assert {r["label"] for r in rows} == LABELS


def test_ids_do_not_overlap():
    ids = {s: {r["ID"] for r in read(s)} for s in ["train", "dev", "test"]}
    assert not ids["test"] & (ids["train"] | ids["dev"])
    assert not ids["train"] & ids["dev"]
