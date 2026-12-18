"""Shared helpers for the data scripts and tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_MANIFEST = DATA_DIR / "manifest.json"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS = ["train", "dev", "test"]
LABELS = ["negative", "positive", "neutral"]


def manifest() -> dict:
    return json.loads(RAW_MANIFEST.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_raw(split: str) -> list[dict]:
    """Rows of a raw TSV split as dicts with keys ID, tweet, label."""
    path = DATA_DIR / manifest()["files"][split]["file"]
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def read_processed(split: str) -> list[dict]:
    """Rows of a processed JSONL split as dicts with keys id, text, label."""
    path = PROCESSED_DIR / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def normalize(text: str) -> str:
    """Aggressive normalization used only to detect duplicates, never for model input."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"@user", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)  # drops punctuation and emoji
    text = re.sub(r"_+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
