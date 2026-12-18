"""Download the AfriSenti Nigerian Pidgin (pcm) splits and write a manifest.

Source: https://github.com/afrisenti-semeval/afrisent-semeval-2023 (CC BY 4.0).
Pinned to a commit so the data cannot change under us. The tweets are not committed to this repo.

Usage:
    uv run python data/download.py           # download (or verify existing files) and write manifest
    uv run python data/download.py --check   # only verify local files against the committed manifest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import httpx

REPO = "afrisenti-semeval/afrisent-semeval-2023"
COMMIT = "5aec3cfcf87b59f885e98641f72e52182776429d"  # main as of 2024-01-10
LICENSE = "CC BY 4.0"

# Expected data rows (header excluded). The HF card's counts are one higher, likely counting the header.
SPLITS = {
    "train": ("SubtaskA/train/pcm_train.tsv", 5121),
    "dev": ("SubtaskA/dev/pcm_dev.tsv", 1281),
    "test": ("SubtaskA/test/pcm_test.tsv", 4154),
}
EXPECTED_COLUMNS = ["ID", "tweet", "label"]

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
MANIFEST = DATA_DIR / "manifest.json"


def url_for(path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_rows(path: Path) -> int:
    """Count rows with a real TSV parser, not wc -l, so quoted newlines are handled."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        if header != EXPECTED_COLUMNS:
            raise ValueError(f"{path.name}: unexpected header {header}")
        return sum(1 for _ in reader)


def download(client: httpx.Client, url: str, dest: Path) -> None:
    resp = client.get(url, follow_redirects=True, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def build_manifest() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    with httpx.Client() as client:
        for split, (path, expected) in SPLITS.items():
            dest = RAW_DIR / f"pcm_{split}.tsv"
            url = url_for(path)
            if not dest.exists():
                print(f"downloading {split}: {url}")
                download(client, url, dest)
            rows = count_rows(dest)
            if rows != expected:
                raise SystemExit(f"{split}: expected {expected} rows, got {rows}")
            files[split] = {
                "url": url,
                "file": str(dest.relative_to(DATA_DIR)),
                "rows": rows,
                "sha256": sha256(dest),
            }
            print(f"ok {split}: {rows} rows")
    return {"source": f"https://github.com/{REPO}", "commit": COMMIT, "license": LICENSE,
            "files": files}


def check() -> None:
    manifest = json.loads(MANIFEST.read_text())
    for split, meta in manifest["files"].items():
        path = DATA_DIR / meta["file"]
        if not path.exists():
            raise SystemExit(f"{split}: missing {path}, run data/download.py")
        if sha256(path) != meta["sha256"]:
            raise SystemExit(f"{split}: sha256 mismatch for {path}")
    print("all files match manifest")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify local files only")
    args = parser.parse_args()

    if args.check:
        check()
        return

    manifest = build_manifest()
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text())
        if old["files"] != manifest["files"]:
            sys.exit("downloaded files differ from committed manifest; investigate before overwriting")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
