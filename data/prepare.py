"""Clean the AfriSenti pcm splits and write JSONL to data/processed/.

Rules (see docs/NOTES.md, 2026-12-18):
- test:  unchanged. Verified against the manifest hash, converted to JSONL as is.
- train: drop tweets whose normalized text is in test; dedupe; drop duplicate groups with conflicting labels.
- dev:   drop tweets whose normalized text is in test or in raw train; dedupe; drop conflicting groups.
Duplicates are matched on normalize(text). The first occurrence (file order) of a group is kept.
Model input keeps the original tweet text (only surrounding whitespace is stripped).

Writes data/processed/{train,dev,test}.jsonl (git-ignored, contains tweets) and
data/prepare_report.json (committed: counts and dropped IDs only, no tweet text).

Usage:
    uv run python data/prepare.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from common import (
    DATA_DIR,
    LABELS,
    PROCESSED_DIR,
    SPLITS,
    manifest,
    normalize,
    read_raw,
    sha256,
)

REPORT = DATA_DIR / "prepare_report.json"


def clean(rows: list[dict], exclude: set[str]) -> tuple[list[dict], dict[str, list[str]]]:
    """Remove rows whose normalized text is in `exclude`, then dedupe within the split."""
    dropped: dict[str, list[str]] = {"leak": [], "duplicate": [], "conflicting_label": []}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = normalize(r["tweet"])
        if key in exclude:
            dropped["leak"].append(r["ID"])
        else:
            groups[key].append(r)

    kept = []
    for group in groups.values():  # dicts keep insertion order, so output follows file order
        if len({r["label"] for r in group}) > 1:
            dropped["conflicting_label"].extend(r["ID"] for r in group)
            continue
        kept.append(group[0])
        dropped["duplicate"].extend(r["ID"] for r in group[1:])
    return kept, dropped


def to_record(r: dict) -> dict:
    return {"id": r["ID"], "text": r["tweet"].strip(), "label": r["label"]}


def write_jsonl(split: str, rows: list[dict]) -> None:
    path = PROCESSED_DIR / f"{split}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(to_record(r), ensure_ascii=False) + "\n")


def main() -> None:
    test_meta = manifest()["files"]["test"]
    if sha256(DATA_DIR / test_meta["file"]) != test_meta["sha256"]:
        raise SystemExit("raw test file does not match manifest; run data/download.py --check")

    raw = {s: read_raw(s) for s in SPLITS}
    test_keys = {normalize(r["tweet"]) for r in raw["test"]}
    train_keys = {normalize(r["tweet"]) for r in raw["train"]}

    train, train_dropped = clean(raw["train"], exclude=test_keys)
    dev, dev_dropped = clean(raw["dev"], exclude=test_keys | train_keys)
    out = {"train": train, "dev": dev, "test": raw["test"]}

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"raw_test_sha256": test_meta["sha256"], "splits": {}}
    for split in SPLITS:
        write_jsonl(split, out[split])
        counts = Counter(r["label"] for r in out[split])
        dropped = {"train": train_dropped, "dev": dev_dropped}.get(split, {})
        report["splits"][split] = {
            "raw_rows": len(raw[split]),
            "rows": len(out[split]),
            "labels": {lab: counts[lab] for lab in LABELS},
            "dropped_counts": {k: len(v) for k, v in dropped.items()},
            "dropped_ids": dropped,
            "jsonl_sha256": sha256(PROCESSED_DIR / f"{split}.jsonl"),
        }
        print(f"{split:<6} {len(raw[split])} -> {len(out[split])}  labels={dict(counts)}  "
              f"dropped={report['splits'][split]['dropped_counts']}")

    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {REPORT.relative_to(DATA_DIR.parent)} and data/processed/*.jsonl")


if __name__ == "__main__":
    main()
