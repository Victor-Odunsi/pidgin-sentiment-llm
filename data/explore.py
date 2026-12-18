"""Explore the raw AfriSenti pcm splits: labels, token lengths, duplicates, leakage, samples.

Named explore.py (not inspect.py) so it does not shadow Python's stdlib `inspect` module.

Usage:
    uv run python data/explore.py [--samples 10] [--seed 0]
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict

from common import LABELS, SPLITS, normalize
from common import read_raw as read

TOKENIZER = "Qwen/Qwen3-4B"  # same tokenizer as Qwen3-1.7B


def pct(n: int, total: int) -> str:
    return f"{n:>5} ({100 * n / total:5.1f}%)"


def quantiles(values: list[int]) -> dict:
    v = sorted(values)

    def q(p: float) -> int:
        return v[min(len(v) - 1, round(p * (len(v) - 1)))]

    return {"min": v[0], "p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "max": v[-1]}


def section(title: str) -> None:
    print(f"\n## {title}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = {s: read(s) for s in SPLITS}

    section("1. Label distribution")
    for s in SPLITS:
        c = Counter(r["label"] for r in data[s])
        n = len(data[s])
        print(f"{s:<6} n={n:<5} " + "  ".join(f"{lab}={pct(c[lab], n)}" for lab in LABELS))

    section(f"2. Token length per tweet ({TOKENIZER} tokenizer, tweet text only)")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    for s in SPLITS:
        lens = [len(tok(r["tweet"], add_special_tokens=False)["input_ids"]) for r in data[s]]
        print(f"{s:<6} {quantiles(lens)}")
    chars = [len(r["tweet"]) for s in SPLITS for r in data[s]]
    print(f"chars (all splits) {quantiles(chars)}")

    section("3. Empty texts and duplicates within each split")
    for s in SPLITS:
        rows = data[s]
        empty = sum(1 for r in rows if not normalize(r["tweet"]))
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[r["tweet"]].append(r)
        exact_dup_rows = sum(len(g) - 1 for g in groups.values() if len(g) > 1)
        conflicting = [g for g in groups.values() if len({r["label"] for r in g}) > 1]

        norm_groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            norm_groups[normalize(r["tweet"])].append(r)
        norm_dup_rows = sum(len(g) - 1 for k, g in norm_groups.items() if k and len(g) > 1)
        norm_conflicting = [g for k, g in norm_groups.items()
                            if k and len({r["label"] for r in g}) > 1]
        print(f"{s:<6} empty_after_norm={empty}  exact_dup_rows={exact_dup_rows} "
              f"(conflicting_label_groups={len(conflicting)})  "
              f"normalized_dup_rows={norm_dup_rows} "
              f"(conflicting_label_groups={len(norm_conflicting)})")
        for g in norm_conflicting[:3]:
            print("   conflict:", [(r["ID"], r["label"], r["tweet"][:70]) for r in g])

    section("4. Overlap with test (leakage)")
    test_exact = {r["tweet"] for r in data["test"]}
    test_norm = {normalize(r["tweet"]) for r in data["test"]} - {""}
    for s in ["train", "dev"]:
        exact = [r for r in data[s] if r["tweet"] in test_exact]
        norm = [r for r in data[s] if normalize(r["tweet"]) in test_norm]
        print(f"{s:<6}-> test  exact={len(exact)}  normalized={len(norm)}")
        for r in norm[:3]:
            print(f"   e.g. {r['ID']} [{r['label']}] {r['tweet'][:80]}")
    train_norm = {normalize(r["tweet"]) for r in data["train"]} - {""}
    dev_in_train = sum(1 for r in data["dev"] if normalize(r["tweet"]) in train_norm)
    print(f"dev   -> train normalized={dev_in_train}")

    section(f"5. Random samples from train ({args.samples} per label, seed={args.seed})")
    rng = random.Random(args.seed)
    for lab in LABELS:
        pool = [r for r in data["train"] if r["label"] == lab]
        print(f"\n[{lab}]")
        for r in rng.sample(pool, min(args.samples, len(pool))):
            print(f" - {r['tweet'][:140]}")


if __name__ == "__main__":
    main()
