"""Classical baseline: TF-IDF (char + word n-grams) + logistic regression.

The bar the LLMs must clear. Character n-grams help with Pidgin spelling variation
(e.g. "dat"/"that", "dey"/"de"). class_weight="balanced" counters the rare neutral class.

alpha (regularization strength, = 1/C in older scikit-learn) is chosen on dev by macro F1. The test split is only
scored with --final, in Stage 6, together with the other systems.

Usage:
    uv run python eval/baseline_tfidf.py           # select alpha on dev, report dev metrics
    uv run python eval/baseline_tfidf.py --final   # also score the held-out test split
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "eval"))
from common import LABELS, read_processed
from metrics import compute_metrics

OUT_DIR = ROOT / "outputs" / "baseline_tfidf"
ALPHA_GRID = [10.0, 3.0, 1.0, 0.3, 0.1]  # larger alpha = stronger regularization
SEED = 0


def build(alpha: float) -> Pipeline:
    features = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, lowercase=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                 sublinear_tf=True, lowercase=True)),
    ])
    clf = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000, random_state=SEED)
    return Pipeline([("features", features), ("clf", clf)])


def xy(split: str) -> tuple[list[str], list[str]]:
    rows = read_processed(split)
    return [r["text"] for r in rows], [r["label"] for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="score the held-out test split")
    args = parser.parse_args()

    x_train, y_train = xy("train")
    x_dev, y_dev = xy("dev")

    print("alpha sweep (dev macro F1):")
    scores = {}
    for a in ALPHA_GRID:
        pred = build(a).fit(x_train, y_train).predict(x_dev)
        scores[a] = f1_score(y_dev, pred, labels=LABELS, average="macro")
        print(f"  alpha={a:<5} macro_f1={scores[a]:.4f}")
    best_alpha = max(scores, key=scores.get)

    model = build(best_alpha).fit(x_train, y_train)
    dev_pred = list(model.predict(x_dev))
    results = {"system": "tfidf_logreg", "best_alpha": best_alpha, "dev": compute_metrics(y_dev, dev_pred)}
    print(f"\nbest alpha={best_alpha}\n[dev]")
    print(classification_report(y_dev, dev_pred, labels=LABELS, digits=3, zero_division=0))

    if args.final:
        x_test, y_test = xy("test")
        test_pred = list(model.predict(x_test))
        results["test"] = compute_metrics(y_test, test_pred)
        print("[test]")
        print(classification_report(y_test, test_pred, labels=LABELS, digits=3, zero_division=0))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {(OUT_DIR / 'metrics.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
