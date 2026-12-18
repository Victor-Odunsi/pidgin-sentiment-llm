"""Shared metrics for every system (TF-IDF baseline, prompted LLM, few-shot LLM, fine-tuned LLM).

Predictions that are not a valid label (unparseable JSON, unknown label) are passed as None.
They are mapped to "invalid": counted as wrong for accuracy and recall, but excluded from the
label set, so macro F1 stays the mean over the 3 real classes.
"""

from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["negative", "positive", "neutral"]
INVALID = "invalid"


def compute_metrics(y_true: list[str], y_pred: list[str | None]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} true vs {len(y_pred)} predicted")
    pred = [p if p in LABELS else INVALID for p in y_pred]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=LABELS, average=None, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "valid_json_rate": round(sum(p != INVALID for p in pred) / len(pred), 4),
        "per_class": {
            lab: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                  "f1": round(float(f), 4), "support": int(s)}
            for lab, p, r, f, s in zip(LABELS, precision, recall, f1, support)
        },
        "confusion": {
            "rows_true": LABELS,
            "cols_pred": LABELS + [INVALID],
            "matrix": confusion_matrix(y_true, pred, labels=LABELS + [INVALID])[:3].tolist(),
        },
    }
