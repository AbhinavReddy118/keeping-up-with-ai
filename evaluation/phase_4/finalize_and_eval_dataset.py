"""
Phase 4 Step 1:
1. Finalize the 219 owner-approved AI-assisted provisional reviews into
   `evaluation/phase_4/datasets/approved_relevance_dataset.jsonl`
   with `label_provenance="owner_approved_ai_assisted"` while preserving
   `evaluation/phase_3v/datasets/human_review_sheet.csv`.
2. Run train/val/test relevance evaluation comparing Majority, Keyword,
   MultinomialNB, LogisticRegression, and LinearSVC+Platt.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.relevance.calibration import compute_brier_score, compute_ece
from keeping_up_with_ai.relevance.classifier import predict_keyword_baseline
from keeping_up_with_ai.relevance.features import build_tfidf_feature_union

BLIND_CSV = ROOT / "evaluation" / "phase_3v" / "datasets" / "human_review_sheet.csv"
PROV_CSV = ROOT / "evaluation" / "phase_3v" / "datasets" / "phase_3v_provisional_review.csv"
REAL_JSONL = ROOT / "evaluation" / "phase_3r" / "datasets" / "real_relevance_articles.jsonl"

OUT_DATASETS = ROOT / "evaluation" / "phase_4" / "datasets"
OUT_RESULTS = ROOT / "evaluation" / "phase_4" / "results"


def compute_metrics(y_true: list[int], y_pred: list[int], y_prob: list[float] | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }
    if y_prob is not None and len(set(y_true)) > 1:
        out["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 4)
        out["brier_score"] = round(compute_brier_score(y_true, y_prob), 4)
        out["ece"] = round(compute_ece(y_true, y_prob), 4)
    return out


def main() -> None:
    OUT_DATASETS.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    with BLIND_CSV.open(encoding="utf-8-sig") as f:
        blind_ids = {r["article_id"] for r in csv.DictReader(f)}
    with PROV_CSV.open(encoding="utf-8-sig") as f:
        prov_rows = list(csv.DictReader(f))
    real_map = {
        r["id"]: r
        for r in (json.loads(line) for line in REAL_JSONL.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    assert len(blind_ids) == 219 and len(prov_rows) == 219
    assert blind_ids == {r["article_id"] for r in prov_rows}, "ID mismatch!"

    approved_records: list[dict[str, Any]] = []
    for pr in prov_rows:
        aid = pr["article_id"]
        base = real_map[aid]
        rel = pr["proposed_relevance"].strip().upper()
        imp = pr["proposed_importance"].strip().upper()
        approved_records.append(
            {
                "id": aid,
                "title": base["title"],
                "summary": base.get("summary", ""),
                "link": base.get("link", ""),
                "source": base["source"],
                "source_category": base.get("source_category", ""),
                "published_at": base.get("published_at", ""),
                "approved_relevance": rel,
                "approved_importance": imp,
                "binary_relevant": 1 if rel == "RELEVANT" else (0 if rel == "IRRELEVANT" else None),
                "review_reason": pr.get("review_reason", ""),
                "label_provenance": "owner_approved_ai_assisted",
                "split": base.get("split", "train"),
            }
        )

    out_jsonl = OUT_DATASETS / "approved_relevance_dataset.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in approved_records) + "\n",
        encoding="utf-8",
    )

    # Filter binary-decided items (`RELEVANT` vs `IRRELEVANT`); keep `UNCERTAIN` separate (never coerced to IRRELEVANT)
    decided = [r for r in approved_records if r["binary_relevant"] is not None]
    y_decided = [int(r["binary_relevant"]) for r in decided]

    # Stratified split on decided items so the 7 IRRELEVANT examples appear across train/val/test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    train_idx, temp_idx = next(sss1.split(decided, y_decided))
    train_rows = [decided[i] for i in train_idx]
    temp_rows = [decided[i] for i in temp_idx]
    y_temp = [int(r["binary_relevant"]) for r in temp_rows]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(sss2.split(temp_rows, y_temp))
    val_rows = [temp_rows[i] for i in val_idx]
    test_rows = [temp_rows[i] for i in test_idx]

    y_train = [int(r["binary_relevant"]) for r in train_rows]
    y_val = [int(r["binary_relevant"]) for r in val_rows]
    y_test = [int(r["binary_relevant"]) for r in test_rows]
    min_train_cls = min(Counter(y_train).values())
    cv_folds = max(2, min(3, min_train_cls))

    baselines = {
        "majority_test": compute_metrics(y_test, [1 for _ in test_rows]),
        "keyword_test": compute_metrics(y_test, [predict_keyword_baseline(r) for r in test_rows]),
    }

    ml_results = {}
    for name, pipe in [
        (
            "multinomial_nb",
            Pipeline([("features", build_tfidf_feature_union(include_metadata=False)), ("clf", MultinomialNB(alpha=0.5))]),
        ),
        (
            "logistic_regression",
            Pipeline([("features", build_tfidf_feature_union()), ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42))]),
        ),
        (
            "linear_svc_platt",
            Pipeline([("features", build_tfidf_feature_union()), ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), method="sigmoid", cv=cv_folds))]),
        ),
    ]:
        pipe.fit(train_rows, y_train)
        vp = pipe.predict_proba(val_rows)[:, 1].tolist()
        tp = pipe.predict_proba(test_rows)[:, 1].tolist()
        ml_results[name] = {
            "validation": compute_metrics(y_val, [1 if p >= 0.5 else 0 for p in vp], vp),
            "test": compute_metrics(y_test, [1 if p >= 0.5 else 0 for p in tp], tp),
        }

    summary = {
        "total_approved": len(approved_records),
        "label_provenance": "owner_approved_ai_assisted",
        "relevance_distribution": dict(Counter(r["approved_relevance"] for r in approved_records)),
        "importance_distribution": dict(Counter(r["approved_importance"] for r in approved_records)),
        "decided_binary_splits": {
            "train": dict(Counter(y_train)),
            "validation": dict(Counter(y_val)),
            "test": dict(Counter(y_test)),
        },
        "baselines": baselines,
        "ml_models": ml_results,
        "limitations": [
            "Severe class imbalance: 190 RELEVANT vs 7 IRRELEVANT (and 22 UNCERTAIN excluded from binary target).",
            "Labels are owner_approved_ai_assisted, not independently human-labeled from scratch.",
            "RELEVANCE_SHADOW_MODE=true must remain enabled until more negative examples are collected.",
        ],
    }
    (OUT_RESULTS / "approved_relevance_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
