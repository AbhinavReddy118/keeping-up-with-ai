"""
Phase 3R Real-World ML Evaluation:
1. Evaluates the Phase 3B synthetic-trained `multinomial_nb` artifact on 219 real RSS articles.
2. Trains and evaluates `MultinomialNB`, `LogisticRegression`, `LinearSVC+Platt`, and
   deterministic baselines on the chronological real-world bootstrap split (`train` / `val` / `test`).
3. Exports a 25-article disagreement/borderline `manual_review_batch.jsonl` for human review.

Note: `heuristic_relevant` is `heuristic_bootstrap_needs_review` — not human ground truth.
"""

from __future__ import annotations

import json
import sys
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
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.relevance.calibration import compute_brier_score, compute_ece
from keeping_up_with_ai.relevance.classifier import (
    SklearnRelevanceClassifier,
    predict_combined_rule_baseline,
    predict_keyword_baseline,
)
from keeping_up_with_ai.relevance.features import build_tfidf_feature_union

DATASETS_DIR = ROOT / "evaluation" / "phase_3r" / "datasets"
RESULTS_DIR = ROOT / "evaluation" / "phase_3r" / "results"
SYNTHETIC_ARTIFACT = ROOT / "data" / "models" / "relevance_v1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(y_true: list[int], y_pred: list[int], y_prob: list[float] | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }
    if y_prob is not None:
        out["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 4)
        out["brier_score"] = round(compute_brier_score(y_true, y_prob), 4)
        out["ece"] = round(compute_ece(y_true, y_prob), 4)
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(DATASETS_DIR / "real_relevance_articles.jsonl")
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    test_rows = [r for r in rows if r["split"] == "test"]

    y_all = [int(r["heuristic_relevant"]) for r in rows]
    y_train = [int(r["heuristic_relevant"]) for r in train_rows]
    y_val = [int(r["heuristic_relevant"]) for r in val_rows]
    y_test = [int(r["heuristic_relevant"]) for r in test_rows]

    # 1. Synthetic-trained model evaluated on all 219 real-world articles
    syn_clf = SklearnRelevanceClassifier.load(SYNTHETIC_ARTIFACT)
    syn_probs = syn_clf.predict_proba_batch(rows)
    syn_preds = [1 if p >= 0.5 else 0 for p in syn_probs]
    syn_on_real = metrics(y_all, syn_preds, syn_probs)

    # Export up to 25 disagreement / uncertain examples for human review
    disagreements = []
    for r, yt, yp, prob in zip(rows, y_all, syn_preds, syn_probs):
        if yt != yp or (0.35 <= prob <= 0.65):
            disagreements.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "source": r["source"],
                    "heuristic_relevant": yt,
                    "synthetic_pred": yp,
                    "synthetic_prob": round(prob, 4),
                    "label_provenance": r["label_provenance"],
                }
            )
    review_batch = disagreements[:25]
    (DATASETS_DIR / "manual_review_batch.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in review_batch) + "\n",
        encoding="utf-8",
    )

    # 2. Real-world bootstrap baseline & ML comparison (train -> val -> test)
    real_baselines = {
        "keyword_rule_test": metrics(y_test, [predict_keyword_baseline(r) for r in test_rows]),
        "combined_rule_test": metrics(y_test, [predict_combined_rule_baseline(r) for r in test_rows]),
    }

    models = {
        "multinomial_nb": Pipeline(
            [
                ("features", build_tfidf_feature_union(mode="title_plus_summary", include_metadata=False)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
        "logistic_regression_c2": Pipeline(
            [
                ("features", build_tfidf_feature_union(mode="title_plus_summary")),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "linear_svc_platt": Pipeline(
            [
                ("features", build_tfidf_feature_union(mode="title_plus_summary")),
                ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
            ]
        ),
    }

    real_ml = {}
    for name, pipe in models.items():
        pipe.fit(train_rows, y_train)
        vp = pipe.predict_proba(val_rows)[:, 1].tolist()
        vpred = [1 if p >= 0.5 else 0 for p in vp]
        tp = pipe.predict_proba(test_rows)[:, 1].tolist()
        tpred = [1 if p >= 0.5 else 0 for p in tp]
        real_ml[name] = {
            "validation": metrics(y_val, vpred, vp),
            "test": metrics(y_test, tpred, tp),
        }

    report = {
        "total_real_articles": len(rows),
        "splits": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "label_provenance": "heuristic_bootstrap_needs_review",
        "synthetic_model_on_real_219": syn_on_real,
        "manual_review_batch_exported": len(review_batch),
        "sample_disagreements": review_batch[:8],
        "real_baselines": real_baselines,
        "real_ml_models": real_ml,
    }
    (RESULTS_DIR / "real_world_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
