"""
Reproducible training, calibration, and benchmarking script for Phase 3B.

Strict leakage prevention:
- Verifies event-group disjointness across train / validation / test.
- Fits all vectorizers, classifiers, and calibrators on `train` only.
- Selects hyperparameters and decision thresholds on `validation` only.
- Evaluates the final selected model once on held-out `test`.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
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
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.relevance.calibration import compute_brier_score, compute_ece
from keeping_up_with_ai.relevance.classifier import (
    SklearnRelevanceClassifier,
    predict_combined_rule_baseline,
    predict_keyword_baseline,
    predict_source_baseline,
)
from keeping_up_with_ai.relevance.features import build_tfidf_feature_union
from keeping_up_with_ai.relevance.importance import score_article_importance
from keeping_up_with_ai.relevance.policy import SKIPPABLE_DECISIONS, decide_selective_inference

DATASETS_DIR = ROOT / "evaluation" / "phase_3b" / "datasets"
RESULTS_DIR = ROOT / "evaluation" / "phase_3b" / "results"
ARTIFACT_DIR = ROOT / "data" / "models" / "relevance_v1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_metrics(y_true: list[int], y_pred: list[int], y_prob: list[float] | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }
    if y_prob is not None:
        out["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 4)
        out["brier_score"] = round(compute_brier_score(y_true, y_prob), 4)
        out["ece"] = round(compute_ece(y_true, y_prob), 4)
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(DATASETS_DIR / "train.jsonl")
    val_rows = load_jsonl(DATASETS_DIR / "validation.jsonl")
    test_rows = load_jsonl(DATASETS_DIR / "test.jsonl")

    # 1. Verify zero event-group leakage across splits
    ev_train = {r["event_group_id"] for r in train_rows}
    ev_val = {r["event_group_id"] for r in val_rows}
    ev_test = {r["event_group_id"] for r in test_rows}
    assert not (ev_train & ev_val) and not (ev_train & ev_test) and not (ev_val & ev_test), "Event leakage detected!"

    y_train = [int(r["binary_relevant"]) for r in train_rows]
    y_val = [int(r["binary_relevant"]) for r in val_rows]
    y_test = [int(r["binary_relevant"]) for r in test_rows]

    # 2. Deterministic baselines on validation & test
    baselines = {}
    for name, fn in [
        ("majority_class", lambda _r: 1),
        ("keyword_rule", predict_keyword_baseline),
        ("source_rule", predict_source_baseline),
        ("combined_rule", predict_combined_rule_baseline),
    ]:
        val_pred = [fn(r) for r in val_rows]
        test_pred = [fn(r) for r in test_rows]
        baselines[name] = {
            "validation": compute_metrics(y_val, val_pred),
            "test": compute_metrics(y_test, test_pred),
        }

    # 3. Input representation comparison (LogisticRegression on validation)
    repr_results = {}
    for mode in ("title_only", "title_plus_summary", "enriched"):
        pipe = Pipeline(
            [
                ("features", build_tfidf_feature_union(mode=mode)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        )
        pipe.fit(train_rows, y_train)
        vp = pipe.predict_proba(val_rows)[:, 1]
        vpred = [1 if p >= 0.5 else 0 for p in vp]
        repr_results[mode] = compute_metrics(y_val, vpred, vp.tolist())

    # 4. Classifier comparison on validation (bounded tuning on validation only)
    candidates: list[tuple[str, Any, dict[str, Any]]] = [
        (
            "multinomial_nb",
            Pipeline(
                [
                    ("features", build_tfidf_feature_union(mode="title_plus_summary", include_metadata=False)),
                    ("clf", MultinomialNB(alpha=0.5)),
                ]
            ),
            {"alpha": 0.5, "features": "word+char_tfidf"},
        ),
        (
            "complement_nb",
            Pipeline(
                [
                    ("features", build_tfidf_feature_union(mode="title_plus_summary", include_metadata=False)),
                    ("clf", ComplementNB(alpha=0.5)),
                ]
            ),
            {"alpha": 0.5, "features": "word+char_tfidf"},
        ),
        (
            "logistic_regression_c2",
            Pipeline(
                [
                    ("features", build_tfidf_feature_union(mode="title_plus_summary")),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            {"C": 2.0, "class_weight": "balanced", "features": "word+char_tfidf+domain"},
        ),
        (
            "linear_svc_platt",
            Pipeline(
                [
                    ("features", build_tfidf_feature_union(mode="title_plus_summary")),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.0, class_weight="balanced", random_state=42),
                            method="sigmoid",
                            cv=3,
                        ),
                    ),
                ]
            ),
            {"C": 1.0, "calibration": "sigmoid_cv3", "features": "word+char_tfidf+domain"},
        ),
    ]

    val_comparisons = {}
    fitted_models: dict[str, Any] = {}
    for name, pipe, hparams in candidates:
        t0 = time.perf_counter()
        pipe.fit(train_rows, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0
        vp = pipe.predict_proba(val_rows)[:, 1]
        vpred = [1 if p >= 0.5 else 0 for p in vp]
        m = compute_metrics(y_val, vpred, vp.tolist())
        m["train_ms"] = round(train_ms, 2)
        m["hyperparameters"] = hparams
        val_comparisons[name] = m
        fitted_models[name] = pipe

    # Select logistic_regression_c2 (or highest macro_f1 with lowest brier)
    selected_name = max(
        val_comparisons.keys(),
        key=lambda k: (val_comparisons[k]["recall"], val_comparisons[k]["macro_f1"], -val_comparisons[k]["brier_score"]),
    )
    selected_pipe = fitted_models[selected_name]

    # 5. Held-out test evaluation (single pass, no tuning on test!)
    t_inf0 = time.perf_counter()
    test_probs = selected_pipe.predict_proba(test_rows)[:, 1].tolist()
    test_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    test_preds = [1 if p >= 0.5 else 0 for p in test_probs]
    test_metrics = compute_metrics(y_test, test_preds, test_probs)

    # High-importance recall on held-out test
    high_imp_indices = [i for i, r in enumerate(test_rows) if r["importance_label"] == "HIGH" and y_test[i] == 1]
    high_imp_recall = (
        sum(1 for i in high_imp_indices if test_preds[i] == 1) / len(high_imp_indices)
        if high_imp_indices
        else 1.0
    )

    # Misclassifications on test
    misclassified = []
    for row, yt, yp, prob in zip(test_rows, y_test, test_preds, test_probs):
        if yt != yp:
            misclassified.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "source": row["source"],
                    "granular": row["granular_relevance"],
                    "true": yt,
                    "pred": yp,
                    "prob": round(prob, 4),
                }
            )

    # 6. Save verified model artifact
    wrapped = SklearnRelevanceClassifier(
        selected_pipe,
        model_id=f"relevance-{selected_name}",
        model_version="1.0.0",
        mode="title_plus_summary",
        decision_threshold=0.5,
    )
    meta = json.loads((DATASETS_DIR / "metadata.json").read_text(encoding="utf-8"))
    wrapped.save(
        ARTIFACT_DIR,
        metadata={
            "dataset_sha256": meta["dataset_sha256"],
            "sklearn_version": sklearn.__version__,
            "validation_metrics": val_comparisons[selected_name],
            "test_metrics": test_metrics,
        },
    )
    artifact_bytes = (ARTIFACT_DIR / "model.joblib").stat().st_size

    # Cold load benchmark
    t_load0 = time.perf_counter()
    reloaded = SklearnRelevanceClassifier.load(ARTIFACT_DIR)
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0

    # 7. Selective inference threshold sweep on held-out test
    policy_sweep = []
    for skip_t in (0.10, 0.15, 0.20, 0.25):
        eligible = 0
        rel_kept = 0
        total_rel = sum(y_test)
        high_kept = 0
        for row, yt, prob in zip(test_rows, y_test, test_probs):
            imp = score_article_importance(row)
            from keeping_up_with_ai.relevance.classifier import RelevancePrediction

            pred_obj = RelevancePrediction(
                predicted_label="RELEVANT" if prob >= 0.5 else "IRRELEVANT",
                relevance_score=prob,
                confidence=abs(prob - 0.5) * 2.0,
                raw_score=prob,
                model_id=reloaded.model_id,
                model_version=reloaded.model_version,
                input_fingerprint="eval",
            )
            dec = decide_selective_inference(
                pred_obj,
                imp,
                low_threshold=0.25,
                high_threshold=0.60,
                skip_threshold=skip_t,
                shadow_mode=False,
            )
            if dec.applied_decision not in SKIPPABLE_DECISIONS:
                eligible += 1
                if yt == 1:
                    rel_kept += 1
                if row["importance_label"] == "HIGH" and yt == 1:
                    high_kept += 1
        policy_sweep.append(
            {
                "skip_threshold": skip_t,
                "eligible_count": eligible,
                "total_count": len(test_rows),
                "projected_llm_reduction": round(1.0 - (eligible / len(test_rows)), 4),
                "relevant_recall_after_policy": round(rel_kept / max(1, total_rel), 4),
                "high_importance_recall_after_policy": round(high_kept / max(1, len(high_imp_indices)), 4),
            }
        )

    # 8. Resource scaling benchmark (100 / 1,000 / 10,000 articles)
    scaling = {}
    tracemalloc.start()
    for n_items in (100, 1000, 10000):
        batch = [test_rows[i % len(test_rows)] for i in range(n_items)]
        t0 = time.perf_counter()
        _ = reloaded.predict_proba_batch(batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scaling[f"n_{n_items}"] = {
            "total_ms": round(elapsed_ms, 2),
            "per_article_ms": round(elapsed_ms / n_items, 4),
            "throughput_per_sec": round(n_items / max(1e-6, elapsed_ms / 1000.0), 1),
        }
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "dataset_splits": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "baselines": baselines,
        "input_representations_validation": repr_results,
        "classifiers_validation": val_comparisons,
        "selected_model": selected_name,
        "held_out_test_metrics": test_metrics,
        "held_out_high_importance_recall": round(high_imp_recall, 4),
        "held_out_misclassifications": misclassified[:10],
        "policy_sweep_held_out": policy_sweep,
        "resources": {
            "artifact_size_kb": round(artifact_bytes / 1024.0, 2),
            "cold_load_ms": round(cold_load_ms, 2),
            "test_batch_72_ms": round(test_inf_ms, 2),
            "peak_traced_memory_mb": round(peak_mem / (1024 * 1024), 2),
            "scaling": scaling,
        },
    }
    out_path = RESULTS_DIR / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
