"""
Evaluate Phase 4.3a clustering improvements and isolated historical re-clustering.

1. Evaluates pairwise precision/recall/F1, false merges, false splits, B-cubed F1,
   and arrival-order sensitivity on Phase 3A labeled event fixtures.
2. Runs `rebuild_clusters_in_isolated_copy` on `data/news_digest.db` into an isolated
   preview DB (`evaluation/phase_4_3/results/reclustered_preview.db`) without
   modifying `data/news_digest.db`.
3. Writes `evaluation/phase_4_3/results/phase_4_3a_metrics.json`.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.events.recluster import create_consistent_backup, rebuild_clusters_in_isolated_copy, restore_from_backup

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_DB = ROOT / "data" / "news_digest.db"
RESULTS_DIR = ROOT / "evaluation" / "phase_4_3" / "results"
PHASE_3A_ARTICLES = ROOT / "evaluation" / "phase_3a" / "datasets" / "articles.jsonl"


def _bcubed_f1(true_labels: list[str], pred_labels: list[int]) -> float:
    n = len(true_labels)
    if n == 0:
        return 0.0
    p_sum = 0.0
    r_sum = 0.0
    for i in range(n):
        same_pred = [j for j in range(n) if pred_labels[j] == pred_labels[i]]
        same_true = [j for j in range(n) if true_labels[j] == true_labels[i]]
        correct = len(set(same_pred) & set(same_true))
        p_sum += correct / len(same_pred)
        r_sum += correct / len(same_true)
    p = p_sum / n
    r = r_sum / n
    return round((2 * p * r / (p + r)) if (p + r) else 0.0, 4)


def _pairwise_metrics(true_labels: list[str], pred_labels: list[int]) -> dict[str, float | int]:
    tp = fp = fn = tn = 0
    for i in range(len(true_labels)):
        for j in range(i + 1, len(true_labels)):
            t_same = true_labels[i] == true_labels[j]
            p_same = pred_labels[i] == pred_labels[j]
            if t_same and p_same:
                tp += 1
            elif not t_same and p_same:
                fp += 1
            elif t_same and not p_same:
                fn += 1
            else:
                tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp_false_merges": fp,
        "fn_false_splits": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "bcubed_f1": _bcubed_f1(true_labels, pred_labels),
    }


def _run_labeled_eval() -> dict:
    if not PHASE_3A_ARTICLES.exists():
        return {"available": False}
    articles = [json.loads(line) for line in PHASE_3A_ARTICLES.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _cluster_order(ordered: list[dict]) -> list[int]:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "eval.db"
            init_db(db_p)
            with db_session(db_p) as conn:
                for idx, a in enumerate(ordered, start=1):
                    conn.execute(
                        "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (idx, a["title"], a.get("summary", ""), a.get("link", f"https://ex.test/{idx}"), a.get("source", "Test"), a.get("published_at")),
                    )
                conn.commit()
            svc = EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_p)
            cl = IncrementalEventClusterer(embedding_service=svc, db_path=db_p)
            preds = []
            for idx, a in enumerate(ordered, start=1):
                res = cl.assign_article({**a, "id": idx})
                preds.append(int(res["event_id"]))
            return preds

    fwd_preds = _cluster_order(articles)
    rev_articles = list(reversed(articles))
    rev_preds_raw = _cluster_order(rev_articles)
    rev_preds = list(reversed(rev_preds_raw))

    true_labels = [str(a["event_id"]) for a in articles]
    fwd_metrics = _pairwise_metrics(true_labels, fwd_preds)
    rev_metrics = _pairwise_metrics(true_labels, rev_preds)

    # Arrival-order agreement
    agree = total = 0
    for i in range(len(articles)):
        for j in range(i + 1, len(articles)):
            total += 1
            if (fwd_preds[i] == fwd_preds[j]) == (rev_preds[i] == rev_preds[j]):
                agree += 1

    return {
        "available": True,
        "article_count": len(articles),
        "forward": fwd_metrics,
        "reverse": rev_metrics,
        "arrival_order_agreement": round(agree / total, 4) if total else 1.0,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preview_db = RESULTS_DIR / "reclustered_preview.db"
    recluster_summary = rebuild_clusters_in_isolated_copy(ACTIVE_DB, preview_db)

    # Also verify rollback round-trip on a temporary copy
    with tempfile.TemporaryDirectory() as td:
        bkp = Path(td) / "bkp.db"
        sim_active = Path(td) / "sim_active.db"
        create_consistent_backup(ACTIVE_DB, bkp)
        restore_from_backup(preview_db, sim_active)
        rollback_info = restore_from_backup(bkp, sim_active)

    labeled_eval = _run_labeled_eval()
    payload = {
        "historical_recluster_preview": recluster_summary,
        "rollback_verification": {"ok": rollback_info["integrity_ok"], "article_count": rollback_info["article_count"]},
        "phase_3a_labeled_fixture_eval": labeled_eval,
    }
    out_file = RESULTS_DIR / "phase_4_3a_metrics.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
