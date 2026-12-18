"""
Balanced clustering evaluation comparing Old (0.62/0.50 unguarded) vs Calibrated (0.80/0.68 + guards)
using both `MockEmbeddingProvider` and real `BAAI/bge-small-en-v1.5` (CPU, bounded).

Writes `evaluation/phase_4_3/results/phase_4_3e_balanced_eval.json`.
"""

from __future__ import annotations

import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider, TransformersEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer

ROOT = Path(__file__).resolve().parents[2]
BALANCED_CSV = ROOT / "evaluation" / "phase_4_3" / "datasets" / "balanced_event_pairs.csv"
P3A_ARTICLES = ROOT / "evaluation" / "phase_3a" / "datasets" / "articles.jsonl"
OUT_JSON = ROOT / "evaluation" / "phase_4_3" / "results" / "phase_4_3e_balanced_eval.json"


def _eval_pairs_with_clusterer(
    pairs: list[dict],
    provider,
    *,
    sim_threshold: float,
    rep_threshold: float,
    window_hours: int,
) -> dict:
    # Collect unique articles from pairs
    art_map: dict[str, dict] = {}
    for p in pairs:
        for side in ("a", "b"):
            k = p[f"article_{side}_id"]
            if k not in art_map:
                art_map[k] = {
                    "ext_id": k,
                    "title": p[f"article_{side}_title"],
                    "summary": p[f"article_{side}_summary"],
                    "source": p[f"article_{side}_source"],
                    "published_at": p[f"article_{side}_date"],
                    "link": p[f"article_{side}_link"] or f"https://eval.test/{k}",
                }

    ordered_keys = sorted(art_map.keys())
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "eval.db"
        init_db(db_p)
        ext_to_id: dict[str, int] = {}
        with db_session(db_p) as conn:
            for idx, k in enumerate(ordered_keys, start=1):
                a = art_map[k]
                conn.execute(
                    "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (idx, a["title"], a["summary"], a["link"], a["source"], a["published_at"]),
                )
                ext_to_id[k] = idx
            conn.commit()

        svc = EmbeddingService(provider=provider, db_path=db_p)
        cl = IncrementalEventClusterer(
            embedding_service=svc,
            db_path=db_p,
            similarity_threshold=sim_threshold,
            rep_min_similarity=rep_threshold,
            window_hours=window_hours,
        )
        pred_cluster: dict[str, int] = {}
        for k in ordered_keys:
            aid = ext_to_id[k]
            res = cl.assign_article({**art_map[k], "id": aid})
            pred_cluster[k] = int(res["event_id"])

        sizes = list(Counter(pred_cluster.values()).values())

    def _metrics(subset: list[dict]) -> dict:
        tp = fp = fn = tn = 0
        for p in subset:
            t = int(p["same_event"]) == 1
            pred = pred_cluster[p["article_a_id"]] == pred_cluster[p["article_b_id"]]
            if t and pred:
                tp += 1
            elif not t and pred:
                fp += 1
            elif t and not pred:
                fn += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {
            "count": len(subset),
            "tp": tp,
            "fp_false_merges": fp,
            "fn_false_splits": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "overall": _metrics(pairs),
        "dev": _metrics([p for p in pairs if p["split"] == "dev"]),
        "held_out": _metrics([p for p in pairs if p["split"] == "held_out"]),
        "cluster_count": len(set(pred_cluster.values())),
        "largest_cluster": max(sizes, default=0),
    }


def main() -> None:
    with BALANCED_CSV.open("r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    results: dict = {
        "dataset": {
            "path": str(BALANCED_CSV),
            "total_pairs": len(pairs),
            "positives": sum(1 for p in pairs if int(p["same_event"]) == 1),
            "negatives": sum(1 for p in pairs if int(p["same_event"]) == 0),
        },
        "mock_provider": {
            "calibrated": _eval_pairs_with_clusterer(
                pairs, MockEmbeddingProvider(), sim_threshold=0.52, rep_threshold=0.42, window_hours=72
            ),
        },
    }

    bge = TransformersEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5")
    results["bge_small_en_v1_5"] = {
        "uncalibrated_062_050": _eval_pairs_with_clusterer(
            pairs, bge, sim_threshold=0.62, rep_threshold=0.50, window_hours=99999
        ),
        "calibrated_080_068_72h": _eval_pairs_with_clusterer(
            pairs, bge, sim_threshold=0.80, rep_threshold=0.68, window_hours=72
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
