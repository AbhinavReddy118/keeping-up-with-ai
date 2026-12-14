"""
Phase 3R: Approved CPU benchmark of the three candidate neural embedding models:
  1. sentence-transformers/all-MiniLM-L6-v2
  2. BAAI/bge-small-en-v1.5
  3. intfloat/e5-small-v2

Uses `trust_remote_code=False`, model-specific prefixes/pooling, and calibrates
thresholds on Phase 3A `dev` before measuring `held_out`.
"""

from __future__ import annotations

import json
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.storage import save_article
from keeping_up_with_ai.embeddings.preprocessing import prepare_embedding_input
from keeping_up_with_ai.embeddings.provider import TfidfEmbeddingProvider, TransformersEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer

P3A_DATASETS = ROOT / "evaluation" / "phase_3a" / "datasets"
RESULTS_DIR = ROOT / "evaluation" / "phase_3r" / "results"

NEURAL_CANDIDATES = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bcubed_f1(true_labels: list[str], pred_labels: list[int]) -> dict[str, float]:
    n = len(true_labels)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prec_sum = 0.0
    rec_sum = 0.0
    for i in range(n):
        same_pred = [j for j in range(n) if pred_labels[j] == pred_labels[i]]
        same_true = [j for j in range(n) if true_labels[j] == true_labels[i]]
        correct = sum(1 for j in same_pred if true_labels[j] == true_labels[i])
        prec_sum += correct / max(1, len(same_pred))
        rec_sum += correct / max(1, len(same_true))
    p = prec_sum / n
    r = rec_sum / n
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def evaluate_clustering(
    articles: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    provider: Any,
    *,
    threshold: float,
    rep_min: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "eval.db"
        init_db(db_file)
        id_map: dict[str, int] = {}
        with db_session(db_file) as conn:
            for idx, art in enumerate(articles):
                payload = {
                    "title": art["title"],
                    "link": f"https://eval.local/{art['eval_id']}",
                    "summary": art.get("summary", ""),
                    "source": art.get("source", "Eval"),
                    "published_at": art.get("published_at"),
                    "canonical_url": f"https://eval.local/{art['eval_id']}",
                    "content_fingerprint": f"fp_{art['eval_id']}",
                    "title_fingerprint": f"tfp_{art['eval_id']}",
                }
                save_article(payload, conn=conn)
                id_map[art["eval_id"]] = idx + 1

        svc = EmbeddingService(provider=provider, db_path=db_file)
        clusterer = IncrementalEventClusterer(
            embedding_service=svc,
            db_path=db_file,
            similarity_threshold=threshold,
            rep_min_similarity=rep_min,
        )

        latencies_ms: list[float] = []
        pred_map: dict[str, int] = {}
        for idx, art in enumerate(articles):
            row = {
                "id": id_map[art["eval_id"]],
                "title": art["title"],
                "summary": art.get("summary", ""),
                "source": art.get("source", "Eval"),
                "link": f"https://eval.local/{art['eval_id']}",
                "published_at": art.get("published_at"),
            }
            t0 = time.perf_counter()
            res = clusterer.assign_article(row)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_map[art["eval_id"]] = int(res["event_id"])

        tp = fp = fn = tn = 0
        for p in pairs:
            a, b = p["article_a"], p["article_b"]
            if a not in pred_map or b not in pred_map:
                continue
            true_same = bool(p.get("is_same_event")) or p.get("relationship") in {"same_event", "exact_duplicate", "near_duplicate"}
            pred_same = pred_map[a] == pred_map[b]
            if true_same and pred_same:
                tp += 1
            elif not true_same and pred_same:
                fp += 1
            elif true_same and not pred_same:
                fn += 1
            else:
                tn += 1

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        true_labels = [a["event_id"] for a in articles]
        pred_labels = [pred_map[a["eval_id"]] for a in articles]
        ari = float(adjusted_rand_score(true_labels, pred_labels))
        bc = bcubed_f1(true_labels, pred_labels)

        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "ari": round(ari, 4),
            "bcubed": bc,
            "predicted_events": len(set(pred_labels)),
            "true_events": len(set(true_labels)),
            "median_article_ms": round(float(np.median(latencies_ms)), 2),
            "p95_article_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        }


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_articles = load_jsonl(P3A_DATASETS / "articles.jsonl")
    all_pairs = load_jsonl(P3A_DATASETS / "pairs.jsonl")
    dev_articles = [a for a in all_articles if a["split"] == "dev"]
    held_articles = [a for a in all_articles if a["split"] == "held_out"]
    dev_ids = {a["eval_id"] for a in dev_articles}
    held_ids = {a["eval_id"] for a in held_articles}
    dev_pairs = [p for p in all_pairs if p["article_a"] in dev_ids and p["article_b"] in dev_ids]
    held_pairs = [p for p in all_pairs if p["article_a"] in held_ids and p["article_b"] in held_ids]

    results: dict[str, Any] = {}

    # 1. TF-IDF baseline for direct comparison
    tfidf_prov = TfidfEmbeddingProvider()
    results["sklearn-hashing-tfidf"] = {
        "dev": evaluate_clustering(dev_articles, dev_pairs, tfidf_prov, threshold=0.35, rep_min=0.25),
        "held_out": evaluate_clustering(held_articles, held_pairs, tfidf_prov, threshold=0.35, rep_min=0.25),
    }

    # 2. Download & benchmark the 3 approved neural models
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for model_name in NEURAL_CANDIDATES:
        print(f"Benchmarking {model_name}...", flush=True)
        # Step A: allow download once
        dl_prov = TransformersEmbeddingProvider(model_name=model_name, local_files_only=False)
        t_cold0 = time.perf_counter()
        dl_prov._load()
        cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0

        # Step B: verify offline local_files_only=True works!
        offline_prov = TransformersEmbeddingProvider(model_name=model_name, local_files_only=True)
        offline_prov._load()

        # Batch throughput on sample texts
        texts = [prepare_embedding_input(a, prefix=offline_prov.input_prefix)[0] for a in dev_articles[:32]]
        t_b1 = time.perf_counter()
        _ = offline_prov.embed_texts(texts[:1])
        b1_ms = (time.perf_counter() - t_b1) * 1000.0

        t_b16 = time.perf_counter()
        _ = offline_prov.embed_texts(texts[:16])
        b16_ms = (time.perf_counter() - t_b16) * 1000.0

        # Calibrate threshold on dev only
        best_th = 0.65
        best_dev = None
        for th in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            res_dev = evaluate_clustering(dev_articles, dev_pairs, offline_prov, threshold=th, rep_min=max(0.40, th - 0.12))
            if best_dev is None or (res_dev["f1"], res_dev["precision"]) > (best_dev["f1"], best_dev["precision"]):
                best_dev = res_dev
                best_th = th

        held_res = evaluate_clustering(
            held_articles,
            held_pairs,
            offline_prov,
            threshold=best_th,
            rep_min=max(0.40, best_th - 0.12),
        )

        cache_folder = hf_hub / ("models--" + model_name.replace("/", "--"))
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
        results[model_name] = {
            "cold_load_ms": round(cold_load_ms, 2),
            "batch_1_ms": round(b1_ms, 2),
            "batch_16_ms": round(b16_ms, 2),
            "disk_mb": dir_size_mb(cache_folder),
            "max_rss_mb": rss_mb,
            "calibrated_threshold_dev": best_th,
            "dev": best_dev,
            "held_out": held_res,
        }

    out_path = RESULTS_DIR / "neural_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
