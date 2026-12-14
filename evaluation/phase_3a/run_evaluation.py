"""
Reproducible Phase 3A clustering quality and performance evaluation runner.

Compares:
1. Phase 2 lexical title similarity baseline
2. TF-IDF embedding-only matching
3. TF-IDF + IncrementalEventClusterer (contextual matching + drift guard)
4. MockEmbeddingProvider + IncrementalEventClusterer
"""

from __future__ import annotations

import json
import tempfile
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.storage import save_article
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider, TfidfEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.embeddings.similarity import batch_cosine_similarities, cosine_similarity
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.processing.deduplication import calculate_title_similarity

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def load_split(split: str) -> tuple[list[dict], list[dict]]:
    articles = [
        json.loads(line)
        for line in (DATASETS_DIR / "articles.jsonl").read_text().splitlines()
        if line.strip()
    ]
    pairs = [
        json.loads(line)
        for line in (DATASETS_DIR / "pairs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    s_arts = [a for a in articles if a["split"] == split]
    s_pairs = [p for p in pairs if p["split"] == split]
    return s_arts, s_pairs


def bcubed_metrics(true_labels: list[str], pred_labels: list[int]) -> dict[str, float]:
    n = len(true_labels)
    if n == 0:
        return {"p": 0.0, "r": 0.0, "f1": 0.0}
    true_groups = defaultdict(set)
    pred_groups = defaultdict(set)
    for i, (t, p) in enumerate(zip(true_labels, pred_labels)):
        true_groups[t].add(i)
        pred_groups[p].add(i)

    p_sum = 0.0
    r_sum = 0.0
    for i, (t, p) in enumerate(zip(true_labels, pred_labels)):
        inter = len(true_groups[t] & pred_groups[p])
        p_sum += inter / len(pred_groups[p])
        r_sum += inter / len(true_groups[t])
    bp = p_sum / n
    br = r_sum / n
    bf1 = (2 * bp * br / (bp + br)) if (bp + br) else 0.0
    return {"p": round(bp, 4), "r": round(br, 4), "f1": round(bf1, 4)}


def eval_pairwise(pairs: list[dict], pred_same_fn) -> dict:
    tp = fp = fn = tn = 0
    failures = []
    for p in pairs:
        pred = bool(pred_same_fn(p["article_a"], p["article_b"]))
        act = bool(p["is_same_event"])
        if pred and act:
            tp += 1
        elif pred and not act:
            fp += 1
            if len(failures) < 3:
                failures.append({"type": "FP", "pair_id": p["pair_id"], "rel": p["relationship"]})
        elif not pred and act:
            fn += 1
            if len(failures) < 3:
                failures.append({"type": "FN", "pair_id": p["pair_id"], "rel": p["relationship"]})
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "sample_failures": failures,
    }


def run_clusterer_eval(split: str, provider, threshold: float, rep_min: float) -> dict:
    s_arts, s_pairs = load_split(split)
    art_map = {}
    with tempfile.TemporaryDirectory() as tmp:
        dbp = str(Path(tmp) / "eval.db")
        init_db(dbp)
        svc = EmbeddingService(provider=provider, db_path=dbp, batch_size=16)
        clust = IncrementalEventClusterer(
            svc, db_path=dbp, similarity_threshold=threshold, rep_min_similarity=rep_min
        )
        t0 = time.perf_counter()
        pred_cluster = {}
        for idx, a in enumerate(s_arts, start=1):
            with db_session(dbp) as conn:
                save_article({
                    "title": a["title"],
                    "link": f"https://eval.local/{a['eval_id']}",
                    "summary": a["summary"],
                    "source": a["source"],
                    "published_at": a["published_at"],
                }, conn=conn)
                row_id = conn.execute("SELECT id FROM articles WHERE link = ?", (f"https://eval.local/{a['eval_id']}",)).fetchone()[0]
            res = clust.assign_article({
                "id": row_id,
                "title": a["title"],
                "summary": a["summary"],
                "source": a["source"],
                "published_at": a["published_at"],
                "link": f"https://eval.local/{a['eval_id']}",
            })
            pred_cluster[a["eval_id"]] = res["event_id"]
            art_map[a["eval_id"]] = a
        elapsed_ms = (time.perf_counter() - t0) * 1000

    pw = eval_pairwise(s_pairs, lambda a_id, b_id: pred_cluster[a_id] == pred_cluster[b_id])
    true_lbls = [a["event_id"] for a in s_arts]
    pred_lbls = [pred_cluster[a["eval_id"]] for a in s_arts]
    ari = round(float(adjusted_rand_score(true_lbls, pred_lbls)), 4)
    bc = bcubed_metrics(true_lbls, pred_lbls)
    num_events = len(set(pred_lbls))
    return {
        "pairwise": pw,
        "ari": ari,
        "bcubed": bc,
        "articles": len(s_arts),
        "predicted_events": num_events,
        "true_events": len(set(true_lbls)),
        "projected_llm_reduction": round(1.0 - (num_events / len(s_arts)), 4),
        "total_ms": round(elapsed_ms, 2),
        "ms_per_article": round(elapsed_ms / len(s_arts), 2),
    }


def main() -> None:
    results = {}
    for split in ("dev", "held_out"):
        s_arts, s_pairs = load_split(split)
        by_id = {a["eval_id"]: a for a in s_arts}

        # 1. Phase 2 Lexical baseline (threshold 0.65)
        lex_pw = eval_pairwise(
            s_pairs,
            lambda a, b: calculate_title_similarity(by_id[a]["title"], by_id[b]["title"])["combined"] >= 0.65,
        )

        # 2. TF-IDF embedding-only (cosine >= 0.35)
        tfidf = TfidfEmbeddingProvider()
        texts = [f"{a['title']}. {a['summary']}" for a in s_arts]
        vecs = tfidf.embed_texts(texts)
        vec_by_id = {a["eval_id"]: vecs[i] for i, a in enumerate(s_arts)}
        tfidf_only_pw = eval_pairwise(
            s_pairs,
            lambda a, b: cosine_similarity(vec_by_id[a], vec_by_id[b]) >= 0.35,
        )

        # 3. TF-IDF + IncrementalEventClusterer (contextual + drift guard)
        tfidf_clust = run_clusterer_eval(split, TfidfEmbeddingProvider(), threshold=0.35, rep_min=0.25)

        # 4. MockEmbeddingProvider + IncrementalEventClusterer
        mock_clust = run_clusterer_eval(split, MockEmbeddingProvider(), threshold=0.45, rep_min=0.30)

        results[split] = {
            "lexical_baseline": lex_pw,
            "tfidf_embedding_only": tfidf_only_pw,
            "tfidf_incremental_clusterer": tfidf_clust,
            "mock_incremental_clusterer": mock_clust,
        }

    # 5. Precomputed-vector scaling benchmark (1k, 10k, 50k)
    tracemalloc.start()
    scaling = {}
    rng = np.random.default_rng(42)
    for n in (1000, 10000, 50000):
        mat = rng.normal(size=(min(n, 300), 384)).astype(np.float32)  # active window capped at 300
        q = rng.normal(size=(384,)).astype(np.float32)
        t0 = time.perf_counter()
        for _ in range(100):
            batch_cosine_similarities(q, mat)
        dt_ms = ((time.perf_counter() - t0) / 100) * 1000
        scaling[f"n_{n}_active_300"] = {"avg_retrieval_ms": round(dt_ms, 4)}
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results["scaling_precomputed_vectors"] = scaling
    results["peak_traced_memory_mb"] = round(peak / (1024 * 1024), 2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
