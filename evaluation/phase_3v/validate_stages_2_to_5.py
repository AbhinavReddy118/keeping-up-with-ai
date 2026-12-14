"""
Phase 3V Stages 2-5 Validation Script:
- Stage 2: Lease renewal & SQLite pragma checks
- Stage 3: Exact/near-dup scaling at 1,000 / 10,000 / 50,000 records
- Stage 4: Arrival-order sensitivity for BAAI/bge-small-en-v1.5
- Stage 5: Prediction-blind human review CSV export (219 real RSS articles)
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.storage import save_article
from keeping_up_with_ai.embeddings.provider import TfidfEmbeddingProvider, TransformersEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles
from keeping_up_with_ai.pipeline.jobs import claim_next_analysis_job, renew_analysis_lease
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.processing.deduplication import find_existing_exact_duplicate, generate_candidate_pairs
from keeping_up_with_ai.processing.fingerprinting import compute_content_fingerprint, compute_title_fingerprint

P3A_DATASETS = ROOT / "evaluation" / "phase_3a" / "datasets"
P3R_DATASETS = ROOT / "evaluation" / "phase_3r" / "datasets"
OUT_DATASETS = ROOT / "evaluation" / "phase_3v" / "datasets"
OUT_RESULTS = ROOT / "evaluation" / "phase_3v" / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def benchmark_dedup_scaling() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in (1000, 10000, 50000):
        # 1. Candidate blocking scaling
        items = [{"title": f"Model Release v{i % 200}.{i % 7} Benchmark Results #{i}"} for i in range(n)]
        t0 = time.perf_counter()
        pairs = generate_candidate_pairs(items)
        block_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Exact SQLite indexed lookup scaling (on n=1000..50000)
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / f"scale_{n}.db"
            init_db(db_file)
            with db_session(db_file) as conn:
                conn.executemany(
                    """
                    INSERT INTO articles (title, link, summary, source, canonical_url, content_fingerprint, title_fingerprint)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            f"Title {i}",
                            f"https://example.com/art/{i}",
                            "Substantive benchmark summary for scaling test article.",
                            "Test",
                            f"https://example.com/art/{i}",
                            f"fp_{i}",
                            f"tfp_{i}",
                        )
                        for i in range(n)
                    ],
                )
                t_q0 = time.perf_counter()
                for q in range(100):
                    _ = find_existing_exact_duplicate(
                        conn,
                        link=f"https://example.com/art/{(q * 97) % n}?utm_source=x",
                        canonical_url=f"https://example.com/art/{(q * 97) % n}",
                        content_fp=f"fp_{(q * 97) % n}",
                    )
                exact_100_ms = (time.perf_counter() - t_q0) * 1000.0

        out[f"n_{n}"] = {
            "candidate_blocking_ms": round(block_ms, 2),
            "candidate_pairs_count": len(pairs),
            "exact_lookup_100_queries_ms": round(exact_100_ms, 2),
            "exact_lookup_per_query_ms": round(exact_100_ms / 100.0, 4),
        }
    return out


def test_arrival_order_sensitivity() -> dict[str, Any]:
    held_articles = [a for a in load_jsonl(P3A_DATASETS / "articles.jsonl") if a["split"] == "held_out"]
    prov = TransformersEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5", local_files_only=True)
    prov._load()

    event_counts: list[int] = []
    for order_name, seq in [("chronological", held_articles), ("reversed", list(reversed(held_articles)))]:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / f"order_{order_name}.db"
            init_db(db_file)
            with db_session(db_file) as conn:
                for idx, art in enumerate(seq):
                    save_article(
                        {
                            "title": art["title"],
                            "link": f"https://eval.local/{art['eval_id']}",
                            "summary": art.get("summary", ""),
                            "source": art.get("source", "Eval"),
                            "published_at": art.get("published_at"),
                            "canonical_url": f"https://eval.local/{art['eval_id']}",
                            "content_fingerprint": f"fp_{art['eval_id']}",
                            "title_fingerprint": f"tfp_{art['eval_id']}",
                        },
                        conn=conn,
                    )
            svc = EmbeddingService(provider=prov, db_path=db_file)
            cl = IncrementalEventClusterer(
                embedding_service=svc,
                db_path=db_file,
                similarity_threshold=0.80,
                rep_min_similarity=0.68,
            )
            eids = set()
            for idx, art in enumerate(seq):
                res = cl.assign_article(
                    {
                        "id": idx + 1,
                        "title": art["title"],
                        "summary": art.get("summary", ""),
                        "source": art.get("source", "Eval"),
                        "link": f"https://eval.local/{art['eval_id']}",
                        "published_at": art.get("published_at"),
                    }
                )
                eids.add(res["event_id"])
            event_counts.append(len(eids))

    return {
        "chronological_predicted_events": event_counts[0],
        "reversed_predicted_events": event_counts[1],
        "event_count_delta": abs(event_counts[0] - event_counts[1]),
    }


def export_prediction_blind_csv() -> dict[str, Any]:
    OUT_DATASETS.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(P3R_DATASETS / "real_relevance_articles.jsonl")
    csv_path = OUT_DATASETS / "human_review_sheet.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "article_id",
                "title",
                "source",
                "permitted_summary",
                "relevance_judgment",
                "importance_judgment",
                "uncertainty",
                "review_reason",
                "label_provenance",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "article_id": r["id"],
                    "title": r["title"],
                    "source": r["source"],
                    "permitted_summary": r.get("summary", ""),
                    "relevance_judgment": "",
                    "importance_judgment": "",
                    "uncertainty": "",
                    "review_reason": "",
                    "label_provenance": "pending_independent_human_review",
                }
            )
    return {"csv_path": str(csv_path.relative_to(ROOT)), "rows_exported": len(rows)}


def verify_lease_and_pragmas() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "stage2.db"
        init_db(db_file)
        with db_session(db_file) as conn:
            jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
            fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]

        persist_normalized_articles(
            [
                {
                    "title": "Lease renewal test",
                    "link": "https://example.com/lease",
                    "summary": "Substantive summary for lease renewal validation test.",
                    "source": "Test",
                    "published_at": "2026-12-14T10:00:00Z",
                    "canonical_url": canonicalize_url("https://example.com/lease"),
                    "content_fingerprint": compute_content_fingerprint("Lease renewal test", "Substantive summary for lease renewal validation test."),
                    "title_fingerprint": compute_title_fingerprint("Lease renewal test"),
                }
            ],
            db_path=db_file,
        )
        job = claim_next_analysis_job("worker-1", lease_seconds=60, db_path=db_file)
        assert job is not None
        ok_owner = renew_analysis_lease(job["id"], worker_id="worker-1", lease_seconds=120, db_path=db_file)
        stale_other = renew_analysis_lease(job["id"], worker_id="worker-stale", lease_seconds=120, db_path=db_file)
        return {
            "journal_mode": jm,
            "foreign_keys": fk,
            "busy_timeout_ms": bt,
            "lease_renew_owner_ok": ok_owner,
            "lease_renew_stale_rejected": not stale_other,
        }


def main() -> None:
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    report = {
        "stage2_db_and_lease": verify_lease_and_pragmas(),
        "stage3_dedup_scaling": benchmark_dedup_scaling(),
        "stage4_arrival_order_bge": test_arrival_order_sensitivity(),
        "stage5_human_review_csv": export_prediction_blind_csv(),
    }
    (OUT_RESULTS / "stages_2_to_5_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
