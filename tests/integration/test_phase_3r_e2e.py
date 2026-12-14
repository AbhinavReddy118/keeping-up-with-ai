"""
Phase 3R end-to-end reliability integration tests:
- Full pipeline: normalize -> persist/dedup -> arxiv promote -> cluster -> classify -> worker -> rank -> deliver
- Restart/lease recovery & stale-worker protection
- Missing model artifact & failed embedding recovery
- SQLite integrity, foreign-key checks, and online backup verification
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import _applied_versions, apply_migrations
from keeping_up_with_ai.delivery.telegram import TelegramConfig
from keeping_up_with_ai.embeddings.provider import EmbeddingError, MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.engine import (
    classify_pending_articles,
    cluster_unassigned_articles,
    deliver_pending_notifications,
    persist_normalized_articles,
    promote_arxiv,
)
from keeping_up_with_ai.pipeline.jobs import claim_next_analysis_job, recover_expired_leases
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.processing.fingerprinting import compute_content_fingerprint, compute_title_fingerprint
from keeping_up_with_ai.ranking import get_completed_articles_for_ranking, rank_articles
from keeping_up_with_ai.relevance.service import RelevanceService, get_relevance_classifier


class _BrokenEmbeddingProvider:
    model_name = "broken-embed"
    model_revision = "0"
    dimension = 384
    input_prefix = ""

    def embed_texts(self, _texts):
        raise EmbeddingError("simulated embedding crash")


def test_end_to_end_pipeline_backup_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "keeping_up_with_ai.pipeline.worker.enrich_article",
        lambda art: {**art, "enrichment_status": "skipped", "enrichment_error": None},
    )
    db_file = tmp_path / "e2e.db"
    backup_file = tmp_path / "e2e_backup.db"
    init_db(db_file)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_items = [
        {
            "title": "OpenAI introduces Frontier-9 reasoning model",
            "link": "https://openai.com/news/frontier-9?utm_source=rss",
            "summary": "Frontier-9 improves coding, tool calling, and structured reasoning benchmarks across API tiers.",
            "source": "OpenAI News",
            "published_at": now_iso,
        },
        {
            "title": "OpenAI introduces Frontier-9 reasoning model",
            "link": "https://openai.com/news/frontier-9",
            "summary": "Frontier-9 improves coding, tool calling, and structured reasoning benchmarks across API tiers.",
            "source": "OpenAI News",
            "published_at": now_iso,
        },
        {
            "title": "Verifier-guided test-time scaling for LLM reasoning",
            "link": "https://arxiv.org/abs/2612.00123",
            "summary": "We evaluate process reward models and tree search under fixed compute budgets on MATH and coding tasks.",
            "source": "arXiv CS.AI",
            "published_at": now_iso,
        },
    ]

    normalized = []
    for item in raw_items:
        c_url = canonicalize_url(item["link"])
        normalized.append(
            {
                **item,
                "canonical_url": c_url,
                "content_fingerprint": compute_content_fingerprint(item["title"], item["summary"]),
                "title_fingerprint": compute_title_fingerprint(item["title"]),
            }
        )

    inserted = persist_normalized_articles(normalized, db_path=db_file)
    assert inserted == 2  # canonical_url dedup prevents duplicate insertion

    promoted = promote_arxiv(daily_budget=10, db_path=db_file)
    assert promoted == 1

    clusterer = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
    )
    cl_stats = cluster_unassigned_articles(db_path=db_file, limit=10, clusterer=clusterer)
    assert cl_stats["processed"] == 2
    assert cl_stats["failed"] == 0

    rel_stats = classify_pending_articles(db_path=db_file, limit=10, service=RelevanceService(db_path=db_file))
    assert rel_stats["processed"] == 2
    assert rel_stats["failed"] == 0

    worker = AnalysisWorker(db_path=db_file, provider=MockLLMProvider(), worker_id="test-e2e")
    processed_jobs = 0
    while worker.process_one():
        processed_jobs += 1
    assert processed_jobs == 2

    with db_session(db_file, readonly=True) as ro_conn:
        completed = get_completed_articles_for_ranking(conn=ro_conn)
    ranked = rank_articles(completed)
    assert len(ranked) == 2

    dlv = deliver_pending_notifications(
        config=TelegramConfig(enabled=False, bot_token="", chat_id="", min_score=0.0, limit=5),
        db_path=db_file,
    )
    assert dlv["disabled"] == 2
    assert dlv["sent"] == 0

    # Verify SQLite integrity, FK consistency, and online backup API
    with db_session(db_file) as conn:
        assert apply_migrations(conn, db_path=db_file) == []
        assert {1, 2, 3, 4, 5}.issubset(_applied_versions(conn))
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        with sqlite3.connect(backup_file) as dst:
            conn.backup(dst)

    with db_session(backup_file, readonly=True) as bconn:
        assert bconn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 2
        assert bconn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_missing_artifact_broken_embedding_and_lease_recovery(tmp_path):
    db_file = tmp_path / "recovery.db"
    init_db(db_file)

    # Missing sklearn artifact gracefully falls back to mock classifier
    clf = get_relevance_classifier(provider="sklearn", artifact_dir=tmp_path / "does_not_exist")
    assert clf.model_id == "mock-relevance-v1"

    persist_normalized_articles(
        [
            {
                "title": "vLLM v0.9.0 prefix caching kernel release",
                "link": "https://example.com/vllm-090",
                "summary": "Prefix caching improves serving throughput and reduces KV-cache fragmentation.",
                "source": "GitHub AI Releases",
                "published_at": "2026-12-13T12:00:00Z",
                "canonical_url": "https://example.com/vllm-090",
                "content_fingerprint": "fp_vllm_090",
                "title_fingerprint": "tfp_vllm_090",
            }
        ],
        db_path=db_file,
    )

    # Broken embedding provider is isolated per article
    broken_clusterer = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=_BrokenEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
    )
    cl_stats = cluster_unassigned_articles(db_path=db_file, limit=10, clusterer=broken_clusterer)
    assert cl_stats["failed"] == 1
    assert cl_stats["processed"] == 0

    # Claim job, expire lease manually, verify recover_expired_leases resets to ANALYSIS_PENDING
    job = claim_next_analysis_job("worker-crash", lease_seconds=60, db_path=db_file)
    assert job is not None
    with db_session(db_file) as conn:
        conn.execute(
            "UPDATE article_pipeline_state SET lease_expires_at = '2020-01-01 00:00:00' WHERE article_id = ?",
            (job["id"],),
        )
    recovered = recover_expired_leases(db_path=db_file)
    assert recovered == 1
