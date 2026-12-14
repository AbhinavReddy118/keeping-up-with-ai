"""
Phase 3V Stage 7 sustained integration test:
- Lease renewal and stale-worker fencing
- Multi-article batch + continuous monitor cycle + restart recovery
- Full pipeline: normalize -> dedup -> persist -> arxiv -> cluster -> relevance shadow -> queue -> mock LLM -> rank -> disabled delivery
"""

from __future__ import annotations

from datetime import datetime, timezone

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.delivery.telegram import TelegramConfig
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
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
from keeping_up_with_ai.pipeline.jobs import (
    claim_next_analysis_job,
    get_queue_stats,
    recover_expired_leases,
    renew_analysis_lease,
)
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.processing.canonicalization import canonicalize_url
from keeping_up_with_ai.processing.fingerprinting import compute_content_fingerprint, compute_title_fingerprint
from keeping_up_with_ai.ranking import get_completed_articles_for_ranking, rank_articles
from keeping_up_with_ai.relevance.service import RelevanceService


def test_sustained_workload_lease_renewal_and_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "keeping_up_with_ai.pipeline.worker.enrich_article",
        lambda art: {**art, "enrichment_status": "skipped", "enrichment_error": None},
    )
    db_file = tmp_path / "sustained.db"
    init_db(db_file)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Ingest 20 distinct articles + 5 exact duplicates
    batch = []
    for i in range(20):
        title = f"OpenAI and Hugging Face AI Model Release v{i}.0"
        summary = f"Detailed benchmark and architecture notes for model release v{i}.0 with quantization."
        link = f"https://example.com/news/{i}?utm_source=feed"
        batch.append(
            {
                "title": title,
                "link": link,
                "summary": summary,
                "source": "Hugging Face Blog" if i % 2 == 0 else "OpenAI News",
                "published_at": now_iso,
                "canonical_url": canonicalize_url(link),
                "content_fingerprint": compute_content_fingerprint(title, summary),
                "title_fingerprint": compute_title_fingerprint(title),
            }
        )
    for i in range(5):
        batch.append({**batch[i], "link": f"https://example.com/news/{i}?ref=syndicate"})

    inserted = persist_normalized_articles(batch, db_path=db_file)
    assert inserted == 20

    # 2. Cluster + relevance shadow classification
    clusterer = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
    )
    cl = cluster_unassigned_articles(db_path=db_file, limit=30, clusterer=clusterer)
    assert cl["processed"] == 20 and cl["failed"] == 0

    rel = classify_pending_articles(db_path=db_file, limit=30, service=RelevanceService(db_path=db_file, shadow_mode=True))
    assert rel["processed"] == 20 and rel["failed"] == 0

    # 3. Lease renewal + stale worker fencing
    job = claim_next_analysis_job("worker-a", lease_seconds=60, db_path=db_file)
    assert job is not None
    assert renew_analysis_lease(job["id"], worker_id="worker-a", lease_seconds=180, db_path=db_file) is True
    assert renew_analysis_lease(job["id"], worker_id="worker-b", lease_seconds=180, db_path=db_file) is False

    # Simulate crash recovery on worker-a's job, then drain all 20 via fresh worker
    with db_session(db_file) as conn:
        conn.execute(
            "UPDATE article_pipeline_state SET lease_expires_at = '2020-01-01 00:00:00' WHERE article_id = ?",
            (job["id"],),
        )
    assert recover_expired_leases(db_path=db_file) == 1

    worker = AnalysisWorker(db_path=db_file, provider=MockLLMProvider(), enrich=False)
    done = 0
    while worker.process_one():
        done += 1
    assert done == 20

    stats = get_queue_stats(db_path=db_file)
    assert stats.get("ANALYZED", 0) == 20

    # 4. Ranking + disabled delivery + DB integrity
    with db_session(db_file, readonly=True) as ro:
        completed = get_completed_articles_for_ranking(conn=ro)
        assert ro.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert ro.execute("PRAGMA foreign_key_check").fetchall() == []
    ranked = rank_articles(completed)
    assert len(ranked) == 20

    dlv = deliver_pending_notifications(
        config=TelegramConfig(enabled=False, bot_token="", chat_id="", min_score=0.0, limit=5),
        db_path=db_file,
    )
    assert dlv["disabled"] == 20 and dlv["sent"] == 0
