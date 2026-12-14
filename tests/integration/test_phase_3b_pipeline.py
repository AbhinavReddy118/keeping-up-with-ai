"""Integration tests for Phase 3B migration 005, caching, event relevance, feedback, and retention."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import _applied_versions, apply_migrations
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.pipeline.engine import classify_pending_articles, persist_normalized_articles
from keeping_up_with_ai.relevance.service import (
    RelevanceService,
    evaluate_event_relevance,
    record_user_feedback,
)


class _BrokenClassifier:
    model_id = "broken"
    model_version = "0.1"

    def predict_article(self, _article):
        raise RuntimeError("simulated classifier failure")


def test_migration_005_relevance_caching_invalidation_and_fallback(tmp_path):
    db_file = tmp_path / "phase3b.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        apply_migrations(conn, db_path=db_file)
        assert 5 in _applied_versions(conn)

    persist_normalized_articles(
        [
            {
                "title": "Qwen3-32B open weights released under Apache 2.0",
                "link": "https://example.com/qwen3",
                "summary": "GGUF and AWQ quantized weights with FlashAttention support.",
                "source": "Hugging Face Blog",
                "published_at": "2026-12-10T10:00:00Z",
                "canonical_url": "https://example.com/qwen3",
                "content_fingerprint": "fp1",
                "title_fingerprint": "tfp1",
            }
        ],
        db_path=db_file,
    )

    with db_session(db_file, readonly=True) as conn:
        art = dict(conn.execute("SELECT * FROM articles LIMIT 1").fetchone())

    svc = RelevanceService(db_path=db_file, shadow_mode=True)
    res1 = svc.evaluate_article(art)
    assert res1["cache_hit"] is False
    assert res1["decision"].shadow_mode is True
    assert res1["decision"].should_analyze is True

    # Second call hits cache
    res2 = svc.evaluate_article(art)
    assert res2["cache_hit"] is True

    # Updating title/summary invalidates input_fingerprint
    art_updated = dict(art)
    art_updated["summary"] = "Updated benchmark results and quantization notes."
    res3 = svc.evaluate_article(art_updated)
    assert res3["cache_hit"] is False

    # Broken classifier degrades gracefully to ANALYZE_STANDARD fallback
    broken_svc = RelevanceService(classifier=_BrokenClassifier(), db_path=db_file, shadow_mode=False)
    res_fallback = broken_svc.evaluate_article(art)
    assert res_fallback["decision"].decision_reason == "classifier_unavailable_fallback"
    assert res_fallback["decision"].should_analyze is True


def test_event_relevance_feedback_pipeline_and_retention(tmp_path):
    db_file = tmp_path / "phase3b_full.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        apply_migrations(conn, db_path=db_file)

    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    persist_normalized_articles(
        [
            {
                "title": "OpenAI introduces Model-Z reasoning model",
                "link": "https://example.com/modelz-1",
                "summary": "New reasoning model improves coding and tool calling.",
                "source": "OpenAI News",
                "published_at": old_ts,
                "canonical_url": "https://example.com/modelz-1",
                "content_fingerprint": "fp_z1",
                "title_fingerprint": "tfp_z1",
            },
            {
                "title": "Independent benchmarks for OpenAI Model-Z reasoning model",
                "link": "https://example.com/modelz-2",
                "summary": "Coding and tool calling benchmarks evaluated on Model-Z.",
                "source": "Hacker News AI",
                "published_at": "2026-12-12T10:00:00Z",
                "canonical_url": "https://example.com/modelz-2",
                "content_fingerprint": "fp_z2",
                "title_fingerprint": "tfp_z2",
            },
        ],
        db_path=db_file,
    )

    with db_session(db_file, readonly=True) as conn:
        arts = [dict(r) for r in conn.execute("SELECT * FROM articles ORDER BY id ASC").fetchall()]

    clusterer = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
        similarity_threshold=0.30,
        rep_min_similarity=0.20,
    )
    ev1 = clusterer.assign_article(arts[0])
    ev2 = clusterer.assign_article(arts[1])

    stats = classify_pending_articles(db_path=db_file, limit=10)
    assert stats["processed"] == 2
    assert stats["failed"] == 0

    ev_rel = evaluate_event_relevance(ev1["event_id"], db_path=db_file)
    assert ev_rel is not None
    assert 0.0 <= ev_rel["aggregated_relevance"] <= 1.0

    fb_id = record_user_feedback(arts[0]["id"], "relevant", notes="Important release", db_path=db_file)
    assert fb_id > 0

    # Mark first article ANALYZED so retention can prune it safely without FK errors
    with db_session(db_file) as conn:
        conn.execute(
            "UPDATE article_pipeline_state SET stage = 'ANALYZED' WHERE article_id = ?",
            (arts[0]["id"],),
        )

    res = prune_articles(db_path=db_file, archive_path=tmp_path / "arch.db", days=30)
    assert res["deleted"] == 1

    # If both joined the same event, article_count must now be 1
    if ev1["event_id"] == ev2["event_id"]:
        with db_session(db_file, readonly=True) as conn:
            cnt = conn.execute(
                "SELECT article_count FROM events WHERE id = ?",
                (ev1["event_id"],),
            ).fetchone()[0]
            assert cnt == 1
