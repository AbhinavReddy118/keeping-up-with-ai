"""
Phase 3A Semantic Embeddings & Incremental Event Clustering test suite.
All tests run offline using temporary SQLite DBs and MockEmbeddingProvider/TfidfEmbeddingProvider.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.database.storage import save_article
from keeping_up_with_ai.embeddings.preprocessing import prepare_embedding_input
from keeping_up_with_ai.embeddings.provider import (
    EmbeddingError,
    MockEmbeddingProvider,
    TfidfEmbeddingProvider,
)
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.embeddings.similarity import (
    batch_cosine_similarities,
    cosine_similarity,
    deserialize_vector,
    serialize_vector,
    validate_vector,
)
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.events.lifecycle import EVENT_INACTIVE, refresh_event_lifecycles
from keeping_up_with_ai.events.matching import (
    evaluate_contextual_compatibility,
    extract_event_signals,
)
from keeping_up_with_ai.pipeline.engine import cluster_unassigned_articles


def test_embedding_input_preparation_and_title_preservation():
    long_body = "word " * 500
    text, fp1 = prepare_embedding_input(
        {"title": "OpenAI Announces GPT-5", "summary": long_body},
        max_chars=200,
    )
    assert text.startswith("OpenAI Announces GPT-5.")
    assert len(text) <= 200
    _, fp2 = prepare_embedding_input(
        {"title": "OpenAI Announces GPT-5", "summary": "Different summary."},
        max_chars=200,
    )
    assert fp1 != fp2

    prefixed, fp3 = prepare_embedding_input(
        {"title": "Test", "summary": "Body"},
        prefix="passage: ",
    )
    assert prefixed.startswith("passage: Test.")
    assert fp3 != fp1


def test_vector_validation_serialization_and_similarity():
    with pytest.raises(ValueError):
        validate_vector(np.array([np.nan, 1.0], dtype=np.float32))
    with pytest.raises(ValueError):
        validate_vector(np.array([0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        validate_vector(np.array([1.0, 2.0], dtype=np.float32), expected_dim=3)

    v = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    blob = serialize_vector(v)
    assert len(blob) == 12
    restored = deserialize_vector(blob, expected_dim=3)
    assert np.allclose(v, restored)
    assert cosine_similarity(v, restored) == pytest.approx(1.0, abs=1e-5)

    mat = np.stack([v, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    sims = batch_cosine_similarities(v, mat)
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
    assert sims[1] == pytest.approx(0.0, abs=1e-5)


def test_embedding_service_caching_and_invalidation(tmp_path):
    db_file = str(tmp_path / "emb.db")
    init_db(db_file)
    with db_session(db_file) as conn:
        save_article({"title": "GPT-5 Launch", "link": "https://e.test/1", "summary": "Initial summary.", "source": "OpenAI News"}, conn=conn)

    svc = EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file)
    art = {"id": 1, "title": "GPT-5 Launch", "summary": "Initial summary."}
    v1, hit1 = svc.get_or_create_embedding(art)
    assert hit1 is False
    v2, hit2 = svc.get_or_create_embedding(art)
    assert hit2 is True
    assert np.allclose(v1, v2)

    # Meaningful update invalidates cached vector
    v3, hit3 = svc.get_or_create_embedding({"id": 1, "title": "GPT-5 Launch", "summary": "Updated summary with benchmarks."})
    assert hit3 is False
    assert not np.allclose(v1, v3)

    # Different model version does not collide
    svc_v2 = EmbeddingService(provider=MockEmbeddingProvider(model_revision="2.0"), db_path=db_file)
    _, hit_v2 = svc_v2.get_or_create_embedding(art)
    assert hit_v2 is False


def test_contextual_matching_separates_distinct_models_same_company():
    s_gpt5 = extract_event_signals({"title": "OpenAI Announces GPT-5", "source": "OpenAI News"})
    s_sora2 = extract_event_signals({"title": "OpenAI Introduces Sora 2", "source": "OpenAI News"})
    compat = evaluate_contextual_compatibility(s_gpt5, s_sora2)
    assert compat["compatible"] is False
    assert compat["reason"] == "conflicting_model_identifier"

    # Matching model gets positive boost
    s_gpt5_eval = extract_event_signals({"title": "Independent Benchmarks of GPT-5", "source": "Hugging Face Blog"})
    compat_ok = evaluate_contextual_compatibility(s_gpt5, s_gpt5_eval)
    assert compat_ok["compatible"] is True
    assert compat_ok["score_bonus"] > 0


def test_incremental_clustering_idempotency_and_retention(tmp_path):
    db_file = str(tmp_path / "clust.db")
    arch_file = str(tmp_path / "clust_arch.db")
    init_db(db_file)

    old_pub = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with db_session(db_file) as conn:
        save_article({"title": "OpenAI Launches GPT-5 Reasoning Model", "link": "https://c.test/1", "summary": "OpenAI introduced GPT-5 with native tool reasoning.", "source": "OpenAI News", "published_at": old_pub}, conn=conn)
        save_article({"title": "OpenAI launches GPT-5, its reasoning model", "link": "https://c.test/2", "summary": "OpenAI rolled out GPT-5 with native tool reasoning.", "source": "TechCrunch AI", "published_at": old_pub}, conn=conn)
        save_article({"title": "OpenAI Introduces Sora 2 Video Model", "link": "https://c.test/3", "summary": "OpenAI launched Sora 2 for 4K video generation.", "source": "OpenAI News", "published_at": old_pub}, conn=conn)

    svc = EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file)
    clusterer = IncrementalEventClusterer(svc, db_path=db_file, similarity_threshold=0.45, rep_min_similarity=0.30)

    r1 = clusterer.assign_article({"id": 1, "title": "OpenAI Launches GPT-5 Reasoning Model", "summary": "OpenAI introduced GPT-5 with native tool reasoning.", "source": "OpenAI News", "published_at": old_pub, "link": "https://c.test/1"})
    r2 = clusterer.assign_article({"id": 2, "title": "OpenAI launches GPT-5, its reasoning model", "summary": "OpenAI rolled out GPT-5 with native tool reasoning.", "source": "TechCrunch AI", "published_at": old_pub, "link": "https://c.test/2"})
    r3 = clusterer.assign_article({"id": 3, "title": "OpenAI Introduces Sora 2 Video Model", "summary": "OpenAI launched Sora 2 for 4K video generation.", "source": "OpenAI News", "published_at": old_pub, "link": "https://c.test/3"})

    assert r1["created_new"] is True
    assert r2["event_id"] == r1["event_id"]
    assert r3["event_id"] != r1["event_id"]

    # Idempotent re-assignment
    r2_again = clusterer.assign_article({"id": 2, "title": "OpenAI launches GPT-5, its reasoning model", "summary": "OpenAI rolled out GPT-5 with native tool reasoning.", "source": "TechCrunch AI", "published_at": old_pub, "link": "https://c.test/2"})
    assert r2_again["already_assigned"] is True
    assert r2_again["event_id"] == r2["event_id"]

    # Event lifecycle expiration
    with db_session(db_file) as conn:
        assert refresh_event_lifecycles(conn, active_window_hours=24) == 2
        st = conn.execute("SELECT status FROM events WHERE id = ?", (r1["event_id"],)).fetchone()[0]
        assert st == EVENT_INACTIVE

    # Retention reassigns representative_article_id safely when rep article 1 is pruned
    with db_session(db_file) as conn:
        conn.execute("UPDATE articles SET published_at = ? WHERE id = 2", (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),))
    prune_articles(db_path=db_file, archive_path=arch_file, days=30)
    with db_session(db_file, readonly=True) as conn:
        ev = conn.execute("SELECT representative_article_id FROM events WHERE id = ?", (r1["event_id"],)).fetchone()
        assert ev["representative_article_id"] == 2


def test_cluster_unassigned_articles_isolates_provider_failures(tmp_path):
    db_file = str(tmp_path / "fail_emb.db")
    init_db(db_file)
    with db_session(db_file) as conn:
        save_article({"title": "Article 1", "link": "https://f.test/1", "summary": "Summary 1", "source": "OpenAI News"}, conn=conn)

    class FailingProvider(TfidfEmbeddingProvider):
        def embed_texts(self, texts: list[str]) -> np.ndarray:
            raise EmbeddingError("Simulated embedding failure")

    svc = EmbeddingService(provider=FailingProvider(), db_path=db_file)
    clusterer = IncrementalEventClusterer(svc, db_path=db_file)
    stats = cluster_unassigned_articles(db_path=db_file, limit=10, clusterer=clusterer)
    assert stats["failed"] == 1
    assert stats["processed"] == 0
