"""Regression tests for Phase 4.3a clustering calibration and safe re-clustering."""

from __future__ import annotations

from pathlib import Path

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.events.matching import (
    evaluate_contextual_compatibility,
    evaluate_temporal_compatibility,
    extract_event_signals,
)
from keeping_up_with_ai.events.recluster import (
    create_consistent_backup,
    promote_reclustered_db,
    rebuild_clusters_in_isolated_copy,
    recluster_with_verified_backup,
    restore_from_backup,
)


def test_temporal_compatibility_72h_and_research_extension():
    res_within = evaluate_temporal_compatibility(
        "2026-12-12T12:00:00Z", "2026-12-10T12:00:00Z", "2026-12-11T12:00:00Z"
    )
    assert res_within["compatible"] is True

    res_outside = evaluate_temporal_compatibility(
        "2026-12-20T12:00:00Z", "2026-12-10T12:00:00Z", "2026-12-11T12:00:00Z"
    )
    assert res_outside["compatible"] is False
    assert res_outside["reason"] == "outside_temporal_window"

    res_research = evaluate_temporal_compatibility(
        "2026-12-16T12:00:00Z",
        "2026-12-10T12:00:00Z",
        "2026-12-11T12:00:00Z",
        is_research=True,
    )
    assert res_research["compatible"] is True


def test_contextual_action_incompatibility_prevents_false_merge():
    sec = extract_event_signals({"title": "OpenAI discloses zero-day vulnerability in API", "source": "OpenAI News"})
    rel = extract_event_signals({"title": "OpenAI launches new desktop voice mode", "source": "OpenAI News"})
    compat = evaluate_contextual_compatibility(sec, rel)
    assert compat["compatible"] is False
    assert compat["reason"] == "conflicting_event_action"


def test_recluster_rebuild_promote_and_rollback_preserves_deliveries(tmp_path: Path):
    active_db = tmp_path / "active.db"
    isolated_db = tmp_path / "isolated.db"
    bkp_dir = tmp_path / "backups"
    init_db(active_db)

    with db_session(active_db) as conn:
        conn.execute(
            "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (1, 'OpenAI launches GPT-6', 'New model launch', 'https://ex.com/1', 'OpenAI News', '2026-12-15T10:00:00Z')"
        )
        conn.execute(
            "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (2, 'Anthropic releases Claude 5', 'Completely different lab release', 'https://ex.com/2', 'TechCrunch AI', '2026-12-15T11:00:00Z')"
        )
        conn.commit()

    svc = EmbeddingService(provider=MockEmbeddingProvider(), db_path=active_db)
    with db_session(active_db) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM articles ORDER BY id").fetchall()]
    for r in rows:
        svc.get_or_create_embedding(r)

    # Simulate a bad historical 1-cluster merge with a recorded delivery
    with db_session(active_db) as conn:
        vec = svc.get_or_create_embedding(rows[0])[0]
        from keeping_up_with_ai.embeddings.similarity import serialize_vector
        conn.execute(
            """
            INSERT INTO events (id, representative_article_id, event_title, centroid_blob, embedding_dim, model_name, model_revision, article_count, source_count, status)
            VALUES (1, 1, 'Bad Mega Event', ?, ?, ?, ?, 2, 2, 'active')
            """,
            (serialize_vector(vec), svc.provider.dimension, svc.provider.model_name, svc.provider.model_revision),
        )
        conn.execute("INSERT INTO event_articles (event_id, article_id, assignment_similarity, assignment_reason) VALUES (1, 1, 1.0, 'seed')")
        conn.execute("INSERT INTO event_articles (event_id, article_id, assignment_similarity, assignment_reason) VALUES (1, 2, 0.55, 'bad_merge')")
        conn.execute("INSERT INTO event_deliveries (event_id, channel, score, status) VALUES (1, 'telegram', 0.9, 'sent')")
        conn.commit()

    summary = rebuild_clusters_in_isolated_copy(active_db, isolated_db)
    assert summary["integrity_ok"] is True
    assert summary["old_event_count"] == 1
    assert summary["new_event_count"] == 2
    assert summary["preserved_articles"] == 2
    assert summary["remapped_deliveries"] == 2

    # Safety gate: confirm_promote=False must refuse
    import pytest
    with pytest.raises(ValueError, match="confirm_promote=True"):
        promote_reclustered_db(isolated_db, active_db, backup_dir=bkp_dir)

    # Promote & verify rollback
    promo = promote_reclustered_db(isolated_db, active_db, backup_dir=bkp_dir, confirm_promote=True)
    assert promo["promoted"]["integrity_ok"] is True
    with db_session(active_db, readonly=True) as ro:
        assert ro.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
        assert ro.execute("SELECT COUNT(*) FROM event_deliveries WHERE status='sent'").fetchone()[0] == 2

    rb = restore_from_backup(promo["backup"]["backup"], active_db)
    assert rb["integrity_ok"] is True
    with db_session(active_db, readonly=True) as ro:
        assert ro.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1

    # Stale-snapshot protection: if active_db gets a new article after isolated_db was built, promote refuses
    with db_session(active_db) as conn:
        conn.execute(
            "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (3, 'Newer Article', 'Arrived after snapshot', 'https://ex.com/3', 'OpenAI News', '2026-12-16T00:00:00Z')"
        )
        conn.commit()
    with pytest.raises(RuntimeError, match="stale isolated_db"):
        promote_reclustered_db(isolated_db, active_db, backup_dir=bkp_dir, confirm_promote=True)

    # recluster_with_verified_backup rebuilds from fresh active_db without losing article 3
    res_fresh = recluster_with_verified_backup(active_db, backup_dir=bkp_dir, confirm_promote=True)
    assert res_fresh["did_promote"] is True
    assert res_fresh["watermarks"]["after"]["articles"] == 3
