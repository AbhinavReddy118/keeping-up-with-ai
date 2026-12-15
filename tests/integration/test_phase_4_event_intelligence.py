"""Integration tests for Phase 4 Event Intelligence: Migration 007, event analysis, digest, preferences, and web UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from keeping_up_with_ai.config.preferences import (
    UserPreferences,
    compute_topic_boost,
    get_user_preferences,
    save_user_preferences,
)
from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import _applied_versions, apply_migrations
from keeping_up_with_ai.delivery.telegram import TelegramConfig, deliver_event_digest
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.analysis import analyze_event, analyze_pending_events
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles
from keeping_up_with_ai.web.app import create_app


def test_phase_4_event_analysis_preferences_and_digest(tmp_path, monkeypatch):
    db_file = tmp_path / "phase4.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        assert 7 in _applied_versions(conn)
        assert apply_migrations(conn, db_path=db_file) == []

    # 1. Preferences persistence & topic boost
    prefs = save_user_preferences(
        UserPreferences(preferred_topics=["Artificial Intelligence"], min_importance_score=0.40, digest_max_events=3),
        db_path=db_file,
    )
    loaded = get_user_preferences(db_path=db_file)
    assert loaded.preferred_topics == ["artificial intelligence"]
    assert compute_topic_boost(["Artificial Intelligence"], loaded.preferred_topics) > 0.0

    # 2. Ingest two supporting articles for one event
    persist_normalized_articles(
        [
            {
                "title": "OpenAI introduces Frontier-X open weights under Apache 2.0",
                "link": "https://openai.com/frontier-x",
                "summary": "Frontier-X introduces FlashAttention and GGUF quantization checkpoints.",
                "source": "OpenAI News",
                "published_at": "2026-12-15T08:00:00Z",
                "canonical_url": "https://openai.com/frontier-x",
                "content_fingerprint": "fp_fx_1",
                "title_fingerprint": "tfp_fx_1",
            },
            {
                "title": "Independent benchmarks for OpenAI Frontier-X Apache 2.0 weights",
                "link": "https://news.ycombinator.com/fx",
                "summary": "Frontier-X quantized GGUF benchmarks show strong FlashAttention throughput.",
                "source": "Hacker News AI",
                "published_at": "2026-12-15T09:00:00Z",
                "canonical_url": "https://news.ycombinator.com/fx",
                "content_fingerprint": "fp_fx_2",
                "title_fingerprint": "tfp_fx_2",
            },
        ],
        db_path=db_file,
    )

    with db_session(db_file, readonly=True) as conn:
        arts = [dict(r) for r in conn.execute("SELECT * FROM articles ORDER BY id ASC").fetchall()]

    cl = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
        similarity_threshold=0.30,
        rep_min_similarity=0.20,
    )
    e1 = cl.assign_article(arts[0])
    e2 = cl.assign_article(arts[1])
    assert e1["event_id"] == e2["event_id"]
    eid = e1["event_id"]

    # 3. Event-level analysis + cache hit + individual articles preserved
    res1 = analyze_event(eid, provider=MockLLMProvider(), db_path=db_file)
    assert res1["status"] == "completed" and res1["cache_hit"] is False
    res2 = analyze_event(eid, provider=MockLLMProvider(), db_path=db_file)
    assert res2["cache_hit"] is True
    assert analyze_pending_events(provider=MockLLMProvider(), db_path=db_file)["processed"] == 0

    with db_session(db_file, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 2

    # 4. Consolidated Telegram digest: disabled first, then mocked send, then idempotent no-dup
    dlv_off = deliver_event_digest(
        config=TelegramConfig(enabled=False, bot_token="", chat_id="", min_score=0.0, limit=5),
        db_path=db_file,
    )
    assert dlv_off["status"] == "disabled" and dlv_off["delivered"] is False

    sent_payloads = []
    monkeypatch.setattr(
        "keeping_up_with_ai.delivery.telegram.send_telegram_message",
        lambda token, chat_id, text: sent_payloads.append(text) or {"ok": True},
    )
    dlv_on = deliver_event_digest(
        config=TelegramConfig(enabled=True, bot_token="tok", chat_id="123", min_score=0.0, limit=5),
        db_path=db_file,
    )
    assert dlv_on["status"] == "sent" and dlv_on["delivered"] is True and len(sent_payloads) == 1
    assert "Frontier-X" in sent_payloads[0]

    # Second run must NOT send duplicate notification for already-sent event
    dlv_dup = deliver_event_digest(
        config=TelegramConfig(enabled=True, bot_token="tok", chat_id="123", min_score=0.0, limit=5),
        db_path=db_file,
    )
    assert dlv_dup["status"] == "empty" and len(sent_payloads) == 1

    # 5. FastAPI Web routes (/events, /events/{id}, /preferences)
    monkeypatch.setattr("keeping_up_with_ai.config.settings.DATABASE_PATH", db_file)
    monkeypatch.setattr("keeping_up_with_ai.database.connection.DATABASE_PATH", db_file)
    client = TestClient(create_app())

    r_events = client.get("/events")
    assert r_events.status_code == 200
    assert "Frontier-X" in r_events.text

    r_detail = client.get(f"/events/{eid}")
    assert r_detail.status_code == 200
    assert "AI-Generated Interpretation" in r_detail.text
    assert "Verified Source Evidence" in r_detail.text

    r_404 = client.get("/events/999999")
    assert r_404.status_code == 404

    r_pref_get = client.get("/preferences")
    assert r_pref_get.status_code == 200

    r_pref_post = client.post(
        "/preferences",
        data={"preferred_topics": "agents, inference", "min_importance_score": "0.55", "digest_max_events": "4", "digest_enabled": "true"},
    )
    assert r_pref_post.status_code == 200
    assert "Preferences saved." in r_pref_post.text
    assert get_user_preferences(db_path=db_file).preferred_topics == ["agents", "inference"]
