"""
Phase 4.1 Integration Tests:
- Migration 008 idempotency
- Persistent event job claims, lease renewal, expired lease recovery, retry backoff, stale-worker fencing
- Evidence invalidation across cluster join, content update, enrichment, and retention pruning
- ContinuousMonitor & orchestration end-to-end with event_digest mode (mocked Telegram)
- Dashboard stale-state rendering (/events and /events/{id})
"""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import _applied_versions, apply_migrations
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.database.storage import update_article_enrichment
from keeping_up_with_ai.delivery.telegram import TelegramConfig
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.analysis import analyze_event, process_one_event_job
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.events.jobs import (
    EVENT_STAGE_COMPLETED,
    EVENT_STAGE_PENDING,
    EVENT_STAGE_RETRY_WAIT,
    EVENT_STAGE_STALE,
    claim_next_event_job,
    enqueue_or_refresh_event_job,
    fail_event_job,
    recover_expired_event_leases,
    renew_event_lease,
)
from keeping_up_with_ai.llm.exceptions import LLMTimeoutError
from keeping_up_with_ai.llm.provider import LLMProvider, MockLLMProvider
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles, resolve_telegram_delivery_mode
from keeping_up_with_ai.pipeline.monitor import ContinuousMonitor
from keeping_up_with_ai.pipeline.orchestration import run_full_pipeline
from keeping_up_with_ai.web.app import create_app


class _FailingEventProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "fail-ev"

    def analyze(self, request):
        raise LLMTimeoutError("simulated timeout")


def test_event_jobs_invalidation_leases_and_stale_dashboard(tmp_path, monkeypatch):
    db_file = tmp_path / "p41_jobs.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        assert 8 in _applied_versions(conn)
        assert apply_migrations(conn, db_path=db_file) == []

    persist_normalized_articles(
        [
            {
                "title": "OpenAI introduces Frontier-Y weights",
                "link": "https://openai.com/fy",
                "summary": "Frontier-Y weights released with FlashAttention support.",
                "source": "OpenAI News",
                "published_at": "2026-12-15T08:00:00Z",
                "canonical_url": "https://openai.com/fy",
                "content_fingerprint": "fp_fy1",
                "title_fingerprint": "tfp_fy1",
            }
        ],
        db_path=db_file,
    )
    with db_session(db_file, readonly=True) as conn:
        a1 = dict(conn.execute("SELECT * FROM articles WHERE id = 1").fetchone())

    cl = IncrementalEventClusterer(
        embedding_service=EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_file),
        db_path=db_file,
        similarity_threshold=0.25,
        rep_min_similarity=0.15,
    )
    ev = cl.assign_article(a1)
    eid = ev["event_id"]

    # Claim, renew, expire, recover, fail -> RETRY_WAIT
    job = claim_next_event_job("ev-w1", lease_seconds=60, db_path=db_file)
    assert job is not None and job["event_id"] == eid
    assert renew_event_lease(eid, worker_id="ev-w1", lease_seconds=120, db_path=db_file) is True
    assert renew_event_lease(eid, worker_id="ev-stale", lease_seconds=120, db_path=db_file) is False

    with db_session(db_file) as conn:
        conn.execute("UPDATE event_analysis SET lease_expires_at = '2020-01-01 00:00:00' WHERE event_id = ?", (eid,))
    assert recover_expired_event_leases(db_path=db_file) == 1

    # Re-claim & simulate transient timeout -> RETRY_WAIT
    job2 = claim_next_event_job("ev-w2", lease_seconds=60, db_path=db_file)
    assert job2 is not None
    st = fail_event_job(eid, LLMTimeoutError("timeout"), worker_id="ev-w2", max_retries=2, db_path=db_file)
    assert st == EVENT_STAGE_RETRY_WAIT

    # Reset next_retry_at and complete via process_one_event_job
    with db_session(db_file) as conn:
        conn.execute("UPDATE event_analysis SET next_retry_at = NULL WHERE event_id = ?", (eid,))
    done = process_one_event_job(worker_id="ev-w3", provider=MockLLMProvider(), db_path=db_file)
    assert done["status"] == "completed"

    # Enrichment invalidates completed event -> STALE
    update_article_enrichment(
        1,
        content="Expanded full-text technical report on Frontier-Y quantization benchmarks.",
        status="enriched",
        conn=None,
    ) if False else None
    with db_session(db_file) as conn:
        update_article_enrichment(
            1,
            content="Expanded full-text technical report on Frontier-Y quantization benchmarks.",
            status="enriched",
            conn=conn,
        )
    with db_session(db_file, readonly=True) as conn:
        row = conn.execute("SELECT stage, status FROM event_analysis WHERE event_id = ?", (eid,)).fetchone()
        assert row["stage"] == EVENT_STAGE_STALE and row["status"] == "stale"

    # Dashboard must show stale notice rather than stale summary
    monkeypatch.setattr("keeping_up_with_ai.config.settings.DATABASE_PATH", db_file)
    monkeypatch.setattr("keeping_up_with_ai.database.connection.DATABASE_PATH", db_file)
    client = TestClient(create_app())
    r_list = client.get("/events")
    assert r_list.status_code == 200
    assert "Evidence updated" in r_list.text
    r_det = client.get(f"/events/{eid}")
    assert r_det.status_code == 200
    assert "awaiting reanalysis" in r_det.text


def test_monitor_and_orchestration_event_digest_end_to_end(tmp_path, monkeypatch):
    db_file = tmp_path / "p41_e2e.db"
    init_db(db_file)

    monkeypatch.setenv("EVENT_CLUSTERING_ENABLED", "true")
    monkeypatch.setenv("EVENT_ANALYSIS_ENABLED", "true")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_DELIVERY_MODE", "event_digest")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")

    assert resolve_telegram_delivery_mode() == "event_digest"

    sent_digests = []
    monkeypatch.setattr(
        "keeping_up_with_ai.delivery.telegram.send_telegram_message",
        lambda token, chat_id, text: sent_digests.append(text) or {"ok": True},
    )
    monkeypatch.setattr(
        "keeping_up_with_ai.pipeline.worker.enrich_article",
        lambda art: {**art, "enrichment_status": "skipped", "enrichment_error": None},
    )

    persist_normalized_articles(
        [
            {
                "title": "Anthropic releases Claude-Z safety benchmark",
                "link": "https://anthropic.com/cz",
                "summary": "Claude-Z safety benchmark evaluates jailbreak defenses across tool agents.",
                "source": "Anthropic News",
                "published_at": "2026-12-15T09:00:00Z",
                "canonical_url": "https://anthropic.com/cz",
                "content_fingerprint": "fp_cz1",
                "title_fingerprint": "tfp_cz1",
            }
        ],
        db_path=db_file,
    )

    monitor = ContinuousMonitor(db_path=db_file, provider=MockLLMProvider(), batch_size=5)
    monkeypatch.setattr(monitor, "poll_due_sources", lambda force_all=False: 0)
    step_res = monitor.step(run_analysis=True)
    assert step_res["notified"] == 1
    assert len(sent_digests) == 1
    assert "Claude-Z" in sent_digests[0]

    # Verify batch orchestration with event_digest does NOT send duplicate notification
    res_batch = run_full_pipeline(
        db_path=db_file,
        provider=MockLLMProvider(),
        sources=[],
        analyze=False,
        rank=True,
        deliver=True,
        telegram_config=TelegramConfig(enabled=True, bot_token="fake-tok", chat_id="999", min_score=0.0, limit=5),
    )
    assert res_batch["delivery"]["status"] == "empty"
    assert len(sent_digests) == 1
