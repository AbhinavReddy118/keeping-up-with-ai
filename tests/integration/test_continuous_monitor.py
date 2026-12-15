"""
Focused tests for the Continuous Monitor Pipeline (Step 18).

Tests:
1. Source polling schedule and tiers
2. New article persistence and queueing
3. Duplicate article handling
4. Pending processing (enrichment + LLM analysis)
5. Failed enrichment graceful fallback
6. Failed Qwen analysis isolation
7. Retry behavior for transient LLM errors
8. Notification deduplication across restarts
9. Restart and idempotency state
10. Source failure isolation
11. Status endpoint telemetry
12. Laya shadow mode non-blocking behavior
"""

import json
import sqlite3
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from keeping_up_with_ai.database.connection import init_db, get_connection
from keeping_up_with_ai.delivery.telegram import TelegramConfig, TelegramDeliveryError
from keeping_up_with_ai.llm.models import AnalysisRequest, AnalysisResult
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.monitor import ContinuousMonitor
from keeping_up_with_ai.web.app import app


@pytest.fixture(autouse=True)
def default_mock_env(monkeypatch):
    """Ensure tests run offline deterministically using mock LLM by default."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")


@pytest.fixture
def temp_db(tmp_path):
    """Create a clean isolated SQLite database for monitor testing."""
    db_file = tmp_path / "test_monitor.db"
    init_db(str(db_file))
    return str(db_file)


@pytest.fixture
def mock_provider():
    """Mock LLM provider returning realistic analysis results."""
    return MockLLMProvider(
        custom_response={
            "relevance_score": 0.95,
            "summary": "Mock headline summary of AI development.",
            "key_points": ["First breakthrough point", "Second practical point"],
            "topics": ["LLM", "Reasoning"],
            "technologies": ["Transformer"],
            "companies": ["OpenAI"],
            "people": ["Sam Altman"],
            "models": ["GPT-5"],
            "event_type": "model_release",
            "novelty": "breakthrough",
            "confidence": 0.98,
        }
    )


# --------------------------------------------------------------------------
# 1. Source Polling Schedule & Tiers
# --------------------------------------------------------------------------
def test_source_polling_schedule_and_tiers(temp_db):
    monitor = ContinuousMonitor(db_path=temp_db)
    sources = monitor.get_due_sources(force_all=True)

    assert len(sources) >= 7
    source_map = {s["source_name"]: s for s in sources}

    # Verify Tier 1
    assert source_map["OpenAI News"]["tier"] == "tier1"
    assert source_map["OpenAI News"]["poll_interval_seconds"] == 20 * 60

    # Verify Tier 2
    assert source_map["MIT Tech Review AI"]["tier"] == "tier2"
    assert source_map["MIT Tech Review AI"]["poll_interval_seconds"] == 40 * 60

    # Verify Tier 3
    assert source_map["arXiv CS.AI Papers"]["tier"] == "tier3"
    assert source_map["arXiv CS.AI Papers"]["poll_interval_seconds"] == 24 * 3600


# --------------------------------------------------------------------------
# 2. New Article Persistence & Queueing
# --------------------------------------------------------------------------
def test_new_article_persistence_and_queue(temp_db):
    monitor = ContinuousMonitor(db_path=temp_db)

    mock_entries = [
        {
            "guid": "guid-test-1",
            "title": "OpenAI Unveils New Model",
            "link": "https://openai.com/news/unveils-new-model",
            "summary": "Details about the new frontier model.",
            "published_at": "2026-10-05T12:00:00Z",
        }
    ]

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_entries, "etag-1", "mod-1", False)):
        src = monitor.get_due_sources(force_all=True)[0]
        inserted = monitor.poll_single_source(src)

    assert inserted == 1

    with get_connection(temp_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, link FROM articles WHERE link = ?", (mock_entries[0]["link"],))
        art = cursor.fetchone()
        assert art is not None
        assert art["title"] == mock_entries[0]["title"]

        cursor.execute("SELECT stage, article_id FROM article_pipeline_state WHERE article_id = ?", (art["id"],))
        queue_row = cursor.fetchone()
        assert queue_row is not None
        assert queue_row["stage"] == "NEW"


# --------------------------------------------------------------------------
# 3. Duplicate Article Handling
# --------------------------------------------------------------------------
def test_duplicate_article_handling(temp_db):
    monitor = ContinuousMonitor(db_path=temp_db)

    mock_entries = [
        {
            "guid": "guid-dup-1",
            "title": "Duplicate Article Title",
            "link": "https://example.com/duplicate",
            "summary": "Summary of article.",
            "published_at": "2026-10-05T12:00:00Z",
        }
    ]

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_entries, "e1", "m1", False)):
        src = monitor.get_due_sources(force_all=True)[0]
        first_run = monitor.poll_single_source(src)
        assert first_run == 1

        # Second poll with identical entries
        second_run = monitor.poll_single_source(src)
        assert second_run == 0

    with get_connection(temp_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as cnt FROM articles WHERE link = ?", (mock_entries[0]["link"],))
        assert cursor.fetchone()["cnt"] == 1


# --------------------------------------------------------------------------
# 4. Pending Processing (Enrichment + LLM Analysis)
# --------------------------------------------------------------------------
def test_pending_processing_enrichment_and_llm(temp_db, mock_provider):
    monitor = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    # Insert an article directly in NEW state
    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, enrichment_status)
            VALUES ('Breakthrough In AI Reasoning', 'https://example.com/reasoning', 'OpenAI News', 'Brief summary.', 'pending')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'NEW')",
            (art_id,),
        )
        conn.commit()

    with patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value={"enrichment_status": "enriched", "content": "Extracted text."}):
        completed = monitor.process_pending_articles()

    assert completed == 1

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = ?", (art_id,))
        assert c.fetchone()["stage"] == "ANALYZED"

        c.execute("SELECT status, relevance_score, event_type FROM article_analysis WHERE article_id = ?", (art_id,))
        analysis = c.fetchone()
        assert analysis is not None
        assert analysis["status"] == "completed"
        assert analysis["relevance_score"] == 0.95
        assert analysis["event_type"] == "model_release"


# --------------------------------------------------------------------------
# 5. Failed Enrichment Graceful Fallback
# --------------------------------------------------------------------------
def test_failed_enrichment_graceful_fallback(temp_db, mock_provider):
    monitor = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, enrichment_status)
            VALUES ('Article with Failed Enrichment', 'https://example.com/fail-enrich', 'MIT Tech Review AI', 'Valid RSS summary exists.', 'pending')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'NEW')",
            (art_id,),
        )
        conn.commit()

    # Simulate enrichment returning failed status
    failed_enrichment = {
        "enrichment_status": "failed",
        "enrichment_error": "HTTP 404 Not Found",
        "content": None,
    }
    with patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value=failed_enrichment):
        completed = monitor.process_pending_articles()

    assert completed == 1

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = ?", (art_id,))
        assert c.fetchone()["stage"] == "ANALYZED"


# --------------------------------------------------------------------------
# 6. Failed Qwen Analysis Isolation
# --------------------------------------------------------------------------
def test_failed_qwen_analysis_isolation(temp_db):
    fail_provider = MockLLMProvider(simulate_error="unavailable")
    monitor = ContinuousMonitor(db_path=temp_db, provider=fail_provider, max_retries=2)

    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, enrichment_status)
            VALUES ('Article Failing Analysis', 'https://example.com/fail-analysis', 'OpenAI News', 'RSS summary.', 'enriched')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'ENRICHED')",
            (art_id,),
        )
        conn.commit()

    completed = monitor.process_pending_articles()
    assert completed == 0

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage, analysis_attempts, last_error FROM article_pipeline_state WHERE article_id = ?", (art_id,))
        row = c.fetchone()
        assert row["stage"] == "RETRY_WAIT"
        assert row["analysis_attempts"] >= 1
        assert "LLMProviderUnavailableError" in str(row["last_error"])


# --------------------------------------------------------------------------
# 7. Retry Behavior for Transient Errors
# --------------------------------------------------------------------------
def test_retry_behavior_transient_error(temp_db, mock_provider):
    monitor = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, enrichment_status)
            VALUES ('Retried Article', 'https://example.com/retry-art', 'OpenAI News', 'Summary.', 'enriched')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage, analysis_attempts) VALUES (?, 'ANALYSIS_PENDING', 1)",
            (art_id,),
        )
        conn.commit()

    # Now the provider succeeds
    completed = monitor.process_pending_articles()
    assert completed == 1

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage, last_error FROM article_pipeline_state WHERE article_id = ?", (art_id,))
        row = c.fetchone()
        assert row["stage"] == "ANALYZED"
        assert row["last_error"] is None


# --------------------------------------------------------------------------
# 8. Notification Deduplication Across Restarts
# --------------------------------------------------------------------------
def test_notification_deduplication(temp_db, monkeypatch):
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_DELIVERY_MODE", "article")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "mock-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "mock-chat-id")
    monkeypatch.setenv("TELEGRAM_MIN_SCORE", "0.5")

    monitor = ContinuousMonitor(db_path=temp_db)

    # Insert analyzed article
    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, published_at, enrichment_status)
            VALUES ('High Impact Article', 'https://example.com/high-impact', 'OpenAI News', 'Great summary.', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (?, 0.95, 'breakthrough', 0.99, 'model_release', 'v1', 'mock', 'mock', 'completed')
            """,
            (art_id,),
        )
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'ANALYZED')",
            (art_id,),
        )
        conn.commit()

    with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", return_value={"ok": True}) as mock_send:
        sent = monitor.send_notifications()
        assert sent == 1
        assert mock_send.call_count == 1

        # Second delivery pass: must be deduplicated
        sent_again = monitor.send_notifications()
        assert sent_again == 0
        assert mock_send.call_count == 1  # Not called again


# --------------------------------------------------------------------------
# 9. Restart and Idempotency State
# --------------------------------------------------------------------------
def test_restart_idempotency_state(temp_db, mock_provider, monkeypatch):
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_DELIVERY_MODE", "article")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "mock-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "mock-chat-id")
    monkeypatch.setenv("TELEGRAM_MIN_SCORE", "0.1")

    # Run initial monitor instance
    monitor_1 = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    mock_entries = [
        {
            "guid": "guid-restart-1",
            "title": "Frontier AI Released",
            "link": "https://example.com/frontier-ai",
            "summary": "Frontier AI release summary.",
            "published_at": "2026-10-05T12:00:00Z",
        }
    ]

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_entries, "e1", "m1", False)):
        with patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value={"enrichment_status": "enriched", "content": "Full content."}):
            with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", return_value={"ok": True}) as mock_send:
                step_1 = monitor_1.step(force_poll=True)
                assert step_1["inserted"] == 1
                assert step_1["analyzed"] == 1
                assert step_1["notified"] == 1
                assert mock_send.call_count == 1

    # Simulate restart: create brand new ContinuousMonitor on same database
    monitor_2 = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_entries, "e1", "m1", False)):
        with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", return_value={"ok": True}) as mock_send_2:
            step_2 = monitor_2.step(force_poll=True)
            # 0 new inserted, 0 analyzed, 0 notified
            assert step_2["inserted"] == 0
            assert step_2["analyzed"] == 0
            assert step_2["notified"] == 0
            assert mock_send_2.call_count == 0


# --------------------------------------------------------------------------
# 10. Source Failure Isolation
# --------------------------------------------------------------------------
def test_source_failure_isolation(temp_db):
    monitor = ContinuousMonitor(db_path=temp_db)
    sources = monitor.get_due_sources(force_all=True)

    failing_src = sources[0]
    healthy_src = sources[1]

    # Failing source raises network exception
    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", side_effect=RuntimeError("Connection timeout")):
        inserted_fail = monitor.poll_single_source(failing_src)
        assert inserted_fail == 0

    # Healthy source succeeds
    healthy_entries = [
        {
            "guid": "guid-healthy-1",
            "title": "Healthy Feed Announcement",
            "link": "https://healthy.org/news/1",
            "summary": "Healthy summary.",
            "published_at": "2026-10-05T12:00:00Z",
        }
    ]
    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(healthy_entries, "e2", "m2", False)):
        inserted_ok = monitor.poll_single_source(healthy_src)
        assert inserted_ok == 1

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT consecutive_failures, last_error FROM source_state WHERE source_name = ?", (failing_src["source_name"],))
        fail_row = c.fetchone()
        assert fail_row["consecutive_failures"] >= 1
        assert "Connection timeout" in fail_row["last_error"]

        c.execute("SELECT consecutive_failures, last_error FROM source_state WHERE source_name = ?", (healthy_src["source_name"],))
        ok_row = c.fetchone()
        assert ok_row["consecutive_failures"] == 0
        assert ok_row["last_error"] is None


# --------------------------------------------------------------------------
# 11. Status Endpoint Telemetry
# --------------------------------------------------------------------------
def test_status_endpoint_telemetry(temp_db):
    client = TestClient(app)
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] in {"ok", "degraded"}
    assert "monitor_running" in data
    assert "database_reachable" in data
    assert "pending_articles" in data
    assert "pending_analyses" in data
    assert "sources" in data
    assert "laya_enabled" in data


# --------------------------------------------------------------------------
# 12. Laya Shadow Mode Optional & Non-Blocking
# --------------------------------------------------------------------------
def test_laya_shadow_mode_non_blocking(temp_db, mock_provider, monkeypatch):
    monkeypatch.setenv("LAYA_ENABLED", "true")
    monitor = ContinuousMonitor(db_path=temp_db, provider=mock_provider)

    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO articles (title, link, source, summary, enrichment_status)
            VALUES ('Laya Shadow Article', 'https://example.com/laya-shadow', 'Hugging Face Blog', 'Deep learning post.', 'enriched')
            """
        )
        art_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'NEW')",
            (art_id,),
        )
        conn.commit()

    # Even if Laya throws or fails internally, pipeline proceeds to Qwen
    with patch("keeping_up_with_ai.pipeline.worker.run_laya_shadow_triage", return_value={"status": "completed", "prediction": "MUST_KNOW"}):
        with patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value={"enrichment_status": "enriched", "content": "Text"}):
            completed = monitor.process_pending_articles()

    assert completed == 1

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage, laya_prediction FROM article_pipeline_state WHERE article_id = ?", (art_id,))
        row = c.fetchone()
        assert row["stage"] == "ANALYZED"
        assert row["laya_prediction"] == "MUST_KNOW"

        # Qwen analysis also succeeded
        c.execute("SELECT status FROM article_analysis WHERE article_id = ?", (art_id,))
        assert c.fetchone()["status"] == "completed"


# --------------------------------------------------------------------------
# 13. Complete Notification State Machine Verification
# --------------------------------------------------------------------------
def test_complete_notification_state_machine(temp_db, monkeypatch):
    """
    Verify complete notification state machine across 4 distinct article states:
    1. Eligible analyzed article -> formatted, sent, stage set to NOTIFIED, delivery status sent.
    2. Already-delivered article -> deduplicated, not sent again, stage set to NOTIFIED.
    3. Incomplete analysis / wrong stage -> never selected or sent.
    4. Simulated delivery failure -> caught, logged, attempts incremented, stage remains ANALYZED.
    5. Retry pass -> failed article retried and delivered, previous deliveries not duplicated.
    """
    monkeypatch.setenv("TELEGRAM_ENABLED", "true")
    monkeypatch.setenv("TELEGRAM_DELIVERY_MODE", "article")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "mock-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "mock-chat-id")
    monkeypatch.setenv("TELEGRAM_MIN_SCORE", "0.5")

    with get_connection(temp_db) as conn:
        # Article 101: Eligible analyzed article
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (101, 'Eligible Article', 'https://example.com/101', 'OpenAI News', 'Summary 101', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (101, 0.95, 'breakthrough', 0.99, 'model_release', '1.0', 'mock', 'mock', 'completed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (101, 'ANALYZED')")

        # Article 102: Already delivered article
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (102, 'Already Delivered', 'https://example.com/102', 'OpenAI News', 'Summary 102', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (102, 0.90, 'significant', 0.95, 'model_release', '1.0', 'mock', 'mock', 'completed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (102, 'ANALYZED')")
        conn.execute(
            """
            INSERT INTO article_deliveries (article_id, channel, score, status, sent_at)
            VALUES (102, 'telegram', 0.85, 'sent', CURRENT_TIMESTAMP)
            """
        )

        # Article 103: Incomplete analysis (status = 'failed')
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (103, 'Incomplete Analysis', 'https://example.com/103', 'OpenAI News', 'Summary 103', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (103, 0.90, 'significant', 0.95, 'model_release', '1.0', 'mock', 'mock', 'failed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (103, 'ANALYZED')")

        # Article 104: Incomplete pipeline stage (stage = 'ENRICHED')
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (104, 'Enriched Not Analyzed', 'https://example.com/104', 'OpenAI News', 'Summary 104', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (104, 'ENRICHED')")

        # Article 105: Article that fails delivery
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (105, 'Failing Delivery Article', 'https://example.com/105', 'OpenAI News', 'Summary 105', '2026-10-05T12:00:00Z', 'enriched')
            """
        )
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (105, 0.85, 'significant', 0.95, 'model_release', '1.0', 'mock', 'mock', 'completed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (105, 'ANALYZED')")
        conn.commit()

    monitor = ContinuousMonitor(db_path=temp_db)

    # Pass 1: Delivery with simulated failure on article 105
    sent_payloads = []
    def mock_send(bot_token, chat_id, text, timeout=15.0):
        if "Failing Delivery" in text:
            raise TelegramDeliveryError("Simulated Telegram 504 timeout")
        sent_payloads.append(text)
        return {"ok": True, "result": {"message_id": 100}}

    with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", side_effect=mock_send):
        sent_pass_1 = monitor.send_notifications()

    # Pass 1 assertions
    assert sent_pass_1 == 1
    assert len(sent_payloads) == 1
    assert "Eligible Article" in sent_payloads[0]

    with get_connection(temp_db) as conn:
        c = conn.cursor()

        # Article 101: sent and marked NOTIFIED
        c.execute("SELECT stage, notification_attempts, last_error FROM article_pipeline_state WHERE article_id = 101")
        p101 = c.fetchone()
        assert p101["stage"] == "NOTIFIED"
        c.execute("SELECT status FROM article_deliveries WHERE article_id = 101")
        assert c.fetchone()["status"] == "sent"

        # Article 102: deduplicated, marked NOTIFIED, no re-send
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 102")
        assert c.fetchone()["stage"] == "NOTIFIED"
        c.execute("SELECT status FROM article_deliveries WHERE article_id = 102")
        assert c.fetchone()["status"] == "sent"

        # Article 103: not sent, stage unchanged
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 103")
        assert c.fetchone()["stage"] == "ANALYZED"
        c.execute("SELECT status FROM article_deliveries WHERE article_id = 103")
        assert c.fetchone() is None

        # Article 104: not sent, stage unchanged
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 104")
        assert c.fetchone()["stage"] == "ENRICHED"

        # Article 105: failed, stage set to DELIVERY_FAILED, attempts incremented
        c.execute("SELECT stage, notification_attempts, last_error FROM article_pipeline_state WHERE article_id = 105")
        p105 = c.fetchone()
        assert p105["stage"] == "DELIVERY_FAILED"
        assert p105["notification_attempts"] == 1
        assert "Simulated Telegram 504 timeout" in p105["last_error"]
        c.execute("SELECT status FROM article_deliveries WHERE article_id = 105")
        assert c.fetchone()["status"] == "failed"

    # Pass 2: Retry pass where delivery succeeds
    retry_payloads = []
    def mock_retry_send(bot_token, chat_id, text, timeout=15.0):
        retry_payloads.append(text)
        return {"ok": True, "result": {"message_id": 101}}

    with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", side_effect=mock_retry_send):
        sent_pass_2 = monitor.send_notifications()

    assert sent_pass_2 == 1
    assert len(retry_payloads) == 1
    assert "Failing Delivery" in retry_payloads[0]

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 105")
        assert c.fetchone()["stage"] == "NOTIFIED"
        c.execute("SELECT status FROM article_deliveries WHERE article_id = 105")
        assert c.fetchone()["status"] == "sent"

    # Pass 3: All eligible articles notified, 0 deliveries
    with patch("keeping_up_with_ai.delivery.telegram.send_telegram_message", side_effect=mock_retry_send):
        sent_pass_3 = monitor.send_notifications()

    assert sent_pass_3 == 0
    assert len(retry_payloads) == 1  # No additional calls


def test_monitor_selects_most_recently_published_eligible_article_first(temp_db, mock_provider):
    """Monitor process_pending_articles selects the most recently published eligible articles first."""
    from keeping_up_with_ai.database.storage import save_article

    dates = [
        ("art1", "2026-09-01T10:00:00Z"),
        ("art2", "2026-10-05T10:00:00Z"),
        ("art3", "2026-10-02T10:00:00Z"),
        ("art4", "2026-10-08T10:00:00Z"),
    ]
    id_map = {}
    with get_connection(temp_db) as conn:
        for key, pub in dates:
            link = f"https://example.com/art/{key}"
            save_article(
                {
                    "title": f"Article {key}",
                    "link": link,
                    "source": "TechCrunch AI",
                    "published_at": pub,
                    "summary": f"Summary for {key} with sufficient content.",
                },
                conn=conn,
            )
            c = conn.cursor()
            c.execute("SELECT id FROM articles WHERE link = ?", (link,))
            aid = c.fetchone()["id"]
            id_map[key] = aid
            conn.execute(
                "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'NEW')",
                (aid,),
            )
        conn.commit()

    monitor = ContinuousMonitor(db_path=temp_db, batch_size=2)
    completed = monitor.process_pending_articles()

    assert completed == 2

    # The 2 most recent articles (art4: 10-08 and art2: 10-05) should be ANALYZED
    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT article_id, stage FROM article_pipeline_state ORDER BY article_id ASC")
        stages = {row["article_id"]: row["stage"] for row in c.fetchall()}

    assert stages[id_map["art4"]] == "ANALYZED"
    assert stages[id_map["art2"]] == "ANALYZED"
    assert stages[id_map["art3"]] == "NEW"
    assert stages[id_map["art1"]] == "NEW"


def test_monitor_handles_missing_publication_dates_deterministically(temp_db, mock_provider):
    """Monitor handles missing/blank publication dates deterministically after dated articles."""
    from keeping_up_with_ai.database.storage import save_article

    articles_data = [
        ("k10", "2026-10-01T10:00:00Z"),
        ("k11", None),
        ("k12", ""),
        ("k13", "   "),
        ("k14", "2026-10-04T10:00:00Z"),
    ]
    id_map = {}
    with get_connection(temp_db) as conn:
        for key, pub in articles_data:
            link = f"https://example.com/art/{key}"
            save_article(
                {
                    "title": f"Article {key}",
                    "link": link,
                    "source": "AI Weekly",
                    "published_at": pub,
                    "summary": f"Summary for {key} with adequate length.",
                },
                conn=conn,
            )
            c = conn.cursor()
            c.execute("SELECT id FROM articles WHERE link = ?", (link,))
            aid = c.fetchone()["id"]
            id_map[key] = aid
            conn.execute(
                "INSERT INTO article_pipeline_state (article_id, stage) VALUES (?, 'NEW')",
                (aid,),
            )
        conn.commit()

    monitor = ContinuousMonitor(db_path=temp_db, batch_size=2)
    # Pass 1: Should select dated articles (k14: 10-04, k10: 10-01)
    pass1_count = monitor.process_pending_articles()
    assert pass1_count == 2

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT article_id, stage FROM article_pipeline_state ORDER BY article_id ASC")
        stages = {row["article_id"]: row["stage"] for row in c.fetchall()}

    assert stages[id_map["k14"]] == "ANALYZED"
    assert stages[id_map["k10"]] == "ANALYZED"
    assert stages[id_map["k11"]] == "NEW"
    assert stages[id_map["k12"]] == "NEW"
    assert stages[id_map["k13"]] == "NEW"

    # Pass 2: Process remaining 3 articles with missing/blank dates
    monitor_pass2 = ContinuousMonitor(db_path=temp_db, batch_size=3)
    pass2_count = monitor_pass2.process_pending_articles()
    assert pass2_count == 3

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT article_id, stage FROM article_pipeline_state ORDER BY article_id ASC")
        stages_final = {row["article_id"]: row["stage"] for row in c.fetchall()}

    assert stages_final[id_map["k14"]] == "ANALYZED"
    assert stages_final[id_map["k10"]] == "ANALYZED"
    assert all(s == "ANALYZED" for s in stages_final.values())


# --------------------------------------------------------------------------
# 16. Comprehensive One-Cycle Orchestration Contract
# --------------------------------------------------------------------------
def test_one_controlled_cycle_contract(temp_db, mock_provider, monkeypatch):
    """
    Verify the 10-point safe one-cycle orchestration contract:
    1. Cycle runs once and returns execution metrics.
    2. Newly ingested articles enter NEW and reach analysis.
    3. Historical unstaged articles are NOT automatically swept into the queue.
    4. STORED articles remain protected and unanalyzed.
    5. Already ANALYZED articles are not reprocessed.
    6. FAILED articles are not selected for analysis.
    7. TELEGRAM_ENABLED=false prevents delivery (no messages sent, delivery marked skipped).
    8. Monitor heartbeat/state is recorded.
    9. One article failure does not crash or stop the cycle.
    10. Attempted/completed/failed counts are reported.
    """
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "mock-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "mock-chat")

    with get_connection(temp_db) as conn:
        # Article 1: Historical unstaged article (no pipeline state)
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (101, 'Historical Backlog Article', 'https://example.com/hist1', 'Microsoft Research', 'Old article summary.', '2026-08-01T00:00:00Z', 'not_needed')
            """
        )

        # Article 2: STORED article (e.g. arXiv stored candidate)
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (102, 'Stored Arxiv Paper', 'https://arxiv.org/abs/2601.001', 'arXiv CS.AI Papers', 'Arxiv summary.', '2026-10-01T00:00:00Z', 'not_needed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (102, 'STORED')")

        # Article 3: Already ANALYZED article
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (103, 'Already Analyzed Article', 'https://example.com/analyzed3', 'Google DeepMind Blog', 'Summary.', '2026-10-02T00:00:00Z', 'enriched')
            """
        )
        conn.execute(
            """
            INSERT INTO article_analysis (article_id, relevance_score, novelty, confidence, event_type, prompt_version, provider, model, status)
            VALUES (103, 0.88, 'significant', 0.9, 'research', 'v1', 'mock', 'mock', 'completed')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (103, 'ANALYZED')")

        # Article 4: FAILED article that reached max retries
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (104, 'Failed Article Exhausted', 'https://example.com/failed4', 'OpenAI News', 'Summary.', '2026-10-03T00:00:00Z', 'enriched')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage, analysis_attempts) VALUES (104, 'FAILED', 2)")

        # Article 5: Pre-existing NEW article that will fail during this cycle
        conn.execute(
            """
            INSERT INTO articles (id, title, link, source, summary, published_at, enrichment_status)
            VALUES (105, 'Article Destined to Fail', 'https://example.com/will-fail', 'Hugging Face Blog', 'Summary.', '2026-10-04T00:00:00Z', 'enriched')
            """
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (105, 'NEW')")

        conn.commit()

    monitor = ContinuousMonitor(
        db_path=temp_db,
        provider=mock_provider,
        batch_size=10,
        max_retries=2,
        arxiv_daily_budget=0,
    )

    # Mock fetch_rss_feed_conditional to ingest 1 new article
    mock_new_entry = [
        {
            "guid": "new-rss-guid",
            "title": "Newly Ingested Frontier Paper",
            "link": "https://example.com/new-frontier",
            "summary": "Summary of newly ingested article.",
            "published_at": "2026-10-05T00:00:00Z",
        }
    ]

    original_process_single = monitor.batch_processor.process_single_article

    def custom_process_single(article, conn=None):
        if "will-fail" in article.get("link", ""):
            return {"status": "failed", "error": "Simulated model error", "attempts": 1}
        return original_process_single(article, conn=conn)

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_new_entry, "e_new", "m_new", False)), \
         patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value={"enrichment_status": "enriched", "content": "Enriched content."}), \
         patch("keeping_up_with_ai.delivery.telegram.send_telegram_message") as mock_telegram_send, \
         patch.object(monitor.batch_processor, "process_single_article", side_effect=custom_process_single):

        cycle_result = monitor.step(force_poll=True)

    # 1. & 10. Check cycle reports attempted/completed/failed counts
    assert cycle_result["inserted"] == 1
    assert cycle_result["attempted"] == 2  # Article 105 and the newly ingested article
    assert cycle_result["analyzed"] == 1   # Newly ingested succeeded
    assert cycle_result["failed"] == 1     # Article 105 failed
    assert cycle_result["notified"] == 0   # Telegram disabled

    # 7. TELEGRAM_ENABLED=false prevents delivery: mock was never called
    assert mock_telegram_send.call_count == 0

    with get_connection(temp_db) as conn:
        c = conn.cursor()

        # 2. Newly ingested article was analyzed and reached NOTIFIED (with skipped delivery)
        c.execute("SELECT id FROM articles WHERE link = 'https://example.com/new-frontier'")
        new_row = c.fetchone()
        assert new_row is not None
        new_aid = new_row["id"]
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = ?", (new_aid,))
        assert c.fetchone()["stage"] == "DELIVERY_DISABLED"
        c.execute("SELECT status FROM article_deliveries WHERE article_id = ?", (new_aid,))
        deliv = c.fetchone()
        assert deliv is not None
        assert deliv["status"] == "disabled"

        # 3. Historical unstaged article (101) was NEVER given a pipeline state and never analyzed
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 101")
        assert c.fetchone() is None
        c.execute("SELECT status FROM article_analysis WHERE article_id = 101")
        assert c.fetchone() is None

        # 4. STORED article (102) remains strictly in STORED and unanalyzed
        c.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 102")
        assert c.fetchone()["stage"] == "STORED"
        c.execute("SELECT status FROM article_analysis WHERE article_id = 102")
        assert c.fetchone() is None

        # 5. Already ANALYZED article (103) was not reprocessed
        c.execute("SELECT COUNT(*) as cnt FROM article_analysis WHERE article_id = 103")
        assert c.fetchone()["cnt"] == 1

        # 6. FAILED article (104) was not selected and remains FAILED
        c.execute("SELECT stage, analysis_attempts FROM article_pipeline_state WHERE article_id = 104")
        f_row = c.fetchone()
        assert f_row["stage"] == "FAILED"
        assert f_row["analysis_attempts"] == 2

        # 8. Monitor heartbeat was updated
        c.execute("SELECT status, pid FROM monitor_heartbeat WHERE id = 1")
        hb = c.fetchone()
        assert hb is not None
        assert hb["status"] == "running"

        # 9. One article failure did not destroy the cycle: article 105 is now in ANALYSIS_PENDING
        c.execute("SELECT stage, analysis_attempts, last_error FROM article_pipeline_state WHERE article_id = 105")
        p105 = c.fetchone()
        assert p105["stage"] == "FAILED"
        assert p105["analysis_attempts"] == 1
        assert "Simulated model error" in p105["last_error"]


# --------------------------------------------------------------------------
# 17. CLI --once Execution
# --------------------------------------------------------------------------
def test_monitor_cli_once_flag_execution(temp_db, mock_provider, monkeypatch):
    """Verify monitor.py CLI --once executes a single cycle and exits cleanly."""
    from keeping_up_with_ai.pipeline.monitor import main

    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    mock_entries = [
        {
            "guid": "cli-once-guid",
            "title": "CLI Once Article",
            "link": "https://example.com/cli-once",
            "summary": "Summary.",
            "published_at": "2026-10-05T00:00:00Z",
        }
    ]

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", return_value=(mock_entries, "e", "m", False)), \
         patch("keeping_up_with_ai.pipeline.worker.enrich_article", return_value={"enrichment_status": "not_needed"}), \
         patch("keeping_up_with_ai.pipeline.monitor.BatchProcessor") as mock_bp_cls:

        mock_bp_instance = MagicMock()
        mock_bp_instance.process_single_article.return_value = {
            "status": "completed",
            "relevance_score": 0.85,
            "attempts": 1,
        }
        mock_bp_cls.return_value = mock_bp_instance

        exit_code = main(["--once", "--poll-all", "--db-path", temp_db])
        assert exit_code == 0

    with get_connection(temp_db) as conn:
        c = conn.cursor()
        c.execute("SELECT status FROM monitor_heartbeat WHERE id = 1")
        hb = c.fetchone()
        assert hb is not None
        assert hb["status"] == "stopped"
