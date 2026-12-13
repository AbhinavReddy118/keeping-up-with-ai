"""
Phase 1B Reliability & Unification test suite.

Covers:
- Centralized SQLite connection pragmas (WAL, foreign_keys, busy_timeout, readonly, rollback)
- Versioned schema migrations & historical orphan archival
- Recoverable FK-safe retention & active-job protection
- Persistent analysis queue (idempotency, atomic claiming, concurrent workers, lease recovery, retry backoff)
- Decoupled background AnalysisWorker during slow LLM inference
- Explicit delivery states including DELIVERY_UNCERTAIN on timeout
- Runtime LLM provider configuration precedence
"""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from keeping_up_with_ai.database.connection import db_session, get_connection, init_db
from keeping_up_with_ai.database.migrations import verify_database_integrity
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.delivery.telegram import (
    TelegramConfig,
    send_notification_for_article,
)
from keeping_up_with_ai.llm.models import AnalysisRequest
from keeping_up_with_ai.llm.provider import MockLLMProvider, get_llm_provider
from keeping_up_with_ai.pipeline.jobs import (
    claim_next_analysis_job,
    complete_analysis_job,
    enqueue_article,
    fail_analysis_job,
    get_queue_stats,
    recover_expired_leases,
)
from keeping_up_with_ai.pipeline.state import (
    STAGE_ANALYZED,
    STAGE_ANALYZING,
    STAGE_DELIVERY_UNCERTAIN,
    STAGE_FAILED,
    STAGE_NEW,
    STAGE_RETRY_WAIT,
)
from keeping_up_with_ai.pipeline.worker import AnalysisWorker


def test_connection_pragmas_and_readonly_and_rollback(tmp_path):
    db_file = str(tmp_path / "pragmas.db")
    init_db(db_file)

    with db_session(db_file) as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert fk == 1
        assert bt == 5000

    # Rollback on exception
    with pytest.raises(RuntimeError):
        with db_session(db_file) as conn:
            conn.execute(
                "INSERT INTO articles (title, link, source) VALUES ('Rollback Test', 'https://rb.test/1', 'OpenAI News')"
            )
            raise RuntimeError("Force rollback")

    with db_session(db_file, readonly=True) as ro_conn:
        cnt = ro_conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        assert cnt == 0
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute(
                "INSERT INTO articles (title, link, source) VALUES ('RO Fail', 'https://ro.test/1', 'OpenAI News')"
            )


def test_migration_archives_historical_orphans_and_backs_up(tmp_path):
    db_file = tmp_path / "legacy_v1.db"
    # Build a raw pre-migration V1 DB with FK disabled and an orphaned delivery row
    raw = sqlite3.connect(str(db_file))
    raw.execute(
        """
        CREATE TABLE articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            link TEXT UNIQUE NOT NULL,
            summary TEXT,
            source TEXT NOT NULL,
            published_at TEXT,
            raw_content TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    raw.execute(
        """
        CREATE TABLE article_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL UNIQUE,
            prompt_version TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    raw.execute(
        """
        CREATE TABLE article_pipeline_state (
            article_id INTEGER PRIMARY KEY,
            stage TEXT NOT NULL DEFAULT 'NEW',
            laya_status TEXT,
            laya_prediction TEXT,
            laya_metadata TEXT,
            enrichment_attempts INTEGER NOT NULL DEFAULT 0,
            analysis_attempts INTEGER NOT NULL DEFAULT 0,
            notification_attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    raw.execute(
        """
        CREATE TABLE article_deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            article_id INTEGER NOT NULL UNIQUE,
            channel TEXT NOT NULL DEFAULT 'telegram',
            score REAL,
            sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT NOT NULL
        )
        """
    )
    raw.execute(
        """
        CREATE TABLE arxiv_selection_log (
            article_id INTEGER PRIMARY KEY,
            selected_date TEXT NOT NULL,
            score REAL NOT NULL,
            announce_type TEXT,
            promoted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    raw.execute("INSERT INTO articles (id, title, link, source) VALUES (1, 'Valid', 'https://v.test/1', 'OpenAI News')")
    # Orphan delivery row for deleted article_id=999
    raw.execute("INSERT INTO article_deliveries (article_id, channel, score, status) VALUES (999, 'telegram', 0.9, 'sent')")
    raw.commit()
    raw.close()

    init_db(str(db_file))

    # Pre-migration backup exists
    assert (tmp_path / "legacy_v1.db.pre_migration_v2.bak").exists()

    with db_session(str(db_file), readonly=True) as conn:
        report = verify_database_integrity(conn)
        assert report["ok"] is True
        assert report["foreign_key_violations"] == []

        audit_rows = conn.execute("SELECT * FROM orphaned_records_audit").fetchall()
        assert len(audit_rows) == 1
        assert audit_rows[0]["source_table"] == "article_deliveries"
        assert audit_rows[0]["original_article_id"] == 999

    # Repeatable init_db is a no-op
    init_db(str(db_file))


def test_retention_protects_active_jobs_and_cleans_all_child_tables(tmp_path):
    db_file = str(tmp_path / "ret.db")
    arch_file = str(tmp_path / "ret_arch.db")
    init_db(db_file)

    old_date = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    with db_session(db_file) as conn:
        # 1: Old & NOTIFIED (eligible for pruning, has delivery + pipeline + analysis)
        conn.execute(
            "INSERT INTO articles (id, title, link, source, published_at) VALUES (1, 'Old Done', 'https://r.test/1', 'OpenAI News', ?)",
            (old_date,),
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (1, 'NOTIFIED')")
        conn.execute(
            "INSERT INTO article_analysis (article_id, relevance_score, summary, event_type, novelty, confidence, prompt_version, provider, model, status) VALUES (1, 0.9, 's', 'model_release', 'significant', 0.9, '1.0', 'mock', 'mock', 'completed')"
        )
        conn.execute("INSERT INTO article_deliveries (article_id, channel, score, status) VALUES (1, 'telegram', 0.9, 'sent')")

        # 2: Old but still in active queue ('ANALYZING') -> must be protected
        conn.execute(
            "INSERT INTO articles (id, title, link, source, published_at) VALUES (2, 'Old Active', 'https://r.test/2', 'OpenAI News', ?)",
            (old_date,),
        )
        conn.execute("INSERT INTO article_pipeline_state (article_id, stage) VALUES (2, 'ANALYZING')")

    res = prune_articles(db_path=db_file, archive_path=arch_file, days=30)
    assert res["archived"] == 1
    assert res["deleted"] == 1
    assert res["skipped_active"] == 1

    with db_session(db_file, readonly=True) as conn:
        assert verify_database_integrity(conn)["ok"] is True
        remaining = [r[0] for r in conn.execute("SELECT id FROM articles").fetchall()]
        assert remaining == [2]

    with db_session(arch_file, readonly=True) as arch:
        assert arch.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 1
        assert arch.execute("SELECT COUNT(*) FROM archived_analysis").fetchone()[0] == 1
        assert arch.execute("SELECT COUNT(*) FROM archived_deliveries").fetchone()[0] == 1


def test_atomic_concurrent_job_claiming_and_lease_recovery(tmp_path):
    db_file = str(tmp_path / "queue.db")
    init_db(db_file)

    with db_session(db_file) as conn:
        for i in range(1, 11):
            conn.execute(
                "INSERT INTO articles (id, title, link, source, published_at) VALUES (?, ?, ?, 'OpenAI News', '2026-12-10T00:00:00Z')",
                (i, f"Job {i}", f"https://q.test/{i}"),
            )
            assert enqueue_article(i, stage=STAGE_NEW, conn=conn) is True
            # Duplicate enqueue is idempotent
            assert enqueue_article(i, stage=STAGE_NEW, conn=conn) is False

    claimed_by_t1 = []
    claimed_by_t2 = []

    def _claim_all(worker_id, bucket):
        while True:
            job = claim_next_analysis_job(worker_id, db_path=db_file)
            if job is None:
                break
            bucket.append(job["id"])

    t1 = threading.Thread(target=_claim_all, args=("w1", claimed_by_t1))
    t2 = threading.Thread(target=_claim_all, args=("w2", claimed_by_t2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Zero double claims and all 10 claimed exactly once
    assert len(claimed_by_t1) + len(claimed_by_t2) == 10
    assert set(claimed_by_t1).isdisjoint(set(claimed_by_t2))
    assert set(claimed_by_t1) | set(claimed_by_t2) == set(range(1, 11))

    # Simulate worker crash: expire lease on job 1 and recover
    with db_session(db_file) as conn:
        conn.execute(
            "UPDATE article_pipeline_state SET lease_expires_at = '2020-01-01 00:00:00' WHERE article_id = 1"
        )
    recovered = recover_expired_leases(db_path=db_file)
    assert recovered == 1

    reclaimed = claim_next_analysis_job("w3", db_path=db_file)
    assert reclaimed is not None and reclaimed["id"] == 1
    # Stale worker w1 cannot overwrite w3's active lease
    assert complete_analysis_job(1, worker_id="w1", db_path=db_file) is False
    assert fail_analysis_job(1, RuntimeError("stale"), worker_id="w1", db_path=db_file) is None
    # Active owner w3 succeeds
    assert complete_analysis_job(1, worker_id="w3", db_path=db_file) is True
    assert get_queue_stats(db_path=db_file)[STAGE_ANALYZED] == 1


def test_retry_backoff_and_permanent_failure_classification(tmp_path):
    db_file = str(tmp_path / "retry.db")
    init_db(db_file)

    with db_session(db_file) as conn:
        conn.execute("INSERT INTO articles (id, title, link, source) VALUES (1, 'Transient', 'https://t.test/1', 'OpenAI News')")
        conn.execute("INSERT INTO articles (id, title, link, source) VALUES (2, 'Permanent', 'https://t.test/2', 'OpenAI News')")
        enqueue_article(1, stage=STAGE_ANALYZING, conn=conn)
        enqueue_article(2, stage=STAGE_ANALYZING, conn=conn)

    from keeping_up_with_ai.llm.exceptions import LLMSchemaValidationError, LLMTimeoutError

    s1 = fail_analysis_job(1, LLMTimeoutError("timed out"), max_retries=2, db_path=db_file)
    assert s1 == STAGE_RETRY_WAIT

    s2 = fail_analysis_job(2, LLMSchemaValidationError("bad json"), max_retries=2, db_path=db_file)
    assert s2 == STAGE_FAILED


def test_slow_llm_does_not_block_ingestion_and_graceful_shutdown(tmp_path):
    db_file = str(tmp_path / "slow.db")
    init_db(db_file)

    class SlowMockProvider(MockLLMProvider):
        def analyze(self, request: AnalysisRequest):
            time.sleep(0.25)
            return super().analyze(request)

    with db_session(db_file) as conn:
        for i in range(1, 5):
            conn.execute(
                "INSERT INTO articles (id, title, link, source, summary) VALUES (?, ?, ?, 'OpenAI News', 'Long enough summary text for testing slow LLM worker without scraping.')",
                (i, f"Slow {i}", f"https://slow.test/{i}"),
            )
            enqueue_article(i, stage=STAGE_NEW, conn=conn)

    worker = AnalysisWorker(
        db_path=db_file,
        provider=SlowMockProvider(),
        enrich=False,
        poll_interval=0.2,
    )
    t_start = time.monotonic()
    worker.start()

    # Concurrent ingestion write succeeds immediately while worker is sleeping in LLM inference
    with db_session(db_file) as conn:
        conn.execute(
            "INSERT INTO articles (id, title, link, source) VALUES (99, 'Concurrent Ingest', 'https://slow.test/99', 'OpenAI News')"
        )
        enqueue_article(99, stage=STAGE_NEW, conn=conn)
    ingest_elapsed = time.monotonic() - t_start
    assert ingest_elapsed < 0.2

    worker.stop(timeout=5.0)
    assert worker._thread is not None and not worker._thread.is_alive()


def test_telegram_timeout_records_uncertain_and_does_not_retry(tmp_path):
    db_file = str(tmp_path / "tg_uncertain.db")
    init_db(db_file)

    with db_session(db_file) as conn:
        conn.execute(
            "INSERT INTO articles (id, title, link, source, published_at) VALUES (1, 'Uncertain', 'https://u.test/1', 'OpenAI News', '2026-12-10T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO article_analysis (article_id, relevance_score, summary, event_type, novelty, confidence, prompt_version, provider, model, status) VALUES (1, 0.95, 's', 'model_release', 'breakthrough', 0.95, '1.0', 'mock', 'mock', 'completed')"
        )
        enqueue_article(1, stage=STAGE_ANALYZED, conn=conn)

    cfg = TelegramConfig(bot_token="tok", chat_id="cid", min_score=0.0, enabled=True)
    with patch("keeping_up_with_ai.delivery.telegram.urllib.request.urlopen", side_effect=TimeoutError("read timed out")):
        res = send_notification_for_article(1, config=cfg, db_path=db_file)

    assert res["ok"] is False
    assert res["status"] == "uncertain"

    with db_session(db_file, readonly=True) as conn:
        stage = conn.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 1").fetchone()[0]
        dlv_status = conn.execute("SELECT status FROM article_deliveries WHERE article_id = 1").fetchone()[0]
        assert stage == STAGE_DELIVERY_UNCERTAIN
        assert dlv_status == "uncertain"

    # Subsequent call rejects DELIVERY_UNCERTAIN without re-sending
    res2 = send_notification_for_article(1, config=cfg, db_path=db_file)
    assert res2["status"] == "rejected"


def test_llm_provider_runtime_env_precedence(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b-custom")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11435")

    prov = get_llm_provider()
    assert prov.name == "ollama"
    assert prov.model == "qwen3:8b-custom"
    assert prov.base_url == "http://127.0.0.1:11435"
