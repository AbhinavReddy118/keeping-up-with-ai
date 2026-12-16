"""Regression tests for Phase 4.3b Ollama readiness and queue reliability."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.llm.circuit_breaker import CircuitBreakerManager
from keeping_up_with_ai.llm.exceptions import LLMProviderUnavailableError, LLMSchemaValidationError
from keeping_up_with_ai.llm.provider import MockLLMProvider, OllamaProvider
from keeping_up_with_ai.llm.readiness import ProviderReadinessChecker
from keeping_up_with_ai.pipeline.jobs import claim_next_analysis_job, enqueue_article, fail_analysis_job
from keeping_up_with_ai.pipeline.state import STAGE_FAILED, STAGE_NEW, STAGE_RETRY_WAIT
from keeping_up_with_ai.pipeline.worker import AnalysisWorker


def test_ollama_readiness_probe_and_circuit_breaker(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    cb = CircuitBreakerManager(db_path=db_path, failure_threshold=2, cooldown_seconds=60)
    checker = ProviderReadinessChecker(
        db_path=str(db_path),
        cache_ttl_healthy=0.0,
        cache_ttl_unhealthy=0.0,
        circuit_breaker=cb,
    )
    provider = OllamaProvider(model="qwen3:4b", base_url="http://localhost:11434")

    # 1. Reachable + model installed
    class _OkResp(io.BytesIO):
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass

    with patch("urllib.request.urlopen", return_value=_OkResp(json.dumps({"models": [{"name": "qwen3:4b"}]}).encode())):
        r1 = checker.check(provider)
    assert r1["ready"] is True
    assert r1["status"] == "ready"

    # 2. Reachable + model missing
    with patch("urllib.request.urlopen", return_value=_OkResp(json.dumps({"models": [{"name": "llama3:8b"}]}).encode())):
        r2 = checker.check(provider)
    assert r2["ready"] is False
    assert r2["status"] == "model_unavailable"

    # 3. Unreachable -> 2nd failure opens circuit
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
        r3 = checker.check(provider)
    assert r3["ready"] is False
    assert r3["status"] == "provider_unavailable"

    r4 = checker.check(provider)
    assert r4["ready"] is False
    assert r4["status"] == "circuit_open"


def test_outage_does_not_exhaust_analysis_retry_budget(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute("INSERT INTO articles (id, title, link, source) VALUES (1, 'A1', 'https://ex.com/1', 'S1')")
        enqueue_article(1, conn=conn)
        conn.commit()

    # Simulate 5 consecutive Ollama outages; analysis_attempts must stay 0 and stage must stay WAITING_PROVIDER
    for _ in range(5):
        with db_session(db_path) as conn:
            conn.execute("UPDATE article_pipeline_state SET next_retry_at = NULL WHERE article_id = 1")
            conn.commit()
        job = claim_next_analysis_job("w1", db_path=db_path)
        assert job is not None
        stage = fail_analysis_job(
            1,
            LLMProviderUnavailableError("Connection refused"),
            worker_id="w1",
            max_retries=2,
            db_path=db_path,
        )
        assert stage == STAGE_RETRY_WAIT

    with db_session(db_path, readonly=True) as ro:
        row = ro.execute("SELECT stage, analysis_attempts FROM article_pipeline_state WHERE article_id = 1").fetchone()
        assert row["stage"] == STAGE_RETRY_WAIT
        assert row["analysis_attempts"] == 5

    # Now simulate schema error: DOES increment analysis_attempts and exhausts to FAILED
    with db_session(db_path) as conn:
        conn.execute("UPDATE article_pipeline_state SET next_retry_at = NULL WHERE article_id = 1")
        conn.commit()
    claim_next_analysis_job("w1", db_path=db_path)
    stage_schema = fail_analysis_job(
        1,
        LLMSchemaValidationError("Missing keys"),
        worker_id="w1",
        max_retries=0,
        db_path=db_path,
    )
    assert stage_schema == STAGE_FAILED


def test_priority_aging_prevents_starvation(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute("INSERT INTO articles (id, title, link, source, published_at) VALUES (1, 'Old', 'https://ex.com/1', 'S1', '2026-12-01T00:00:00Z')")
        conn.execute("INSERT INTO articles (id, title, link, source, published_at) VALUES (2, 'New', 'https://ex.com/2', 'S1', '2026-12-16T00:00:00Z')")
        enqueue_article(1, priority=0, conn=conn)
        enqueue_article(2, priority=1, conn=conn)
        # Age article 1 by 6 days -> +10 priority boost (10 > 1)
        conn.execute("UPDATE article_pipeline_state SET created_at = datetime('now', '-6 days') WHERE article_id = 1")
        conn.commit()

    claimed = claim_next_analysis_job("w1", db_path=db_path)
    assert claimed is not None
    assert claimed["id"] == 1


def test_worker_skips_claim_when_provider_unready_and_resumes(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute("INSERT INTO articles (id, title, summary, link, source) VALUES (1, 'AI Release', 'Detailed summary text here', 'https://ex.com/1', 'OpenAI News')")
        enqueue_article(1, conn=conn)
        conn.commit()

    bad_provider = MockLLMProvider(simulate_error="unavailable")
    bad_provider.simulate_readiness_unready = True
    worker = AnalysisWorker(db_path=db_path, provider=bad_provider, enrich=False)
    assert worker.process_one() is None

    with db_session(db_path, readonly=True) as ro:
        assert ro.execute("SELECT stage FROM article_pipeline_state WHERE article_id = 1").fetchone()["stage"] == STAGE_NEW

    # Recover provider -> worker processes cleanly
    good_provider = MockLLMProvider()
    worker2 = AnalysisWorker(db_path=db_path, provider=good_provider, enrich=False)
    res = worker2.process_one()
    assert res is not None
    assert res["status"] == "completed"
