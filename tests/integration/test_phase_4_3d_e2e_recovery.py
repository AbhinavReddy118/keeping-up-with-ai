"""End-to-end recovery & observability integration tests (Phase 4.3d)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.delivery.telegram import deliver_event_digest
from keeping_up_with_ai.embeddings.provider import MockEmbeddingProvider
from keeping_up_with_ai.embeddings.service import EmbeddingService
from keeping_up_with_ai.events.clustering import IncrementalEventClusterer
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.jobs import enqueue_article, recover_expired_leases
from keeping_up_with_ai.pipeline.observability import collect_runtime_metrics
from keeping_up_with_ai.pipeline.state import STAGE_ANALYZED, STAGE_ANALYZING, STAGE_INSUFFICIENT_CONTENT
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.web.app import create_app


def test_e2e_pipeline_recovery_evidence_gate_dashboard_and_observability(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "e2e.db"
    init_db(db_path)
    monkeypatch.setenv("NEWS_DIGEST_DB_PATH", str(db_path))
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    monkeypatch.setenv("TELEGRAM_DELIVERY_MODE", "disabled")

    fixtures = json.loads(
        Path("evaluation/phase_4_3/datasets/golden_fixtures.json").read_text(encoding="utf-8")
    )["articles"]

    with db_session(db_path) as conn:
        for idx, art in enumerate(fixtures, start=1):
            conn.execute(
                "INSERT INTO articles (id, title, summary, link, source, published_at) VALUES (?, ?, ?, ?, ?, ?)",
                (idx, art["title"], art["summary"], f"https://example.com/{art['id']}", art["source"], art["published_at"]),
            )
            enqueue_article(idx, conn=conn)
        conn.commit()

    # 1. Embed & cluster golden fixtures
    emb_svc = EmbeddingService(provider=MockEmbeddingProvider(), db_path=db_path)
    clusterer = IncrementalEventClusterer(embedding_service=emb_svc, db_path=db_path)
    with db_session(db_path, readonly=True) as ro:
        rows = [dict(r) for r in ro.execute("SELECT * FROM articles ORDER BY id").fetchall()]
    for r in rows:
        clusterer.assign_article(r)

    # 2. Simulate Ollama outage -> worker skips claiming without burning retries
    outage_provider = MockLLMProvider(simulate_error="unavailable")
    outage_provider.simulate_readiness_unready = True
    outage_worker = AnalysisWorker(db_path=db_path, provider=outage_provider, enrich=False)
    assert outage_worker.process_one() is None

    # 3. Simulate crash midway through job (expired lease) -> recovered cleanly
    with db_session(db_path) as conn:
        conn.execute(
            "UPDATE article_pipeline_state SET stage = ?, claimed_by = 'dead-w', lease_expires_at = '2020-01-01 00:00:00' WHERE article_id = 1",
            (STAGE_ANALYZING,),
        )
        conn.commit()
    assert recover_expired_leases(db_path=db_path) == 1

    # 4. Recover Ollama -> process all 5 golden articles (4 analyzed, 1 deferred to INSUFFICIENT_CONTENT)
    worker = AnalysisWorker(db_path=db_path, provider=MockLLMProvider(), enrich=False)
    batch = worker.run_batch(limit=10)
    assert batch["attempted"] == 5

    with db_session(db_path, readonly=True) as ro:
        analyzed_cnt = ro.execute(
            "SELECT COUNT(*) FROM article_pipeline_state WHERE stage = ?", (STAGE_ANALYZED,)
        ).fetchone()[0]
        deferred_cnt = ro.execute(
            "SELECT COUNT(*) FROM article_pipeline_state WHERE stage = ?", (STAGE_INSUFFICIENT_CONTENT,)
        ).fetchone()[0]
        assert analyzed_cnt == 4
        assert deferred_cnt == 1

    # 5. Dashboard responds 200 & digest respects disabled mode
    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200

    digest = deliver_event_digest(db_path=db_path)
    assert digest["status"] in ("disabled", "skipped", "empty")

    # 6. Observability metrics reconcile 100%
    metrics = collect_runtime_metrics(db_path=db_path)
    assert metrics["articles"]["total"] == 5
    assert metrics["articles"]["insufficient_content"] == 1
    assert metrics["events"]["event_count"] >= 3
