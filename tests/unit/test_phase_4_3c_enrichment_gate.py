"""Regression tests for Phase 4.3c evidence sufficiency gate and transaction-safe enrichment."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.ingestion.enricher import (
    enrich_article_detached,
    extract_article_text_from_html,
    is_usable_content,
)
from keeping_up_with_ai.llm.provider import MockLLMProvider
from keeping_up_with_ai.pipeline.jobs import enqueue_article
from keeping_up_with_ai.pipeline.state import STAGE_INSUFFICIENT_CONTENT
from keeping_up_with_ai.pipeline.worker import AnalysisWorker
from keeping_up_with_ai.processing.evidence_gate import (
    classify_hn_post,
    evaluate_evidence_sufficiency,
    is_metadata_boilerplate,
)


def test_hn_metadata_boilerplate_rejected():
    hn_stub = (
        "Article URL: https://example.com/some-very-long-article-slug-that-makes-chars-over-100 "
        "Comments URL: https://news.ycombinator.com/item?id=12345678 "
        "Points: 142 # Comments: 38"
    )
    assert len(hn_stub) > 100
    assert is_metadata_boilerplate(hn_stub) is True
    assert is_usable_content(hn_stub) is False

    gate = evaluate_evidence_sufficiency(
        {"title": "Brazil's Nubank will provide an MCP server for AI agents", "summary": hn_stub, "source": "Hacker News AI", "link": "https://example.com/nubank"}
    )
    assert gate["sufficient"] is False
    assert gate["reason"] == "metadata_boilerplate_only"
    assert gate["hn_type"] == "external_link"


def test_hn_post_classification_and_toptext_extraction():
    assert classify_hn_post({"title": "Ask HN: Best local LLM setup?", "link": "https://news.ycombinator.com/item?id=1"}) == "ask_hn"
    assert classify_hn_post({"title": "Show HN: Fast SQLite vector search", "link": "https://example.com/repo"}) == "show_hn"
    assert classify_hn_post({"title": "Discussion thread", "link": "https://news.ycombinator.com/item?id=2"}) == "discussion_only"

    html = '<html><body><div class="toptext">We built a lightweight local AI news intelligence system running on SQLite and Qwen3 4B with zero recurring cloud inference costs.</div></body></html>'
    text = extract_article_text_from_html(html)
    assert text is not None
    assert "lightweight local AI news intelligence system" in text


def test_worker_defers_insufficient_evidence_without_llm_call(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    hn_stub = (
        "Article URL: https://example.com/ai-agents "
        "Comments URL: https://news.ycombinator.com/item?id=99999 "
        "Points: 55 # Comments: 12"
    )
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT INTO articles (id, title, summary, link, source) VALUES (1, 'Agent MCP Post', ?, 'https://example.com/ai-agents', 'Hacker News AI')",
            (hn_stub,),
        )
        enqueue_article(1, conn=conn)
        conn.commit()

    worker = AnalysisWorker(db_path=db_path, provider=MockLLMProvider(), enrich=False)
    res = worker.process_one()
    assert res is not None
    assert res["status"] == "deferred"
    assert res["stage"] == STAGE_INSUFFICIENT_CONTENT

    with db_session(db_path, readonly=True) as ro:
        assert ro.execute("SELECT COUNT(*) FROM articles WHERE id = 1").fetchone()[0] == 1
        assert ro.execute("SELECT COUNT(*) FROM article_analysis WHERE article_id = 1").fetchone()[0] == 0
        st = ro.execute("SELECT stage, error_type FROM article_pipeline_state WHERE article_id = 1").fetchone()
        assert st["stage"] == STAGE_INSUFFICIENT_CONTENT
        assert st["error_type"] == "InsufficientEvidence"


def test_enrich_article_detached_fetches_outside_write_lock(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    with db_session(db_path) as conn:
        conn.execute("INSERT INTO articles (id, title, summary, link, source) VALUES (1, 'Short', 'Too short', 'https://example.com/a', 'TechCrunch AI')")
        conn.commit()

    def _fake_fetch(url, **kwargs):
        # Verify another writer can acquire BEGIN IMMEDIATE while HTTP fetch is in progress!
        with db_session(db_path) as probe_conn:
            probe_conn.execute("BEGIN IMMEDIATE")
            probe_conn.rollback()
        return ("Substantive extracted article body with more than one hundred characters and plenty of real words for analysis.", None)

    with patch("keeping_up_with_ai.ingestion.enricher.fetch_webpage_content", side_effect=_fake_fetch):
        rec = enrich_article_detached(1, db_path=str(db_path))

    assert rec["enrichment_status"] == "enriched"
    assert "Substantive extracted article body" in rec["content"]

    with patch("keeping_up_with_ai.ingestion.enricher.fetch_webpage_content", return_value=(None, "HTTP timeout")):
        rec_fail = enrich_article_detached(1, db_path=str(db_path), force=True)
    assert rec_fail["enrichment_status"] == "failed"
    assert rec_fail["enrichment_error"] == "HTTP timeout"
