"""
Phase 2 Intelligent Ingestion & Persistent Deduplication test suite.
"""

from __future__ import annotations

import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import backfill_article_fingerprints
from keeping_up_with_ai.ingestion.enricher import fetch_webpage_content, validate_safe_external_url
from keeping_up_with_ai.ingestion.normalizer import normalize_article
from keeping_up_with_ai.ingestion.rss_reader import FeedPermanentError, FeedRateLimitError, fetch_rss_feed_conditional
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles
from keeping_up_with_ai.pipeline.monitor import ContinuousMonitor
from keeping_up_with_ai.processing.arxiv_selector import extract_arxiv_id_and_version
from keeping_up_with_ai.processing.canonicalization import canonicalize_url, is_valid_http_url
from keeping_up_with_ai.processing.deduplication import find_near_duplicate
from keeping_up_with_ai.processing.fingerprinting import compute_content_fingerprint
from keeping_up_with_ai.processing.quality_filter import evaluate_article_quality


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("https://OpenAI.com:443/news/gpt-5/?utm_source=hn&fbclid=123#comments", "https://openai.com/news/gpt-5"),
        ("http://example.com:80/post/?b=2&a=1&gclid=xyz", "http://example.com/post?a=1&b=2"),
        ("https://news.ycombinator.com/item?id=12345", "https://news.ycombinator.com/item?id=12345"),
        ("https://example.com/app#!/articles/42", "https://example.com/app#!/articles/42"),
        ("https://example.com/", "https://example.com/"),
        ("http://blog.example.com/path", "http://blog.example.com/path"),
    ],
)
def test_url_canonicalization_and_idempotency(raw, expected):
    c1 = canonicalize_url(raw)
    assert c1 == expected
    assert canonicalize_url(c1) == c1
    assert is_valid_http_url(c1) is True


def test_url_canonicalization_rejects_invalid_and_preserves_scheme():
    assert canonicalize_url("http://example.com/a") != canonicalize_url("https://example.com/a")
    assert is_valid_http_url("javascript:alert(1)") is False
    assert is_valid_http_url("ftp://example.com/file") is False
    assert is_valid_http_url("") is False


def test_empty_content_fingerprint_protection():
    # Empty or trivial summary must not produce a content fingerprint
    assert compute_content_fingerprint("Same Title", None) == ""
    assert compute_content_fingerprint("Same Title", "Read more") == ""
    fp1 = compute_content_fingerprint(
        "Same Title",
        "Substantive engineering article explaining quantized inference kernels and KV-cache optimization.",
    )
    assert len(fp1) == 64


def test_persistent_exact_dedup_across_runs_and_updated_content(tmp_path):
    db_file = str(tmp_path / "dedup.db")
    init_db(db_file)

    art1 = normalize_article(
        {
            "guid": "entry-1",
            "title": "OpenAI Launches Reasoning Model",
            "link": "https://openai.com/news/reasoning-model/",
            "summary": "OpenAI announced a new reasoning model with major coding and math improvements.",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        "OpenAI News",
    )
    assert persist_normalized_articles([art1], db_path=db_file) == 1

    # Second run (simulating restart) with tracking params -> suppressed, no duplicate job
    art2 = normalize_article(
        {
            "guid": "entry-1",
            "title": "OpenAI Launches Reasoning Model",
            "link": "https://openai.com/news/reasoning-model?utm_source=rss&ref=hn#top",
            "summary": "OpenAI announced a new reasoning model with major coding and math improvements.",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        "Hacker News AI",
    )
    assert persist_normalized_articles([art2], db_path=db_file) == 0

    # Updated article content at same canonical URL -> updates existing row without duplicating
    art_updated = normalize_article(
        {
            "guid": "entry-1",
            "title": "OpenAI Launches Reasoning Model",
            "link": "https://openai.com/news/reasoning-model",
            "summary": "Updated post: OpenAI expanded API availability and added full benchmark tables for developers.",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        "OpenAI News",
    )
    assert persist_normalized_articles([art_updated], db_path=db_file) == 0

    with db_session(db_file, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM article_pipeline_state").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM duplicate_relations WHERE suppressed = 1").fetchone()[0] == 1
        summary = conn.execute("SELECT summary FROM articles WHERE id = 1").fetchone()[0]
        assert "Updated post" in summary


def test_near_duplicate_shadow_preserves_independent_reporting(tmp_path):
    db_file = str(tmp_path / "near.db")
    init_db(db_file)

    a1 = normalize_article(
        {
            "title": "Google DeepMind Introduces Gemini 3 Pro for Multimodal Coding",
            "link": "https://deepmind.google/blog/gemini-3-pro",
            "summary": "Official release post from Google DeepMind detailing Gemini 3 Pro architecture and safety.",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        "Google DeepMind Blog",
    )
    a2 = normalize_article(
        {
            "title": "Google DeepMind Introduces Gemini 3 Pro for Multimodal Coding!",
            "link": "https://techcrunch.com/2026/gemini-3-pro",
            "summary": "TechCrunch coverage of Google DeepMind's Gemini 3 Pro announcement and developer pricing.",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        "TechCrunch AI",
    )
    assert persist_normalized_articles([a1, a2], db_path=db_file, near_dup_auto_suppress=False) == 2

    with db_session(db_file, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 2
        rels = conn.execute("SELECT match_type, suppressed FROM duplicate_relations").fetchall()
        assert len(rels) == 1
        assert rels[0]["match_type"] == "near_duplicate_shadow"
        assert rels[0]["suppressed"] == 0


def test_quality_filter_quarantine_and_missing_summary_allowed(tmp_path):
    db_file = str(tmp_path / "qual.db")
    init_db(db_file)

    now = datetime.now(timezone.utc)
    missing_sum = normalize_article(
        {
            "title": "Hugging Face Releases Open Weights",
            "link": "https://huggingface.co/blog/open-weights",
            "summary": "",
            "published_at": now.isoformat(),
        },
        "Hugging Face Blog",
    )
    future_art = {
        "title": "Future Timestamped Article",
        "link": "https://example.com/future",
        "summary": "Substantive summary text that happens to have a broken far-future clock.",
        "source": "OpenAI News",
        "published_at": (now + timedelta(days=10)).isoformat(),
    }
    assert evaluate_article_quality(missing_sum, now=now)["quality_status"] == "needs_enrichment"
    assert evaluate_article_quality(future_art, now=now)["quality_status"] == "quarantined"

    # Missing summary is enqueued for enrichment; quarantined is stored without analysis job
    assert persist_normalized_articles([missing_sum, future_art], db_path=db_file) == 2
    with db_session(db_file, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM article_pipeline_state").fetchone()[0] == 1


def test_ssrf_and_redirect_and_size_safeguards():
    for unsafe in (
        "http://localhost:11434/api/tags",
        "http://127.0.0.1:5000/status",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "file:///etc/passwd",
    ):
        ok, err = validate_safe_external_url(unsafe)
        assert ok is False
        text, fetch_err = fetch_webpage_content(unsafe)
        assert text is None and fetch_err is not None

    # Unsafe redirect blocked
    redir_resp = MagicMock()
    redir_resp.status_code = 302
    redir_resp.headers = {"location": "http://127.0.0.1:8080/internal"}
    with patch("keeping_up_with_ai.ingestion.enricher.validate_safe_external_url", side_effect=[(True, None), (False, "Blocked private IP")]):
        with patch("httpx.Client.get", return_value=redir_resp):
            txt, err = fetch_webpage_content("https://example.com/post")
            assert txt is None and "unsafe redirect" in err.lower()

    # Oversized response blocked
    big_resp = MagicMock()
    big_resp.status_code = 200
    big_resp.headers = {"content-type": "text/html"}
    big_resp.content = b"x" * (2 * 1024 * 1024 + 10)
    with patch("httpx.Client.get", return_value=big_resp):
        txt, err = fetch_webpage_content("https://example.com/huge")
        assert txt is None and "maximum size" in err.lower()


def test_http_429_retry_after_and_permanent_404_handling(tmp_path):
    db_file = str(tmp_path / "poll.db")
    monitor = ContinuousMonitor(db_path=db_file)

    err_429 = urllib.error.HTTPError(
        url="https://example.com/feed",
        code=429,
        msg="Too Many Requests",
        hdrs={"Retry-After": "120"},
        fp=None,
    )
    with patch("urllib.request.urlopen", side_effect=err_429):
        with pytest.raises(FeedRateLimitError) as exc_info:
            fetch_rss_feed_conditional("https://example.com/feed")
        assert exc_info.value.retry_after_seconds == 120

    with patch("keeping_up_with_ai.pipeline.monitor.fetch_rss_feed_conditional", side_effect=FeedPermanentError("HTTP 404")):
        src = {"source_name": "OpenAI News", "url": "https://openai.com/news/rss.xml", "poll_interval_seconds": 1200, "consecutive_failures": 0}
        assert monitor.poll_single_source(src) == 0
        with db_session(db_file, readonly=True) as conn:
            row = conn.execute("SELECT consecutive_failures, last_error FROM source_state WHERE source_name = 'OpenAI News'").fetchone()
            assert row["consecutive_failures"] == 1
            assert "HTTP 404" in row["last_error"]


def test_arxiv_id_version_and_backfill(tmp_path):
    assert extract_arxiv_id_and_version("https://arxiv.org/abs/2610.12345v2") == ("2610.12345", 2)
    assert extract_arxiv_id_and_version("https://arxiv.org/abs/2610.12345") == ("2610.12345", 1)

    db_file = str(tmp_path / "backfill.db")
    init_db(db_file)
    with db_session(db_file) as conn:
        conn.execute(
            "INSERT INTO articles (title, link, summary, source) VALUES ('Backfill Test', 'https://example.com/bf/?utm_source=x', 'A substantive summary with enough words to generate a SHA-256 fingerprint.', 'OpenAI News')"
        )
        updated = backfill_article_fingerprints(conn)
        assert updated == 1
        row = conn.execute("SELECT canonical_url, content_fingerprint FROM articles WHERE id = 1").fetchone()
        assert row["canonical_url"] == "https://example.com/bf"
        assert len(row["content_fingerprint"]) == 64


def test_phase_2_evaluation_dataset_metrics(tmp_path):
    dataset = json.loads(Path("evaluation/phase_2_ingestion_dataset.json").read_text())
    held_out = dataset["splits"]["held_out"]

    tp = fp = fn = tn = 0
    for idx, case in enumerate(held_out, start=1):
        db_file = str(tmp_path / f"eval_{idx}.db")
        init_db(db_file)
        base = normalize_article(case["base"], case["base"]["source"])
        cand = normalize_article(case["candidate"], case["candidate"]["source"])
        persist_normalized_articles([base], db_path=db_file)

        with db_session(db_file, readonly=True) as conn:
            from keeping_up_with_ai.processing.deduplication import find_existing_exact_duplicate
            ex = find_existing_exact_duplicate(
                conn,
                link=cand["link"],
                canonical_url=cand.get("canonical_url"),
                source=cand.get("source"),
                source_entry_id=cand.get("source_entry_id"),
                content_fp=cand.get("content_fingerprint"),
            )
            nd = None if ex else find_near_duplicate(conn, title=cand["title"], summary=cand.get("summary"), auto_suppress=True)
            pred_dup = bool(ex or nd)
            actual_dup = bool(case["expected_near_dup"])
            if pred_dup and actual_dup:
                tp += 1
            elif pred_dup and not actual_dup:
                fp += 1
            elif not pred_dup and actual_dup:
                fn += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    assert precision == 1.0
    assert recall == 1.0
