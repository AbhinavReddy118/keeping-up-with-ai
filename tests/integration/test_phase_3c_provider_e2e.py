"""Integration tests for Phase 3C RoutedLLMProvider, fallback, caching, worker, and retention."""

from __future__ import annotations

from keeping_up_with_ai.database.connection import db_session, init_db
from keeping_up_with_ai.database.migrations import _applied_versions, apply_migrations
from keeping_up_with_ai.database.retention import prune_articles
from keeping_up_with_ai.llm.exceptions import LLMDailyQuotaExceededError, LLMProviderUnavailableError
from keeping_up_with_ai.llm.models import AnalysisRequest, AnalysisResult
from keeping_up_with_ai.llm.provider import LLMProvider, MockLLMProvider
from keeping_up_with_ai.llm.registry import ProviderConfig, ProviderRegistry, QuotaPolicy
from keeping_up_with_ai.llm.routed_provider import RoutedLLMProvider, get_observability_snapshot
from keeping_up_with_ai.pipeline.engine import persist_normalized_articles
from keeping_up_with_ai.pipeline.state import STAGE_ANALYZED, STAGE_RETRY_WAIT
from keeping_up_with_ai.pipeline.worker import AnalysisWorker


class _FailingAdapter(LLMProvider):
    def __init__(self, pid: str, exc: Exception):
        self._pid = pid
        self._exc = exc

    @property
    def name(self) -> str:
        return self._pid

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        raise self._exc


def _test_registry() -> ProviderRegistry:
    return ProviderRegistry(
        [
            ProviderConfig(
                provider_id="groq",
                adapter_type="openai_compatible",
                enabled=True,
                endpoint="https://api.groq.com/openai/v1",
                model_id="openai/gpt-oss-120b",
                priority=10,
                free_tier_verified=True,
                zero_cost_only=True,
                credential_env_var="GROQ_API_KEY",
                quota_policy=QuotaPolicy(rpm=10, rpd=100),
            ),
            ProviderConfig(
                provider_id="ollama",
                adapter_type="ollama",
                enabled=True,
                endpoint="http://localhost:11434",
                model_id="qwen3:4b",
                priority=90,
                free_tier_verified=True,
                zero_cost_only=True,
                privacy_policy="local_only",
            ),
        ]
    )


def test_routed_fallback_caching_and_secret_redaction(tmp_path, monkeypatch):
    db_file = tmp_path / "p3c_e2e.db"
    init_db(db_file)
    with db_session(db_file) as conn:
        assert 6 in _applied_versions(conn)
        assert apply_migrations(conn, db_path=db_file) == []

    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_token_999")
    persist_normalized_articles(
        [
            {
                "title": "OpenAI introduces Frontier-Z model",
                "link": "https://example.com/fz",
                "summary": "Frontier-Z improves tool calling and reasoning.",
                "source": "OpenAI News",
                "published_at": "2026-12-14T10:00:00Z",
                "canonical_url": "https://example.com/fz",
                "content_fingerprint": "fp_fz",
                "title_fingerprint": "tfp_fz",
            }
        ],
        db_path=db_file,
    )

    routed = RoutedLLMProvider(
        _test_registry(),
        db_path=db_file,
        adapters={
            "groq": _FailingAdapter("groq", LLMProviderUnavailableError("Err with key gsk_super_secret_token_999")),
            "ollama": MockLLMProvider(),
        },
    )

    worker = AnalysisWorker(db_path=db_file, provider=routed, enrich=False, max_retries=2)
    res = worker.process_one()
    assert res["status"] == "completed"
    assert res["stage"] == STAGE_ANALYZED

    # Secret must be redacted in inference_attempts and provider_health
    with db_session(db_file, readonly=True) as conn:
        attempts = [dict(r) for r in conn.execute("SELECT * FROM inference_attempts").fetchall()]
        assert len(attempts) == 2
        assert all("gsk_super_secret_token_999" not in (a["error_message"] or "") for a in attempts)
        health = dict(conn.execute("SELECT * FROM provider_health WHERE provider_id = 'groq'").fetchone())
        assert "gsk_super_secret_token_999" not in (health["last_error_message"] or "")

    # Second identical call hits inference_cache without calling adapter again
    cached_res = routed.analyze(
        AnalysisRequest(
            title="OpenAI introduces Frontier-Z model",
            link="https://example.com/fz",
            source="OpenAI News",
            summary="Frontier-Z improves tool calling and reasoning.",
            published_at="2026-12-14T10:00:00Z",
            article_id=1,
        )
    )
    assert cached_res.summary
    snap = get_observability_snapshot(db_path=db_file)
    assert snap["cache_entries"] == 1

    # Retention cleans inference_cache and inference_attempts cleanly
    with db_session(db_file) as conn:
        conn.execute("UPDATE articles SET published_at = '2020-01-01T00:00:00Z'")
    pruned = prune_articles(db_path=db_file, archive_path=tmp_path / "arch.db", days=30)
    assert pruned["deleted"] == 1
    with db_session(db_file, readonly=True) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_all_providers_unavailable_defers_job_safely(tmp_path, monkeypatch):
    db_file = tmp_path / "p3c_fail.db"
    init_db(db_file)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    persist_normalized_articles(
        [
            {
                "title": "Anthropic AI safety benchmark",
                "link": "https://example.com/safety",
                "summary": "Benchmarking prompt injection resistance.",
                "source": "Anthropic News",
                "published_at": "2026-12-14T10:00:00Z",
                "canonical_url": "https://example.com/safety",
                "content_fingerprint": "fp_safety",
                "title_fingerprint": "tfp_safety",
            }
        ],
        db_path=db_file,
    )

    routed = RoutedLLMProvider(
        _test_registry(),
        db_path=db_file,
        adapters={
            "groq": _FailingAdapter("groq", LLMDailyQuotaExceededError("daily limit")),
            "ollama": _FailingAdapter("ollama", LLMProviderUnavailableError("daemon offline")),
        },
    )
    worker = AnalysisWorker(db_path=db_file, provider=routed, enrich=False, max_retries=2)
    res = worker.process_one()
    assert res["status"] == "failed"
    assert res["stage"] == STAGE_RETRY_WAIT
