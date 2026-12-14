"""
Routed multi-provider LLM facade implementing `LLMProvider` with:
- Persistent inference caching
- Deterministic priority routing + fail-closed zero-cost enforcement
- Atomic SQLite quota reservation & reconciliation
- Circuit-breaker health tracking & automatic fallback
- Sanitized attempt observability
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from keeping_up_with_ai.database.connection import db_session
from keeping_up_with_ai.llm.cache import InferenceCache, build_cache_key, build_evidence_fingerprint
from keeping_up_with_ai.llm.circuit_breaker import CircuitBreakerManager
from keeping_up_with_ai.llm.exceptions import (
    LLMConfigurationError,
    LLMDailyQuotaExceededError,
    LLMError,
    LLMPrivacyError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from keeping_up_with_ai.llm.models import AnalysisRequest, AnalysisResult
from keeping_up_with_ai.llm.prompts import ANALYSIS_SCHEMA_VERSION
from keeping_up_with_ai.llm.provider import LLMProvider, OllamaProvider, OpenAICompatibleProvider
from keeping_up_with_ai.llm.quota import QuotaManager
from keeping_up_with_ai.llm.registry import ProviderConfig, ProviderRegistry, redact_secrets
from keeping_up_with_ai.llm.router import LLMRouter

logger = logging.getLogger(__name__)


class RoutedLLMProvider(LLMProvider):
    """Multi-provider LLM facade with automatic zero-cost fallback and observability."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        db_path: str | Path | None = None,
        adapters: Optional[dict[str, LLMProvider]] = None,
        cache_enabled: bool = True,
    ):
        self.registry = registry
        self.db_path = db_path
        self.quota_manager = QuotaManager(db_path=db_path)
        self.circuit_breaker = CircuitBreakerManager(db_path=db_path)
        self.router = LLMRouter(registry, self.quota_manager, self.circuit_breaker)
        self.cache = InferenceCache(db_path=db_path) if cache_enabled else None
        self._adapters = dict(adapters or {})

    @property
    def name(self) -> str:
        return "routed"

    def _resolve_adapter(self, cfg: ProviderConfig) -> LLMProvider:
        if cfg.provider_id in self._adapters:
            return self._adapters[cfg.provider_id]
        if cfg.adapter_type == "ollama":
            return OllamaProvider(
                model=cfg.model_id,
                base_url=cfg.endpoint,
                timeout=cfg.timeout_seconds,
                provider_name=cfg.provider_id,
            )
        if cfg.adapter_type == "openai_compatible":
            return OpenAICompatibleProvider(
                api_key=cfg.get_api_key(),
                model=cfg.model_id,
                base_url=cfg.endpoint,
                timeout=cfg.timeout_seconds,
                provider_name=cfg.provider_id,
            )
        raise LLMConfigurationError(f"Unsupported adapter_type '{cfg.adapter_type}' for '{cfg.provider_id}'")

    def _record_attempt(
        self,
        *,
        article_id: Optional[int],
        provider_id: str,
        model_id: str,
        routing_reason: str,
        status: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        tokens_estimated: bool = False,
        latency_ms: Optional[float] = None,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO inference_attempts (
                    article_id, provider_id, model_id, routing_reason, status,
                    input_tokens, output_tokens, tokens_estimated, latency_ms,
                    error_type, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    article_id,
                    provider_id,
                    model_id,
                    routing_reason,
                    status,
                    input_tokens,
                    output_tokens,
                    1 if tokens_estimated else 0,
                    latency_ms,
                    error_type,
                    (error_message or "")[:300] or None,
                ),
            )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        ev_fp = build_evidence_fingerprint(
            title=request.title,
            source=request.source,
            published_at=request.published_at,
            summary=request.summary,
        )
        attempted: set[str] = set()
        last_error: Optional[Exception] = None
        est_tokens = max(300, (len(request.title or "") + len(request.summary or "")) // 3 + 250)

        while True:
            decision = self.router.select_provider(
                request,
                exclude_providers=attempted,
                estimated_tokens=est_tokens,
            )
            if decision.selected_config is None:
                break

            cfg = decision.selected_config
            attempted.add(cfg.provider_id)

            # Cache lookup per selected (provider_id, model_id, prompt_version, schema_version)
            cache_key = build_cache_key(
                evidence_fingerprint=ev_fp,
                task_id="article_analysis",
                prompt_version=request.prompt_version,
                schema_version=ANALYSIS_SCHEMA_VERSION,
                provider_id=cfg.provider_id,
                model_id=cfg.model_id,
            )
            if self.cache is not None:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    self._record_attempt(
                        article_id=request.article_id,
                        provider_id=cfg.provider_id,
                        model_id=cfg.model_id,
                        routing_reason="CACHE_HIT",
                        status="cache_hit",
                    )
                    return cached

            reservation = self.quota_manager.reserve(
                cfg.provider_id,
                cfg.model_id,
                cfg.quota_policy,
                estimated_tokens=est_tokens,
            )
            if reservation is None:
                continue

            try:
                adapter = self._resolve_adapter(cfg)
                req_for_provider = AnalysisRequest(
                    title=request.title,
                    link=request.link,
                    source=request.source,
                    summary=request.summary,
                    published_at=request.published_at,
                    article_id=request.article_id,
                    prompt_version=request.prompt_version,
                    model=cfg.model_id,
                    temperature=request.temperature,
                    max_tokens=min(request.max_tokens, cfg.max_output_tokens),
                    privacy_level=request.privacy_level,
                )
                result = adapter.analyze(req_for_provider)
                total_toks = (
                    (result.input_tokens or 0) + (result.output_tokens or 0)
                    if (result.input_tokens is not None or result.output_tokens is not None)
                    else None
                )
                self.quota_manager.reconcile(reservation, actual_tokens=total_toks, completed=True)
                self.circuit_breaker.record_success(cfg.provider_id, latency_ms=result.latency_ms)
                self._record_attempt(
                    article_id=request.article_id,
                    provider_id=cfg.provider_id,
                    model_id=cfg.model_id,
                    routing_reason=decision.reason_code,
                    status="completed",
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    tokens_estimated=result.tokens_estimated,
                    latency_ms=result.latency_ms,
                )
                if self.cache is not None:
                    self.cache.put(
                        cache_key=cache_key,
                        article_id=request.article_id,
                        evidence_fingerprint=ev_fp,
                        task_id="article_analysis",
                        prompt_version=request.prompt_version,
                        schema_version=ANALYSIS_SCHEMA_VERSION,
                        provider_id=cfg.provider_id,
                        model_id=cfg.model_id,
                        result=result,
                    )
                return result
            except LLMPrivacyError as exc:
                self.quota_manager.reconcile(reservation, actual_tokens=None, completed=False)
                last_error = exc
                continue
            except LLMDailyQuotaExceededError as exc:
                self.quota_manager.reconcile(reservation, actual_tokens=None, completed=False)
                self.quota_manager.mark_daily_exhausted(cfg.provider_id, cfg.model_id, cfg.quota_policy)
                safe_msg = redact_secrets(str(exc), [cfg.get_api_key()])
                self.circuit_breaker.record_failure(
                    cfg.provider_id,
                    error_type=type(exc).__name__,
                    error_message=safe_msg,
                    is_quota_exhaustion=True,
                )
                self._record_attempt(
                    article_id=request.article_id,
                    provider_id=cfg.provider_id,
                    model_id=cfg.model_id,
                    routing_reason=decision.reason_code,
                    status="daily_quota_exhausted",
                    error_type=type(exc).__name__,
                    error_message=safe_msg,
                )
                last_error = exc
                continue
            except Exception as exc:
                self.quota_manager.reconcile(reservation, actual_tokens=None, completed=False)
                safe_msg = redact_secrets(str(exc), [cfg.get_api_key()])
                is_rate = isinstance(exc, LLMRateLimitError)
                self.circuit_breaker.record_failure(
                    cfg.provider_id,
                    error_type=type(exc).__name__,
                    error_message=safe_msg,
                    is_quota_exhaustion=is_rate,
                )
                self._record_attempt(
                    article_id=request.article_id,
                    provider_id=cfg.provider_id,
                    model_id=cfg.model_id,
                    routing_reason=decision.reason_code,
                    status="failed",
                    error_type=type(exc).__name__,
                    error_message=safe_msg,
                )
                last_error = exc
                continue

        if last_error is not None:
            raise last_error
        raise LLMProviderUnavailableError("No eligible LLM providers available for routing.")


def get_observability_snapshot(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return sanitized inference, cache, quota, and circuit-breaker metrics."""
    with db_session(db_path, readonly=True) as conn:
        attempts = conn.execute(
            """
            SELECT provider_id, status, COUNT(*) as cnt,
                   COALESCE(SUM(input_tokens), 0) as in_toks,
                   COALESCE(SUM(output_tokens), 0) as out_toks,
                   ROUND(AVG(latency_ms), 2) as avg_latency_ms
            FROM inference_attempts
            GROUP BY provider_id, status
            """
        ).fetchall()
        health = conn.execute(
            "SELECT provider_id, circuit_state, consecutive_failures, last_error_type, avg_latency_ms FROM provider_health"
        ).fetchall()
        cache_cnt = conn.execute("SELECT COUNT(*) FROM inference_cache").fetchone()[0]
    return {
        "attempts": [dict(r) for r in attempts],
        "provider_health": [dict(r) for r in health],
        "cache_entries": int(cache_cnt),
    }
