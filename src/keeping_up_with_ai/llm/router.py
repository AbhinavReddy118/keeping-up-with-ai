"""
Deterministic, explainable LLM provider router with hard zero-cost, privacy,
capability, circuit-breaker, and quota constraints.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from keeping_up_with_ai.llm.circuit_breaker import CircuitBreakerManager
from keeping_up_with_ai.llm.models import AnalysisRequest
from keeping_up_with_ai.llm.quota import QuotaManager
from keeping_up_with_ai.llm.registry import ProviderConfig, ProviderRegistry


def compute_retry_delay_with_jitter(
    attempt: int,
    *,
    retry_after_seconds: Optional[float] = None,
    base_seconds: float = 2.0,
    max_seconds: float = 60.0,
) -> float:
    """Bounded exponential backoff with full jitter, honoring Retry-After if larger."""
    exp = min(max_seconds, base_seconds * (2 ** max(0, attempt)))
    jittered = random.uniform(0.5 * exp, exp)
    if retry_after_seconds is not None:
        return round(min(max_seconds, max(jittered, float(retry_after_seconds))), 2)
    return round(jittered, 2)


@dataclass(frozen=True)
class RoutingDecision:
    selected_config: Optional[ProviderConfig]
    reason_code: str
    skipped_reasons: dict[str, str]


class LLMRouter:
    """Selects eligible zero-cost providers in deterministic priority order."""

    def __init__(
        self,
        registry: ProviderRegistry,
        quota_manager: QuotaManager,
        circuit_breaker: CircuitBreakerManager,
    ):
        self.registry = registry
        self.quota_manager = quota_manager
        self.circuit_breaker = circuit_breaker

    def select_provider(
        self,
        request: AnalysisRequest,
        *,
        exclude_providers: set[str] | None = None,
        estimated_tokens: int = 800,
        required_capability: str = "json_output",
        now: Optional[datetime] = None,
    ) -> RoutingDecision:
        excluded = exclude_providers or set()
        skipped: dict[str, str] = {}

        for cfg in self.registry.list_all():
            pid = cfg.provider_id
            if pid in excluded:
                skipped[pid] = "ALREADY_ATTEMPTED"
                continue
            if not cfg.enabled:
                skipped[pid] = "PROVIDER_DISABLED"
                continue
            if not cfg.eligible or (cfg.zero_cost_only and not cfg.free_tier_verified):
                skipped[pid] = "PROVIDER_INELIGIBLE"
                continue
            if not cfg.has_credentials():
                skipped[pid] = "MODEL_UNAVAILABLE"
                continue
            if getattr(request, "privacy_level", "public") == "private" and cfg.privacy_policy != "local_only":
                skipped[pid] = "PRIVACY_RESTRICTED"
                continue
            if required_capability not in cfg.capabilities or estimated_tokens > cfg.context_window:
                skipped[pid] = "CAPABILITY_UNSUPPORTED"
                continue

            allowed, _state = self.circuit_breaker.can_attempt(pid, now=now)
            if not allowed:
                skipped[pid] = "CIRCUIT_OPEN"
                continue

            if not self.quota_manager.has_capacity(
                pid,
                cfg.model_id,
                cfg.quota_policy,
                estimated_tokens=estimated_tokens,
                now=now,
            ):
                skipped[pid] = "QUOTA_EXHAUSTED"
                continue

            reason = "LOCAL_FALLBACK" if cfg.adapter_type == "ollama" and skipped else "SELECTED_ELIGIBLE"
            return RoutingDecision(selected_config=cfg, reason_code=reason, skipped_reasons=skipped)

        return RoutingDecision(selected_config=None, reason_code="ALL_PROVIDERS_UNAVAILABLE", skipped_reasons=skipped)
