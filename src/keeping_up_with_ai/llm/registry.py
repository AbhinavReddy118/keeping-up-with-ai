"""
Structured LLM provider & model registry with fail-closed zero-cost enforcement
and credential redaction helpers.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional
from urllib.parse import urlparse

from keeping_up_with_ai.llm.exceptions import LLMConfigurationError


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask any known credential or Bearer token from logs and error messages."""
    if not text:
        return ""
    masked = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9\-\._~\+/]+=*", r"\1[REDACTED]", text)
    for sec in secrets:
        if sec and len(sec.strip()) >= 4:
            masked = masked.replace(sec.strip(), "[REDACTED]")
    return masked


@dataclass(frozen=True)
class QuotaPolicy:
    rpm: Optional[int] = None
    rpd: Optional[int] = None
    tpm: Optional[int] = None
    tpd: Optional[int] = None
    shared_across_models: bool = True
    reset_mode: str = "utc_day"  # "utc_day" | "pacific_day" | "none"


@dataclass(frozen=True)
class ProviderConfig:
    provider_id: str
    adapter_type: str  # "mock" | "ollama" | "openai_compatible"
    enabled: bool
    endpoint: str
    model_id: str
    priority: int
    capabilities: frozenset[str] = field(default_factory=lambda: frozenset({"json_output"}))
    context_window: int = 8192
    max_output_tokens: int = 1000
    free_tier_verified: bool = False
    zero_cost_only: bool = True
    quota_policy: QuotaPolicy = field(default_factory=QuotaPolicy)
    privacy_policy: str = "public_metadata_only"  # "local_only" | "public_metadata_only"
    credential_env_var: Optional[str] = None
    timeout_seconds: float = 30.0
    concurrency_limit: int = 1
    eligible: bool = True

    def validate(self) -> None:
        if not self.provider_id.strip():
            raise LLMConfigurationError("provider_id cannot be empty")
        if not self.model_id.strip():
            raise LLMConfigurationError(f"Provider '{self.provider_id}' requires a non-empty model_id")

        if self.adapter_type != "mock":
            parsed = urlparse(self.endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise LLMConfigurationError(f"Provider '{self.provider_id}' has invalid endpoint: {self.endpoint}")
            is_local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            if not is_local and parsed.scheme != "https":
                raise LLMConfigurationError(
                    f"Cloud provider '{self.provider_id}' must use HTTPS endpoint, got: {self.endpoint}"
                )

        # Fail-closed zero-cost enforcement
        if self.enabled and self.zero_cost_only and self.adapter_type not in {"mock", "ollama"}:
            if not self.free_tier_verified:
                raise LLMConfigurationError(
                    f"Cloud provider '{self.provider_id}' cannot be enabled with zero_cost_only=True "
                    "unless free_tier_verified=True."
                )
            if self.provider_id == "openrouter" and not self.model_id.endswith(":free"):
                raise LLMConfigurationError(
                    f"OpenRouter model '{self.model_id}' must end with ':free' when zero_cost_only=True."
                )

    def get_api_key(self) -> str:
        if not self.credential_env_var:
            return ""
        return os.getenv(self.credential_env_var, "").strip()

    def has_credentials(self) -> bool:
        if self.adapter_type in {"mock", "ollama"}:
            return True
        return bool(self.get_api_key())


class ProviderRegistry:
    """In-memory registry of validated LLM provider configurations."""

    def __init__(self, configs: Iterable[ProviderConfig] = ()):
        self._configs: dict[str, ProviderConfig] = {}
        for cfg in configs:
            cfg.validate()
            if cfg.provider_id in self._configs:
                raise LLMConfigurationError(f"Duplicate provider_id in registry: {cfg.provider_id}")
            self._configs[cfg.provider_id] = cfg

    def get(self, provider_id: str) -> Optional[ProviderConfig]:
        return self._configs.get(provider_id)

    def list_all(self) -> list[ProviderConfig]:
        return sorted(self._configs.values(), key=lambda c: (c.priority, c.provider_id))

    def list_enabled(self) -> list[ProviderConfig]:
        return [c for c in self.list_all() if c.enabled]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def build_default_provider_registry() -> ProviderRegistry:
    """
    Build the default V2 provider registry.
    Cloud providers default to disabled (`GROQ_ENABLED=false`, `GEMINI_ENABLED=false`,
    `OPENROUTER_ENABLED=false`) and enforce `zero_cost_only=True`.
    """
    zero_cost = _env_bool("LLM_ZERO_COST_ONLY", True)
    configs = [
        ProviderConfig(
            provider_id="groq",
            adapter_type="openai_compatible",
            enabled=_env_bool("GROQ_ENABLED", False),
            endpoint=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            model_id=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            priority=10,
            capabilities=frozenset({"json_output"}),
            context_window=32768,
            max_output_tokens=1000,
            free_tier_verified=True,
            zero_cost_only=zero_cost,
            quota_policy=QuotaPolicy(rpm=10, rpd=100, tpm=8000, tpd=200000, shared_across_models=True),
            privacy_policy="public_metadata_only",
            credential_env_var="GROQ_API_KEY",
            timeout_seconds=30.0,
            concurrency_limit=1,
        ),
        ProviderConfig(
            provider_id="gemini",
            adapter_type="openai_compatible",
            enabled=_env_bool("GEMINI_ENABLED", False),
            endpoint=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"),
            model_id=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            priority=20,
            capabilities=frozenset({"json_output"}),
            context_window=32768,
            max_output_tokens=1000,
            free_tier_verified=True,
            zero_cost_only=zero_cost,
            quota_policy=QuotaPolicy(rpm=10, rpd=250, tpm=250000, shared_across_models=False, reset_mode="pacific_day"),
            privacy_policy="public_metadata_only",
            credential_env_var="GEMINI_API_KEY",
            timeout_seconds=30.0,
            concurrency_limit=1,
        ),
        ProviderConfig(
            provider_id="openrouter",
            adapter_type="openai_compatible",
            enabled=_env_bool("OPENROUTER_ENABLED", False),
            endpoint=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            model_id=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
            priority=30,
            capabilities=frozenset({"json_output"}),
            context_window=16384,
            max_output_tokens=1000,
            free_tier_verified=True,
            zero_cost_only=zero_cost,
            quota_policy=QuotaPolicy(rpm=20, rpd=50, shared_across_models=True),
            privacy_policy="public_metadata_only",
            credential_env_var="OPENROUTER_API_KEY",
            timeout_seconds=30.0,
            concurrency_limit=1,
        ),
        ProviderConfig(
            provider_id="ollama",
            adapter_type="ollama",
            enabled=_env_bool("OLLAMA_ENABLED", os.getenv("LLM_PROVIDER", "mock").strip().lower() == "ollama"),
            endpoint=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model_id=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
            priority=90,
            capabilities=frozenset({"json_output"}),
            context_window=8192,
            max_output_tokens=1000,
            free_tier_verified=True,
            zero_cost_only=True,
            quota_policy=QuotaPolicy(),
            privacy_policy="local_only",
            credential_env_var=None,
            timeout_seconds=180.0,
            concurrency_limit=1,
        ),
    ]
    return ProviderRegistry(configs)
