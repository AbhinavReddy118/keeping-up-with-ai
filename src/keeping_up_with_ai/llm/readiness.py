"""
Provider readiness checker with lightweight probing, caching, and circuit-breaker
integration (Phase 4.3b).

Avoids claiming expensive inference jobs or burning article retry budgets when
the local Ollama daemon is down or missing the configured model.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from keeping_up_with_ai.llm.circuit_breaker import CircuitBreakerManager

logger = logging.getLogger(__name__)


def _ollama_model_matches(installed_names: list[str], target_model: str) -> bool:
    target = (target_model or "").strip().lower()
    if not target:
        return False
    for name in installed_names:
        cand = name.strip().lower()
        if cand == target or cand == f"{target}:latest" or cand.split(":")[0] == target and ":" not in target:
            return True
    return False


class ProviderReadinessChecker:
    """Checks and caches provider readiness without performing heavy LLM generation."""

    def __init__(
        self,
        *,
        db_path: str | None = None,
        cache_ttl_healthy: float = 15.0,
        cache_ttl_unhealthy: float = 10.0,
        probe_timeout: float = 2.0,
        circuit_breaker: Optional[CircuitBreakerManager] = None,
    ):
        self.db_path = db_path
        self.cache_ttl_healthy = max(0.0, float(cache_ttl_healthy))
        self.cache_ttl_unhealthy = max(0.0, float(cache_ttl_unhealthy))
        self.probe_timeout = max(0.5, float(probe_timeout))
        self.circuit_breaker = circuit_breaker or (
            CircuitBreakerManager(db_path=db_path) if db_path is not None else None
        )
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def invalidate(self, provider_id: Optional[str] = None) -> None:
        if provider_id is None:
            self._cache.clear()
        else:
            self._cache.pop(provider_id, None)

    def check(self, provider: Any, *, force: bool = False) -> dict[str, Any]:
        """Return readiness status dict `{ready, status, provider, model, reason}`."""
        if provider is None:
            return {"ready": True, "status": "unknown", "provider": "none", "model": "", "reason": "no_provider_object"}

        pname = str(getattr(provider, "name", "unknown"))
        model = str(getattr(provider, "model", ""))
        cache_key = f"{pname}:{model}"

        if not force and cache_key in self._cache:
            ts, cached = self._cache[cache_key]
            ttl = self.cache_ttl_healthy if cached["ready"] else self.cache_ttl_unhealthy
            if (time.monotonic() - ts) < ttl:
                return dict(cached)

        if self.circuit_breaker is not None:
            can_try, cb_state = self.circuit_breaker.can_attempt(pname)
            if not can_try:
                res = {
                    "ready": False,
                    "status": "circuit_open",
                    "provider": pname,
                    "model": model,
                    "reason": f"Circuit breaker {cb_state} for {pname}",
                }
                self._cache[cache_key] = (time.monotonic(), res)
                return dict(res)

        res = self._probe_provider(provider, pname, model)
        self._cache[cache_key] = (time.monotonic(), res)

        if self.circuit_breaker is not None:
            if res["ready"]:
                self.circuit_breaker.record_success(pname)
            else:
                self.circuit_breaker.record_failure(
                    pname,
                    error_type=res["status"],
                    error_message=res["reason"],
                )
        return dict(res)

    def _probe_provider(self, provider: Any, pname: str, model: str) -> dict[str, Any]:
        # Mock provider returns ready unless explicitly configured for readiness-check testing
        if pname == "mock":
            if getattr(provider, "simulate_readiness_unready", False):
                return {
                    "ready": False,
                    "status": "provider_unavailable",
                    "provider": pname,
                    "model": model,
                    "reason": "Mock readiness simulated unready",
                }
            return {"ready": True, "status": "ready", "provider": pname, "model": model, "reason": "mock_ready"}

        # Ollama HTTP /api/tags lightweight probe
        base_url = getattr(provider, "base_url", None)
        if pname == "ollama" and base_url:
            url = f"{str(base_url).rstrip('/')}/api/tags"
            req = urllib.request.Request(url, headers={"User-Agent": "AI-News-Digest/2.0"}, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.probe_timeout) as resp:
                    if resp.status != 200:
                        return {
                            "ready": False,
                            "status": "provider_unavailable",
                            "provider": pname,
                            "model": model,
                            "reason": f"Ollama /api/tags returned HTTP {resp.status}",
                        }
                    data = json.loads(resp.read().decode("utf-8"))
                    installed = [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict)]
                    if model and not _ollama_model_matches(installed, model):
                        return {
                            "ready": False,
                            "status": "model_unavailable",
                            "provider": pname,
                            "model": model,
                            "reason": f"Configured model '{model}' not installed in Ollama ({len(installed)} models found)",
                        }
                    return {"ready": True, "status": "ready", "provider": pname, "model": model, "reason": "ollama_ready"}
            except urllib.error.URLError as exc:
                return {
                    "ready": False,
                    "status": "provider_unavailable",
                    "provider": pname,
                    "model": model,
                    "reason": f"Ollama unreachable at {url}: {exc.reason}",
                }
            except Exception as exc:
                return {
                    "ready": False,
                    "status": "provider_unavailable",
                    "provider": pname,
                    "model": model,
                    "reason": f"Ollama readiness probe error: {exc}",
                }

        return {"ready": True, "status": "ready", "provider": pname, "model": model, "reason": "assumed_ready"}
