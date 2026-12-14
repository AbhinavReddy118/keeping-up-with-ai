# LLM Routing Design (Phase 3C)

## 1. Architecture
`RoutedLLMProvider` (`src/keeping_up_with_ai/llm/routed_provider.py`) implements the standard `LLMProvider` interface so `BatchProcessor` and `AnalysisWorker` integrate seamlessly without a competing framework:
```
AnalysisRequest
  -> LLMRouter (hard constraints: enabled -> zero_cost/verified -> credentials -> privacy -> capabilities -> circuit_breaker -> quota)
  -> InferenceCache (SHA-256 key: evidence + task + prompt_version + schema_version + provider + model)
  -> QuotaManager.reserve() (BEGIN IMMEDIATE atomic SQLite reservation)
  -> Adapter (OpenAICompatibleProvider for Groq/Gemini/OpenRouter, or OllamaProvider)
  -> QuotaManager.reconcile() + CircuitBreakerManager + inference_attempts log
```

## 2. Hard Constraints & Fallback
- **Zero-Cost Fail-Closed:** Under `LLM_ZERO_COST_ONLY=true`, cloud providers cannot be enabled unless `free_tier_verified=True`, and OpenRouter models must end with `:free`.
- **Privacy Enforcement:** `privacy_level="private"` requests are rejected by cloud providers (`PRIVACY_RESTRICTED`) and routed only to `ollama` (`local_only`).
- **Circuit Breakers:** `CLOSED` -> `OPEN` after `3` consecutive transient/outage failures (`cooldown=120s`) -> `HALF_OPEN` probe -> `CLOSED`. Daily quota exhaustion (`LLMDailyQuotaExceededError`) marks `provider_usage.exhausted=1` without tripping the circuit breaker.
- **No Silent Mock Fallback:** If all configured providers fail or exhaust quota, `RoutedLLMProvider` raises the error so `AnalysisWorker` schedules a persistent `RETRY_WAIT` job.
