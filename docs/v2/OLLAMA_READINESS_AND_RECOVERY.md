# Phase 4.3b — Ollama Readiness & Persistent Queue Recovery

---

## 1. Provider Failure Taxonomy & Root Cause

Inspection of `data/news_digest.db` (`60` historical `LLMProviderUnavailableError` failures) and `pipeline/jobs.py` showed that `fail_analysis_job()` previously incremented `analysis_attempts` on infrastructure outages (`[Errno 61] Connection refused`). After `max_retries = 2`, outages would permanently mark healthy articles as `STAGE_FAILED`.

---

## 2. Implemented Solution

1. **Lightweight Readiness Probe (`src/keeping_up_with_ai/llm/readiness.py`):**
   - `ProviderReadinessChecker.check()` queries `GET {base_url}/api/tags` (`timeout = 2.0s`, zero LLM token generation).
   - Verifies both daemon reachability and that the configured model (`qwen3:4b`) is installed (`model_unavailable` vs `provider_unavailable`).
   - Caches results (`15s` healthy / `10s` unhealthy) and integrates with `CircuitBreakerManager` (`provider_health` table).
   - `AnalysisWorker.process_one()` checks readiness **before** claiming a job so RSS polling continues unhindered while Ollama is down.
2. **Outage-Safe Retry Accounting (`pipeline/state.py` & `pipeline/jobs.py`):**
   - Added `STAGE_WAITING_PROVIDER = "WAITING_PROVIDER"` to `ACTIVE_QUEUE_STAGES`.
   - `fail_analysis_job()` detects `is_infrastructure_outage_error(exc)` and transitions to `WAITING_PROVIDER` with bounded backoff (`<= 300s`) **without incrementing `analysis_attempts`**.
   - Permanent content/schema errors (`LLMSchemaValidationError`, `LLMMalformedResponseError`) still consume `analysis_attempts` and terminate in `STAGE_FAILED`.
3. **Starvation Prevention (`claim_next_analysis_job`):**
   - Added SQL priority aging (`+1` priority per 12 hours waiting, capped at `+10`) so older `priority=0` articles never starve behind continuous `priority=1` arrivals.
