# Actual Pipeline Architecture (Verified from Code)

This document traces the **actual implemented execution paths** in `src/keeping_up_with_ai/` rather than aspirational Phase 0 diagrams.

---

## 1. End-to-End Flow Diagram

```mermaid
flowchart TD
    A[RSS/Atom Feeds - 10 Enabled Sources] -->|ingestion/fetcher.py| B[Normalization & Retention Gate]
    B -->|published_at outside window| Q[(articles: status=stale_article)]
    B -->|within window| C[Exact Dedup: canonical_url + SHA-256]
    C -->|new or updated| D[(articles + article_pipeline_state: NEW)]
    D -->|processing/enrichment.py| E[Conditional Web Enrichment]
    E -->|EMBEDDING_PROVIDER + EVENT_CLUSTERING_ENABLED| F[BGE Embeddings & Incremental Clustering]
    F --> G[(events + event_articles + event_analysis_jobs)]
    D -->|RELEVANCE_SHADOW_MODE=true| H[Shadow Relevance Scoring]
    D -->|pipeline/worker.py| I[Article Analysis Worker - qwen3:4b]
    I -->|success| J[(article_analysis: completed -> ANALYZED / DELIVERY_DISABLED)]
    I -->|Ollama Errno 61| K[(article_pipeline_state: RETRY_WAIT)]
    G -->|EVENT_ANALYSIS_ENABLED=true| L[Event Analysis Worker]
    L --> M[(event_analysis: completed)]
    J --> N[ranking/scorer.py - Deterministic Ranking]
    N --> O[web/app.py - FastAPI + Jinja2 Dashboard]
    M --> O
    M -->|TELEGRAM_DELIVERY_MODE=digest| P[delivery/telegram.py - Consolidated Digest]
```

---

## 2. Traced Execution Paths (A–G)

### Path A: Continuous Monitor (`pipeline/monitor.py`)
- **Entry point:** `run_monitor()` / single-cycle `run_monitor_cycle()`.
- **Heartbeat:** Writes `monitor_heartbeat` (`id=1`, `pid`, `status`, `started_at`, `last_heartbeat`). Observed in `data/news_digest.db`: `pid=1641`, `status='stopped'`, `started_at='2026-12-15 05:45:12'`, `last_heartbeat='2026-12-15 15:42:05'`.
- **Cycle execution:** Polls enabled sources respecting per-source `next_poll_at` / backoff, delegates ingested items to `pipeline/engine.py`, runs bounded worker steps, and triggers digest evaluation when enabled.

### Path B: Batch Pipeline (`pipeline/orchestration.py`)
- **Entry point:** `run_pipeline()`.
- **Behavior:** Shares the same core stage engine (`pipeline/engine.py`) as the continuous monitor for normalization, deduplication, enrichment, shadow relevance, embedding, and clustering, ensuring continuous/batch parity.

### Path C: Article Analysis Worker (`pipeline/worker.py`)
- **Queue table:** `article_pipeline_state` / `analysis_jobs` with lease-based claiming (`lease_expires_at`), lease renewal, and stale-worker fencing.
- **LLM routing:** Controlled by `LLM_PROVIDER=ollama`, `LLM_MODEL=qwen3:4b`, `LLM_BASE_URL=http://localhost:11434`.
- **Failure handling:** On `LLMProviderUnavailableError` (e.g., Ollama daemon down `[Errno 61]`), transitions state to `RETRY_WAIT` rather than crashing the monitor.

### Path D: Event Analysis Worker (`events/analysis.py` + `pipeline/worker.py`)
- **Feature flags:** `EVENT_CLUSTERING_ENABLED=true`, `EVENT_ANALYSIS_ENABLED=true`.
- **Evidence fingerprinting:** Computes `evidence_fingerprint` from member articles so unchanged events reuse cached `event_analysis` (`0` re-analyses on restart in controlled E2E trace).

### Path E: Dashboard Queries (`web/app.py` + `web/queries.py`)
- **Stack:** FastAPI + Jinja2 templates reading SQLite via centralized WAL-enabled connections.
- **Views:** Event-centric feed, event detail pages (distinguishing source evidence from generated analysis), article views, and user preferences (`UserPreferences`).

### Path F: Article-Level Delivery (`delivery/telegram.py`)
- **Feature flags:** Controlled by `TELEGRAM_ENABLED` and `TELEGRAM_DELIVERY_MODE`.
- **Current `.env` state:** `TELEGRAM_ENABLED=false`, `TELEGRAM_DELIVERY_MODE=disabled` — completed articles transition to `DELIVERY_DISABLED` (`48` rows in DB).
- **Regression note (`AUDIT-02`):** Integration tests that expect article-level delivery (`test_continuous_monitor.py`) must explicitly set `TELEGRAM_DELIVERY_MODE="article"` in test fixtures so they do not inherit `.env`'s `disabled` mode.

### Path G: Event Digest Delivery (`delivery/telegram.py`)
- **Function:** `deliver_event_digest()`.
- **Behavior:** Checks `TELEGRAM_ENABLED`, `TELEGRAM_DELIVERY_MODE`, and `UserPreferences.digest_enabled`. In our controlled E2E trace with current `.env`, it cleanly returned `digest_status="disabled"` without attempting network I/O.
