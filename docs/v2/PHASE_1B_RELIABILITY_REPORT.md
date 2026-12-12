# Phase 1B: Pipeline Reliability & Unification Report

**Branch:** `develop/v2`
**Worktree:** `/Users/apple/Desktop/Projects/ai_news_digest_v2`
**V1 `main` Commit (Unchanged):** `ad6eccb9b0ae3685da7412ff15d3f7b274e3350e`

---

## 1. Executive Summary

Phase 1B unified the continuous monitor and batch CLI pipelines onto a shared processing engine, centralized SQLite connections with WAL + foreign-key enforcement + `busy_timeout`, added versioned schema migrations with orphan archival, fixed retention archival/cleanup, introduced a SQLite-backed persistent analysis queue with atomic lease claiming and a decoupled background worker thread, and hardened failure and Telegram delivery state semantics.

## 2. Unified Architecture & State Machine

```mermaid
flowchart LR
    Poll["ContinuousMonitor / Batch CLI"] --> Engine["pipeline/engine.py<br/>persist_normalized_articles() + promote_arxiv()"]
    Engine --> DB[("SQLite (WAL + FK ON + busy_timeout=5000)<br/>articles + article_pipeline_state")]
    DB -->|Atomic BEGIN IMMEDIATE claim| Worker["pipeline/worker.py (AnalysisWorker Thread)"]
    Worker --> Enrich["ingestion/enricher.py"]
    Enrich --> LLM["BatchProcessor + LLMProvider"]
    LLM --> DB
    DB --> Deliv["engine.deliver_pending_notifications()"]
    Deliv --> TG["delivery/telegram.py"]
    Maint["engine.run_retention_maintenance()"] --> Arch[("news_digest_archive.db")]
```

### Pipeline & Delivery State Transitions

```mermaid
stateDiagram-v2
    [*] --> STORED: arXiv / arxiv.org link
    [*] --> NEW: Non-arXiv article
    STORED --> NEW: Daily budget promotion
    NEW --> ANALYZING: Worker atomic claim (lease)
    ENRICHED --> ANALYZING: Worker atomic claim
    ANALYSIS_PENDING --> ANALYZING: Lease recovery / retry
    RETRY_WAIT --> ANALYZING: next_retry_at reached
    ANALYZING --> ANALYZED: LLM success
    ANALYZING --> RETRY_WAIT: Transient error (backoff)
    ANALYZING --> FAILED: Permanent error or max_retries
    ANALYZED --> NOTIFIED: Telegram ok=True
    ANALYZED --> DELIVERY_DISABLED: Telegram disabled
    ANALYZED --> DELIVERY_SKIPPED: Score < min_score
    ANALYZED --> DELIVERY_FAILED: HTTP/API error (retryable)
    ANALYZED --> DELIVERY_UNCERTAIN: Request timeout (no auto-retry)
```

## 3. Database Connection & Migration Strategy

- **Centralized Connection (`database/connection.py`):**
  - `get_connection()` sets `PRAGMA busy_timeout = 5000`, `PRAGMA foreign_keys = ON`, and `PRAGMA journal_mode = WAL` + `PRAGMA synchronous = NORMAL` for writable file DBs (skipping WAL on `:memory:` and `readonly=True` `?mode=ro` URI connections).
  - `db_session()` context manager guarantees commit on success, rollback on exception, and `conn.close()` in `finally`.
- **Versioned Migrations (`database/migrations.py`):**
  - Tracks applied versions in `schema_migrations`.
  - Automatically creates a `.pre_migration_v<N>.bak` SQLite backup via `Connection.backup()` before migrating existing non-empty files.
  - **Migration 001:** Adds `priority`, `next_retry_at`, `claimed_by`, `claimed_at`, `lease_expires_at`, `error_type` to `article_pipeline_state`, plus `error_message`, `updated_at` to `article_deliveries`.
  - **Migration 002:** Archives any orphaned child rows into `orphaned_records_audit` before deleting them from child tables, then runs `PRAGMA integrity_check` and `PRAGMA foreign_key_check`.

## 4. Retention & Archival Lifecycle

- `database/retention.py:prune_articles()` protects articles in active queue stages (`NEW`, `ENRICHED`, `ANALYSIS_PENDING`, `ANALYZING`, `RETRY_WAIT`).
- Archives full article columns plus `archived_analysis` and `archived_deliveries` into `news_digest_archive.db` and commits the archive **before** deleting from the main DB in FK-safe order (`arxiv_selection_log` → `article_deliveries` → `article_analysis` → `article_pipeline_state` → `articles`).

## 5. Persistent Analysis Queue & Worker Execution

- **Atomic Claiming (`pipeline/jobs.py`):** `claim_next_analysis_job()` uses `BEGIN IMMEDIATE` to select the highest-priority eligible job (`next_retry_at IS NULL OR next_retry_at <= CURRENT_TIMESTAMP`) and stamp `claimed_by` + `lease_expires_at` (`300s`).
- **Crash Recovery:** `recover_expired_leases()` resets `ANALYZING` rows with expired leases back to `ANALYSIS_PENDING`.
- **Decoupled Worker (`pipeline/worker.py`):** `ContinuousMonitor.run_continuous()` runs `AnalysisWorker` in a background daemon thread (`run_analysis=False` in the polling loop), so slow LLM inference never blocks RSS polling, and no SQLite write lock is held during HTTP/LLM calls.

## 6. Delivery Reliability & Limitations

- `NOTIFIED` is recorded **only** when `send_telegram_message()` returns `{"ok": true}`.
- `TimeoutError` raises `TelegramDeliveryUncertainError`, transitioning the article to `DELIVERY_UNCERTAIN` (`status = 'uncertain'`) so it is never auto-retried and never spams the user.
- **Limitation:** External Telegram API delivery cannot be strictly exactly-once if a network timeout occurs after Telegram accepts the message.

## 7. Future Multi-Provider LLM Routing Requirements

- `llm/provider.py:get_llm_provider()` now reads `os.getenv(...)` dynamically (fixing runtime override precedence) and never falls back to `MockLLMProvider` when a real provider is configured.
- `AnalysisResult` includes optional `usage` and `latency_ms` fields.
- Future Phase 3/4 multi-provider routing will add: priority-ordered free-tier provider list with Ollama fallback, per-provider daily quota tracking, circuit breakers on repeated 429/5xx, `ZERO_SPENDING` guardrails, and analysis caching.

## 8. Test & Performance Verification

- **Test Suite:** **269 passed, 0 failed, 0 skipped, 0 timed out in 9.56s** (261 existing + 8 new tests in `tests/integration/test_phase_1b_reliability.py`).
  - *Note on updated assertions:* Updated `test_delivery.py:448` (`NOTIFIED` → `DELIVERY_SKIPPED`) and `test_continuous_monitor.py` (`NOTIFIED` → `DELIVERY_DISABLED`, `ANALYZED` → `DELIVERY_FAILED`, `ANALYSIS_PENDING` → `RETRY_WAIT` / `FAILED`) to reflect explicit Phase 1B state semantics.
- **Mock Benchmark (temp SQLite WAL + `MockLLMProvider`, not real Ollama/N150 hardware):**
  - 200-article insert + enqueue: `0.0030s` (`66,193 art/s`)
  - 50 atomic claim + complete cycles: `0.0643s` (`1.29 ms/job`)
  - 50-article `AnalysisWorker.run_batch(50)`: `0.1197s` (`417.8 art/s`), `0` lock errors, `0.97 MB` peak traced memory.
