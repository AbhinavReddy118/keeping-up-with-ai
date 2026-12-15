# Phase 4.1 Integration Plan: Event Intelligence Automation

## 1. Diagnosed Gaps Closed
1. `analyze_pending_events()` was unreferenced by `engine.py`, `monitor.py`, and `orchestration.py`.
2. `deliver_event_digest()` was unreferenced by `monitor.py` and `orchestration.py`.
3. Event analyses were not automatically invalidated when supporting articles joined, updated, enriched, or were pruned.
4. `TELEGRAM_DELIVERY_MODE` did not exist to guarantee mutual exclusion between article-level and consolidated event-digest notifications.

## 2. Integrated Execution Flow
```
Source Polling (`ContinuousMonitor.step` / `run_full_pipeline`)
  -> Normalization -> Deduplication -> Persistence
  -> `cluster_unassigned_articles()` (`EVENT_CLUSTERING_ENABLED`)
  -> `enqueue_pending_events()` (pure SQLite, non-blocking)
  -> Background `AnalysisWorker._loop()` (`EVENT_ANALYSIS_ENABLED`):
       `claim_next_event_job()` -> `renew_event_lease()` -> `analyze_event()` -> `COMPLETED` (or `RETRY_WAIT` / `STALE`)
  -> `deliver_configured_notifications()` (`TELEGRAM_DELIVERY_MODE`: `disabled` | `article` | `event_digest`)
```
