# Event Processing Lifecycle & Reliability

## 1. Persistent Job States (`event_analysis.stage`)
Migration `008_event_analysis_jobs` extends `event_analysis` with persistent queue columns:
- `PENDING`: Newly clustered event awaiting analysis.
- `ANALYZING`: Atomically claimed via `BEGIN IMMEDIATE` by `worker_id` with `lease_expires_at`.
- `COMPLETED`: Validated `AnalysisResult` persisted matching `evidence_fingerprint`.
- `STALE`: Supporting evidence changed (`new article`, `content update`, `enrichment`, or `retention prune`); preserves safety by marking old interpretation stale in the dashboard while re-queueing.
- `RETRY_WAIT`: Transient failure with `next_retry_at` exponential backoff.
- `FAILED`: Exhausted retries or permanent error.

## 2. Concurrency & Obsolete-Write Protection
- `renew_event_lease()` extends active leases during slow local `qwen3:4b` inference, fenced by `WHERE event_id = ? AND stage = 'ANALYZING' AND claimed_by = ?`.
- Before writing `COMPLETED`, `analyze_event()` recomputes `compute_event_evidence_fingerprint()`; if new evidence arrived mid-inference, it refuses to overwrite and marks `STALE`.
