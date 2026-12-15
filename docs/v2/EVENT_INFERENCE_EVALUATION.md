# Event Inference Evaluation (Phase 4.1)

## 1. Local `qwen3:4b` Event-Level Benchmark
Measured via `evaluation/phase_4_1/eval_qwen3_events.py` (`num_ctx=4096`, `keep_alive="10m"`, `think=False`, MacBook macOS ARM64):
- **Initial Articles:** `6` (including multi-source, single-source, incomplete RSS summary, and different timestamps) -> **`5` clustered events** (`16.67%` observed LLM call reduction on this sample; `56.41%` on Phase 3A's 78-article dataset).
- **Schema Compliance:** **`5 / 5` (`100.0%`)**, `0` failures.
- **Latency:** Median **`5,508.2 ms`**, p95 **`7,108.7 ms`**.
- **Caching:** Re-running unchanged Event 1 hit `event_analysis` / `InferenceCache` (`unchanged_cache_hit=true`).
- **Evidence Invalidation:** Adding a 2nd supporting source article to an existing event transitioned `event_analysis.stage` to **`STALE`**, and `analyze_pending_events()` reanalyzed **`1`** event cleanly.
