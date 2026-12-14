# Inference Capacity & Backpressure Report (Phase 3V-Final)

## 1. Event-Level Inference Experiment (Task 13)
On the Phase 3A dataset (`78` articles across `34` events):
- **Individual article analysis:** `78` LLM calls
- **Representative / event-level analysis:** `34` LLM calls (**`56.41%` measured LLM call reduction**)
*(Note: Production queue remains article-level until Phase 4 migration.)*

## 2. Sustained Workload & Backpressure Scaling (Task 14, Mock LLM)
Measured in `evaluation/phase_3v_final/results/phase_3v_final_benchmarks.json`:
- **`n=100`:** Ingest `94.26 ms`, worker `277.41 ms`, DB `420.0 KB`
- **`n=500`:** Ingest `1,676.00 ms`, worker `1,263.43 ms`, DB `1,260.0 KB`
- **`n=1,000`:** Ingest `3,797.43 ms`, worker `2,607.24 ms`, DB `2,272.0 KB`
- **Zero Article Loss:** 100% of ingested articles (`100`, `500`, `1,000`) persisted and completed cleanly.

## 3. Sustainable Local `qwen3:4b` Throughput Projection (MacBook ARM64)
- Measured warm `qwen3:4b` rate: **`5.24s/article`** (~`11.4 articles/min`, or `~686 articles/hour` single-worker).
- At ~`50–150` unique articles/day, daily local `qwen3:4b` processing takes **~4.4–13.1 minutes/day** on MacBook ARM64. *(Intel N150 Ubuntu Server throughput will be slower and must be measured on that hardware before production sizing.)*
