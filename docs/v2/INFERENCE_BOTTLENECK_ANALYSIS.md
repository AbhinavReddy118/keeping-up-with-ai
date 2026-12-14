# Inference Bottleneck Analysis (Phase 3V-Final)

## 1. Root Cause of 180–240s Historical Latency
Inspection via `ollama ps` revealed that omitting `num_ctx` in `OllamaProvider.analyze()` caused Ollama to initialize `qwen3:4b` with its maximum **262,144-token** context window, allocating **43 GB** of memory (`75%/25% CPU/GPU` split) and causing severe memory thrashing and `120s` timeouts.

## 2. Why `num_ctx=4096` + `keep_alive="10m"` + `think=False` Fixes It
- **Input Budget Check:** System prompt + delimited article evidence + expected JSON output uses a median of **`878` input tokens** and **`191` output tokens** (~`1,069` total), fitting well inside `num_ctx=4096`.
- **`keep_alive="10m"`:** Avoids paying the `1,567.5 ms` cold model-load penalty on every article during batch/monitor cycles.
- **Worker Lease Renewal:** `AnalysisWorker.process_one()` now spawns a lightweight daemon heartbeat calling `renew_analysis_lease()` every `lease_seconds / 3` so long inference never loses its claim while holding zero SQLite write locks during the HTTP call.
