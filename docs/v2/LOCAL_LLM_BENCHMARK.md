# Local LLM Benchmark (`qwen3:4b` via Ollama)

## 1. Configuration & Hardware
- **Model:** `qwen3:4b` (2.5 GB quantized local model via `/usr/local/bin/ollama`)
- **Hardware:** Apple MacBook (macOS ARM64). *(Do NOT assume identical latency on Intel N150 CPU-only hardware.)*
- **Reproducible Command:**
  ```bash
  .venv/bin/python evaluation/phase_3v_final/run_all_experiments.py
  ```

## 2. Before vs. After Optimization (`evaluation/phase_3v_final/results/phase_3v_final_benchmarks.json`)
| Metric | Before (`num_ctx` omitted -> 262,144) | After (`num_ctx=4096, keep_alive="10m", think=False`) |
|---|---|---|
| **KV-Cache / Model Allocation** | `43 GB` (75%/25% CPU/GPU swap pressure) | Bounded 4K context window (fits comfortably in RAM) |
| **Schema Compliance (`n=30` real articles)** | Timed out at `120.0s` | **`30 / 30` (`100.0%`)**, `0` failures |
| **Cold First-Call Latency** | > `120,000 ms` | **`6,977.8 ms`** (`max_load_ms = 1,567.5 ms`) |
| **Warm Median Latency** | `180,000–240,000 ms` (historical) | **`5,243.5 ms`** (~`34x`–`45x` faster) |
| **Warm p95 Latency** | Timed out | **`7,121.3 ms`** |
| **Generation Throughput** | N/A | **`44.35 tokens/sec`** (median `878` in / `191` out tokens) |

## 3. Smaller-Model Evaluation Decision (Task 5)
**NOT REQUIRED:** Optimized `qwen3:4b` achieves `100%` schema compliance on 30 real RSS articles at `5.24s` median warm latency, eliminating the need to download smaller 0.6B–1.7B models.
