# Inference and Resource Audit

---

## 1. Local LLM Configuration & Performance

- **Provider:** `ollama` (`LLM_BASE_URL=http://localhost:11434`)
- **Model:** `qwen3:4b`
- **Context configuration:** `num_ctx=4096`, `keep_alive="10m"`
- **Measured MacBook ARM64 warm latency:** `~5.24 s` median (`30/30` valid structured JSON outputs)

---

## 2. Historical Inference Failure Audit (`AUDIT-03`)

Out of `109` recorded `article_analysis` rows in `data/news_digest.db`:
- **`49` `completed`** (`45.0%`)
- **`60` `failed`** (`55.0%`)

Every single one of the `60` failures recorded the exact same error:
`LLMProviderUnavailableError: Could not connect to Ollama daemon at http://localhost:11434: [Errno 61`

### Findings
1. **Graceful degradation worked:** The pipeline did not crash or lose articles; all `60` articles were moved to `RETRY_WAIT` in `article_pipeline_state`.
2. **Operational dependency gap:** Running the monitor without verifying or supervising the `ollama` daemon silently accumulates `RETRY_WAIT` debt. On Ubuntu Server (`systemd`), `keeping-up-with-ai` worker units must declare `After=ollama.service` / `Wants=ollama.service` and expose clear health-check status on `/health`.

---

## 3. Resource Profile & Hardware Fit (Intel N150, 16 GB RAM)

- `qwen3:4b` (`num_ctx=4096`) + `BAAI/bge-small-en-v1.5` (CPU) + FastAPI + SQLite WAL fit comfortably within **16 GB RAM** provided:
  1. LLM concurrency remains serialized (`1` worker) to avoid CPU thrashing on 4 cores.
  2. `num_ctx=4096` is enforced (preventing Ollama from allocating multi-GB KV caches).
  3. Embedding batches and LLM inference do not run unrestricted in parallel on the 4-core N150.
