# Keeping Up With AI V2 — Implementation & Learning Roadmap

## Phase 1: Architecture Restructuring & Reliability
- **Objectives:** Unify `monitor.py` and `orchestration.py` into one pipeline engine; enable SQLite `WAL` + `foreign_keys=ON` + `busy_timeout`; fix `retention.py` FK cleanup and orphan row; fix `get_llm_provider()` env precedence; fix `test_pipeline.py` (relative dates), `test_evaluation_labeling.py` (fixture DB), and `test_arxiv_selection.py` (mock network).
- **Files Affected:** `database.py`, `retention.py`, `monitor.py`, `orchestration.py`, `llm/batch.py`, `llm/provider.py`, `tests/test_*.py`.
- **Acceptance Criteria:** `261/261` tests pass offline in `< 15s`; `PRAGMA foreign_key_check` returns 0 rows; unified pipeline runs retention + enrichment + arXiv gating.
- **Effort:** ~3–5 days | **Concepts to Learn:** SQLite WAL/FKs, idempotent state machines, `pytest` monkeypatching & fixtures.

## Phase 2: Intelligent Ingestion & Persistent Deduplication
- **Objectives:** Move sources + tiers to `config/sources.yaml`; add `normalized_url` and `content_fingerprint` indexed columns to `articles`; check recent DB rows (7–14 days) before inserting; expand safe RSS/Atom sources; precompile `arxiv_selector.py` regexes.
- **Files Affected:** `sources.py`, `deduplication.py`, `storage.py`, `database.py`, `arxiv_selector.py`.
- **Acceptance Criteria:** Cross-run and cross-source URL/title duplicates blocked before `articles` insert; `0` hardcoded feed tiers in `monitor.py`.
- **Effort:** ~3–4 days | **Concepts to Learn:** URL canonicalization, content hashing, SQLite indexing, YAML schema validation.

## Phase 3: Embeddings, Event Clustering, Filtering, LLM Analysis & Ranking
- **Objectives:** Benchmark candidate embedding models (`BENCHMARK_PLAN.md`); store `article_embeddings`; cluster related articles into `events` within a 48–72h window; gate noise/off-topic clusters before LLM; run 1 LLM analysis per Event (with optional cloud fallback); compute event-level scores.
- **Files Affected:** New `embeddings/` and `clustering/` modules, `llm/provider.py`, `ranking/scorer.py`, `database.py`.
- **Acceptance Criteria:** Verified benchmark report; duplicate/same-event articles grouped under 1 `event_id`; `>= 95%` `MUST_KNOW` recall on `phase_0_2_labels.jsonl`.
- **Effort:** ~5–7 days | **Concepts to Learn:** Vector embeddings, cosine similarity, incremental clustering, precision/recall/NDCG@K evaluation.

## Phase 4: Telegram Delivery & Event-Centric Dashboard
- **Objectives:** Add consolidated Telegram digest mode (grouped top events vs per-article spam); update FastAPI dashboard to display Events (with linked source articles) and offload sync SQLite calls via `run_in_threadpool`.
- **Files Affected:** `delivery/telegram.py`, `web/app.py`, `web/queries.py`, `web/templates/*.html`.
- **Acceptance Criteria:** Digest messages sent with 0 duplicate event alerts; FastAPI event loop non-blocking under concurrent requests.
- **Effort:** ~3–4 days | **Concepts to Learn:** FastAPI `run_in_threadpool`, Jinja2 UI design, notification idempotency.

## Phase 5: Evaluation & Optimization
- **Objectives:** Measure end-to-end V2 vs V1 on `phase_0_2_labels.jsonl` + new event-clustering dataset; tune similarity/ranking thresholds with empirical data; profile RAM and latency on CPU.
- **Files Affected:** `evaluation/*`, `reports/v2_evaluation.md`.
- **Acceptance Criteria:** All V2 target metrics (`BENCHMARK_PLAN.md`) measured and documented.
- **Effort:** ~2–3 days | **Concepts to Learn:** Offline evaluation pipelines, ablation testing, memory profiling.

## Phase 6: Production Deployment (HP N150 Ubuntu Server)
- **Objectives:** Create `systemd` service/timer units (`ollama`, `ai-digest-monitor`, `ai-digest-web`, daily SQLite backup); configure `ufw` + Tailscale/SSH tunnel; test power/network recovery.
- **Files Affected:** `deploy/systemd/*`, `scripts/*`.
- **Acceptance Criteria:** Unattended 48h burn-in on Ubuntu 24.04 LTS with automatic restart and verified daily backups.
- **Effort:** ~2–3 days | **Concepts to Learn:** Linux `systemd`, `journalctl`, `ufw`, SSH tunneling, automated backups.

## Phase 7: Final Release & Documentation
- **Objectives:** Update `README.md`, architecture docs, and runbooks; merge `develop/v2` → `main` after final sign-off; tag V2.0.0.
- **Effort:** ~1–2 days.
