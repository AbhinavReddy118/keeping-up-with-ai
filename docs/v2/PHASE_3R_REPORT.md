# Phase 3R Report: Reliability, Error Resolution and Real ML Validation

## 1. Summary
Phase 3R resolved outstanding Phase 2/3A reliability defects, downloaded and benchmarked all three approved neural embedding models on CPU, built a 219-article real-world RSS metadata dataset, diagnosed why the Phase 3B synthetic classifier scored `1.0000` on synthetic data (`0.4858` Macro F1 on real RSS), verified end-to-end reliability (`299/299` tests passing), and researched free-tier LLM providers for Phase 3C.

## 2. Neural Embedding Benchmark Results (CPU, macOS ARM64)
Measured on Phase 3A `dev` (52 articles, 22 events) and `held_out` (26 articles, 12 events) via `evaluation/phase_3r/benchmark_neural_embeddings.py`:
- **`BAAI/bge-small-en-v1.5`** (CLS pooling, `th=0.80`): Dev F1 `0.9818` (`P=1.0000, R=0.9643, ARI=0.9810`), Held-out F1 `1.0000` (`ARI=1.0000, B-cubed F1=1.0000`), `7.61 ms/art` median, `256.37 MB` disk -> **Selected for accuracy**.
- **`sentence-transformers/all-MiniLM-L6-v2`** (mean pooling, `th=0.55`): Dev F1 `0.9558` (`P=0.9474, R=0.9643, ARI=0.9538`), Held-out F1 `1.0000`, `5.12 ms/art` median, `174.65 MB` disk -> **Runner-up (smallest/fastest)**.
- **`intfloat/e5-small-v2`** (`"passage: "` prefix + mean pooling, `th=0.55`): Dev F1 `0.8852` (`ARI=0.6992`), Held-out F1 `0.9796` (`ARI=0.7116`, over-merged to 8 events vs 12).
- **`sklearn-hashing-tfidf`** (`th=0.35`): Held-out F1 `0.7368` (`P=1.0000, R=0.5833`), `2.38 ms/art` median.

## 3. Code Fixes & Reliability Verification
- `events/clustering.py`: Added `BEGIN IMMEDIATE` in write transaction to prevent concurrent assignment races.
- `embeddings/provider.py`: Added CLS token pooling for `BAAI/bge-*` models per official model card.
- `tests/integration/test_phase_3r_e2e.py`: Verified full end-to-end pipeline, online SQLite `backup()`, `PRAGMA integrity_check == 'ok'`, `PRAGMA foreign_key_check == []`, missing artifact fallback, broken embedding isolation, and expired lease recovery.
- Full suite: `299 passed, 2 warnings in 4.28s`.

## 4. Phase 3C Readiness
- **Ready for Phase 3C (`FREE_TIER_PROVIDER_RESEARCH.md`):** Recommended routing order is `Groq (Free Plan)` -> `Google Gemini API (Free Tier)` -> `OpenRouter (:free)` -> `Local Ollama (qwen3:4b)`.
- **Human Review Pending:** `evaluation/phase_3r/datasets/manual_review_batch.jsonl` (25 real articles) awaits manual labeling before enabling automatic LLM suppression (`RELEVANCE_SHADOW_MODE=true` remains active).
