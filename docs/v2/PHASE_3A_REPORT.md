# Phase 3A: Semantic Embeddings & Incremental Event Clustering Report

**Branch:** `develop/v2`
**Worktree:** `/Users/apple/Desktop/Projects/ai_news_digest_v2`
**V1 `main` Commit (Unchanged):** `ad6eccb9b0ae3685da7412ff15d3f7b274e3350e`

## 1. Executive Summary
Phase 3A added persistent embedding caching, vectorized cosine similarity, deterministic contextual entity guards, and incremental event clustering (`events` + `event_articles` + `article_embeddings`) behind the `EVENT_CLUSTERING_ENABLED` feature flag, preserving all 285 existing tests and adding 6 new integration tests (`291/291` passing).

## 2. Phase 2 Reliability Fixes Included
1. **NAT64 IPv6 Unwrapping (`enricher.py`):** Unwrapped `64:ff9b::/96` NAT64 and `::ffff:0:0/96` IPv4-mapped addresses in `_is_disallowed_ip()` so valid public hosts are not falsely blocked on NAT64 networks.
2. **Streaming Size Cap (`enricher.py`):** Added `client.stream("GET", ...)` byte-counting in `fetch_webpage_content()` to abort downloads exceeding `2 MB` during streaming.
3. **Post-Enrichment Fingerprinting (`storage.py`):** `update_article_enrichment()` now updates `content_fingerprint` when full text is extracted.

## 3. Evaluation & Scaling Highlights
- **Dataset (`evaluation/phase_3a/datasets/`):** `78` articles across `34` events (`22` dev, `12` chronological held-out), `286` labeled pairs.
- **Held-Out Results:** `TfidfEmbeddingProvider + IncrementalEventClusterer` achieved `Precision=1.000`, `Recall=0.5833`, `F1=0.7368`, `ARI=0.7217`, `B-cubed F1=0.8671` (`0` false merges); `MockEmbeddingProvider + IncrementalEventClusterer` achieved `Precision=1.000`, `Recall=0.9167`, `F1=0.9565`, `ARI=0.9532`.
- **Projected LLM Request Reduction:** `34.6%` (TF-IDF) to `46.2%` (Mock) on the held-out split under the assumption of 1 LLM call per event (actual event-level LLM routing is deferred to Phase 3B/3C).
- **Precomputed-Vector Scaling:** `0.075–0.079 ms` per retrieval across `1k`, `10k`, and `50k` synthetic articles (active window `300`), `1.76 MB` peak traced memory.

## 4. Recommended Code-Reading Order
1. `src/keeping_up_with_ai/embeddings/preprocessing.py` & `similarity.py`
2. `src/keeping_up_with_ai/embeddings/provider.py` & `service.py`
3. `src/keeping_up_with_ai/events/matching.py` & `lifecycle.py`
4. `src/keeping_up_with_ai/events/clustering.py`
5. `src/keeping_up_with_ai/pipeline/engine.py` (`cluster_unassigned_articles`)
