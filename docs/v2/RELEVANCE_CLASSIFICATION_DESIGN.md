# Relevance Classification Design (Phase 3B)

## 1. Separating Relevance, Importance, and Personalization
Keeping Up With AI V2 explicitly separates three distinct concepts:
- **Relevance (`RelevancePrediction`)**: Topical membership in AI engineering, research, model releases, safety, policy, or developer tooling (`RELEVANT` vs. `IRRELEVANT`, with granular provenance `HIGHLY_RELEVANT`, `RELEVANT`, `BORDERLINE`, `IRRELEVANT`).
- **Importance (`ImportanceAssessment`)**: Deterministic consequentiality score (`HIGH`, `MEDIUM`, `LOW`) combining release/artifact signals, technical depth, primary-source origin, independent `source_count`, recency, and promotional penalties.
- **Personalization (`TOPIC_WEIGHTS`)**: User-specific topic preferences applied downstream in `ranking/scorer.py`.

## 2. Architecture & Pipeline Integration
```
Source ingestion -> Normalization -> Validation -> Deduplication -> Enrichment
-> Lightweight Relevance Classification (`classify_pending_articles`)
-> Optional Event Clustering (`cluster_unassigned_articles`)
-> Selective Inference Policy (`decide_selective_inference`)
-> Persistent LLM Analysis Queue -> Deterministic Ranking -> Delivery
```
Both `ContinuousMonitor` and `orchestration.run_full_pipeline` share `classify_pending_articles()` in `src/keeping_up_with_ai/pipeline/engine.py`.

## 3. Feature Engineering & Preprocessing
Implemented in `src/keeping_up_with_ai/relevance/preprocessing.py` and `features.py`:
- NFKC Unicode normalization, HTML unescaping/stripping, URL removal.
- Preserves technical identifiers (`v0.8.2`, `qwen3-32b`, `fp8`, `gguf`, `apache-2.0`).
- `FeatureUnion` combining:
  - Word TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_features=8000`)
  - Character TF-IDF (`char_wb`, `ngram_range=(3, 5)`, `min_df=3`, `max_features=6000`)
  - Leak-free `DomainSignalExtractor` (technical identifiers, promotional patterns, research indicators, lengths)

## 4. Artifact Integrity & Persistence
- `SklearnRelevanceClassifier` serializes `model.joblib` + `manifest.json` containing the dataset SHA-256 and `artifact_sha256`. On `load()`, any checksum mismatch raises `ValueError`.
- Migration 005 adds `article_relevance`, `event_relevance`, `inference_decisions`, and `user_feedback` with `ON DELETE CASCADE` and retention cleanup in `database/retention.py`.
