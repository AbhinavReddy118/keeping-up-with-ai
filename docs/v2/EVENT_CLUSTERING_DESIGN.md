# Event Clustering Design (Phase 3A)

## 1. Architecture & Data Flow

```mermaid
flowchart TD
    Art["Deduplicated Article"] --> Prep["prepare_embedding_input()<br/>Title + clean summary (<=1500 chars)"]
    Prep --> Cache{"article_embeddings<br/>Cache Hit & Matching FP?"}
    Cache -->|Yes| Vec["Load float32 BLOB (1,536 bytes)"]
    Cache -->|No| Embed["EmbeddingProvider.embed_texts()<br/>(CPU, outside write txn)"]
    Embed --> StoreEmb["Upsert article_embeddings"]
    StoreEmb --> Vec
    Vec --> Cand["Retrieve <= 300 active/provisional events<br/>(same model + revision + dim)"]
    Cand --> Sim["batch_cosine_similarities()<br/>NumPy dot product"]
    Sim --> Guard["Drift Guard (rep_sim >= rep_min)<br/>+ Contextual Entity Compatibility"]
    Guard -->|Compatible & >= threshold| Join["Join event, update centroid & counts"]
    Guard -->|No compatible match| NewEvt["Create provisional singleton event"]
```

## 2. Vector Storage (`article_embeddings`)
- Stored as compact `float32` binary `BLOB` (`384 * 4 = 1,536` bytes per vector) keyed by `(article_id, model_name, model_revision, input_prep_version)` with `input_fingerprint` invalidation.

## 3. Contextual Entity Guard (`events/matching.py`)
- Extracts explicit model/version identifiers (`GPT-5`, `Sora 2`, `Claude 4.5 Opus`, `Claude 4 Haiku`, etc.), organizations, and arXiv IDs.
- Rejects merges when both article and event specify **disjoint** explicit model IDs (`conflicting_model_identifier`) or **disjoint** arXiv IDs, while boosting matching model IDs (`+0.12`) or organizations (`+0.04`).

## 4. Incremental Clustering & Drift Protection (`events/clustering.py`)
- Evaluates top-10 centroid matches against **both** the running centroid and the representative article's vector (`rep_sim >= rep_min_similarity`) to prevent cluster drift.
- Supports singleton events (`provisional` -> `active` when joined, `inactive` after 96h via `refresh_event_lifecycles()`).
- Retention (`retention.py`) reassigns `representative_article_id` or archives events when representative articles are pruned.
