# Target V2 Architecture

## 1. Design Principles

- **Event-centric intelligence:** Group duplicate and multi-source articles into **Events** before expensive LLM inference and before user delivery.
- **Unified pipeline core:** One shared pipeline engine invoked by both the continuous daemon and CLI/manual runs.
- **Single-node simplicity:** Python + SQLite (WAL mode) + FastAPI + local CPU embeddings + Ollama (`qwen3:4b`) managed by `systemd` (Linux) or `launchd` (macOS). No Kafka, Redis, microservices, or external vector DBs required at this scale (~10k–100k articles).

## 2. Proposed V2 Architecture Diagram

```mermaid
flowchart TD
    Config["Declarative Source Config (YAML/DB)"] --> Poller["Unified Async/Bounded Poller<br/>(ETag, Backoff, Health)"]
    Poller --> Norm["Normalizer + URL Canonicalizer"]
    Norm --> Dedup["Persistent Cross-Source Dedup<br/>(normalized_url + fingerprint + recent title index)"]
    Dedup --> DB[("SQLite (WAL + FK ON)<br/>articles, events, embeddings")]

    DB --> Emb["Lightweight CPU Embedder<br/>(all-MiniLM-L6-v2 / bge-small)"]
    Emb --> Cluster["Event Clustering Engine<br/>(Cosine similarity + time window)"]
    Cluster --> Gate["Relevance & Budget Gate<br/>(Deterministic + arXiv/HN rules)"]

    Gate -->|1 LLM call per Event| LLM["LLM Router<br/>(Ollama primary + optional Cloud fallback)"]
    LLM --> Rank["Event-Centric Deterministic Ranker<br/>(Source diversity + novelty + recency)"]

    Rank --> Digest["Consolidated Telegram Digest<br/>(Scheduled + Breaking alerts)"]
    DB --> Web["Event-Centric FastAPI Dashboard<br/>(Threadpool DB + /status + Event views)"]
```

## 3. Key V2 Data Model Additions (Planned)

- `articles`: add indexed `normalized_url`, `content_fingerprint`, and `event_id` (FK → `events.id`).
- `article_embeddings`: `article_id` (PK/FK), `model_name`, `vector` (`BLOB` float32), `created_at`.
- `events`: `id`, `canonical_title`, `first_seen_at`, `last_seen_at`, `article_count`, `source_count`, `event_score`, `status`.
- `event_analysis`: structured LLM summary/entities/novelty **per event** rather than per duplicate article.
- `schema_migrations`: versioned SQLite migration tracking.
