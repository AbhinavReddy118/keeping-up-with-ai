# Current V1 Architecture

## 1. Overview

V1 is an **article-centric** RSS aggregator and local-LLM analyzer backed by SQLite. It currently has **two diverging execution paths**:
1. **Continuous Monitor (`monitor.py`):** Tier-based polling (`SOURCE_TIERS`), conditional HTTP (`ETag` / `Last-Modified`), webpage enrichment (`ingestion/enricher.py`), arXiv daily budget gating (`arxiv_selector.py`), optional Laya shadow triage (`llm/laya_shadow.py`), Qwen3 4B analysis (`llm/batch.py`), deterministic scoring (`ranking/scorer.py`), and per-article Telegram alerts (`delivery/telegram.py`). **Does not run retention pruning.**
2. **Batch CLI (`main.py` → `orchestration.py`):** Runs `retention.py` pruning and `TOPIC_WEIGHTS` personalization, but **skips webpage enrichment** and **never promotes `STORED` arXiv papers**.

## 2. Current Architecture Diagram

```mermaid
flowchart TD
    RSS["7 Active RSS Feeds (sources.py)"] --> Mon["monitor.py (ContinuousMonitor)"]
    RSS --> Batch["main.py -> orchestration.py"]

    Mon -->|Conditional GET| Norm["ingestion/normalizer.py"]
    Batch -->|Unconditional GET| Norm

    Norm --> Dedup["deduplication.py (In-batch Union-Find)"]
    Dedup --> DB[("SQLite: data/news_digest.db")]

    DB --> Arx["arxiv_selector.py (STORED -> NEW, 50/day)"]
    Arx --> Enr["ingestion/enricher.py (httpx + BS4)"]
    Enr --> Laya["llm/laya_shadow.py (Optional)"]
    Laya --> LLM["llm/batch.py + Ollama (qwen3:4b)"]
    LLM --> DB

    DB --> Rank["ranking/scorer.py"]
    Rank --> TG["delivery/telegram.py"]
    DB --> Web["web/app.py (FastAPI + Jinja2)"]
```

## 3. Current Processing Workflows

```mermaid
sequenceDiagram
    participant Sched as monitor.py loop
    participant RSS as rss_reader.py
    participant DB as SQLite
    participant Enr as enricher.py
    participant LLM as Ollama (qwen3:4b)
    participant TG as telegram.py

    Sched->>RSS: poll_due_sources() (ETag/Last-Modified)
    RSS-->>Sched: entries or 304 Not Modified
    Sched->>DB: save_article() + init stage (STORED/NEW)
    Sched->>DB: promote_top_arxiv_candidates() (up to 50/day)
    loop Up to batch_size=10
        Sched->>Enr: enrich_article() if stage==NEW
        Enr-->>DB: stage = ENRICHED
        Sched->>LLM: BatchProcessor.process_single_article()
        LLM-->>DB: article_analysis + stage = ANALYZED/FAILED
    end
    Sched->>TG: send_notifications() for stage==ANALYZED
    TG-->>DB: article_deliveries + stage = NOTIFIED
```

## 4. Key Structural Weaknesses

- **No cross-run / cross-source deduplication:** `deduplicate_articles()` runs only on the current poll batch; `articles.link UNIQUE` is the only DB-level guard.
- **Article-centric, not event-centric:** Multiple outlets covering the same release are analyzed and notified separately.
- **Noisy aggregator throughput:** `Hacker News AI` links fail scraping (`79/421` failed) and fail LLM when Ollama is down (`266/421` failed).
- **Retention FK bug:** `retention.py` deletes `article_analysis` and `articles` without deleting `article_deliveries`, `article_pipeline_state`, or `arxiv_selection_log` (1 confirmed orphan in production).
- **SQLite concurrency:** WAL mode is not enabled; `get_connection()` does not set `busy_timeout` globally; `web/app.py` runs sync SQLite queries on `async` routes.
- **Broken macOS LaunchAgent:** `scripts/com.ai-news-digest.monitor.plist` hardcodes `/Users/apple/Desktop/ai_news_digest` and forces `TELEGRAM_ENABLED=false`.
