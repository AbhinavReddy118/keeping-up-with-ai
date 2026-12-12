# Repository Migration Map (V1 → V2)

## 1. Module Inventory & Migration Plan

| Current Path | Responsibility | Key Functions / Classes | Internal Deps | External Deps | Calling Modules | Status | Proposed V2 Location | Migration Risk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `config.py` | Env parsing & paths | `DATABASE_PATH`, `LLM_*`, `TELEGRAM_*` | — | `python-dotenv` | Nearly all | Prod | `src/core/config.py` | Low |
| `sources.py` | RSS feed list & validation | `DEFAULT_SOURCES`, `get_sources()` | — | — | `monitor.py`, `ingestion/pipeline.py` | Prod | `config/sources.yaml` + `src/ingestion/sources.py` | Low |
| `database.py` | SQLite connection & DDL | `get_connection()`, `init_db()` | `config.py` | `sqlite3` | All DB modules | Prod | `src/storage/db.py` (enable WAL + FK) | Medium (schema migration) |
| `storage.py` | Article CRUD | `save_article()`, `update_article_enrichment()` | `database.py` | `sqlite3` | `monitor.py`, `enricher.py`, `pipeline.py` | Prod | `src/storage/articles.py` | Low |
| `retention.py` | 30-day archive & prune | `prune_articles()`, `archive_stats()` | `config.py` | `sqlite3` | `orchestration.py` | Prod (partial) | `src/storage/retention.py` (fix FK cleanup) | Medium (FK order) |
| `deduplication.py` | In-batch dedup & blocking | `normalize_url()`, `deduplicate_articles()` | `database.py` | — | `monitor.py`, `pipeline.py` | Prod | `src/ingestion/dedup.py` (add DB index lookup) | Medium |
| `arxiv_selector.py` | Daily arXiv budget gate | `score_arxiv_article()`, `promote_top_arxiv_candidates()` | `config.py`, `database.py` | — | `monitor.py`, `orchestration.py` | Prod | `src/filtering/arxiv_selector.py` | Low |
| `ingestion/rss_reader.py` | Conditional HTTP + XML parse | `fetch_rss_feed_conditional()`, `parse_rss_content()` | — | `feedparser`, `urllib` | `monitor.py`, `pipeline.py` | Prod | `src/ingestion/rss_reader.py` | Low |
| `ingestion/normalizer.py` | HTML clean & UTC ISO-8601 | `normalize_article()`, `clean_html()`, `normalize_datetime()` | — | — | `monitor.py`, `pipeline.py` | Prod | `src/ingestion/normalizer.py` | Low |
| `ingestion/enricher.py` | Webpage body extraction | `enrich_article()`, `fetch_webpage_content()` | `database.py`, `storage.py` | `httpx`, `bs4` | `monitor.py` | Prod | `src/ingestion/enricher.py` | Low |
| `ingestion/health.py` | Source health diagnostics | `evaluate_source_health()` | — | — | `ingestion/pipeline.py` | Prod | `src/ingestion/health.py` | Low |
| `ingestion/pipeline.py` | Batch ingestion runner | `run_pipeline()` | `ingestion/*`, `deduplication.py`, `storage.py` | — | `orchestration.py` | Prod | Merge into unified pipeline | Medium |
| `llm/provider.py` | LLM drivers & factory | `OllamaProvider`, `OpenAICompatibleProvider`, `MockLLMProvider`, `get_llm_provider()` | `llm/*`, `config.py` | `urllib` | `llm/analyzer.py`, `llm/batch.py` | Prod | `src/llm/provider.py` (fix env precedence) | Low |
| `llm/analyzer.py` | Prompt input prep | `prepare_article_input()`, `analyze_article()` | `llm/*` | — | `llm/batch.py` | Prod | `src/llm/analyzer.py` | Low |
| `llm/batch.py` | Batch LLM + retries | `BatchProcessor`, `save_analysis_*()` | `database.py`, `llm/*` | — | `monitor.py`, `orchestration.py` | Prod | `src/llm/batch.py` (unify state transitions) | Medium |
| `llm/prompts.py` | Versioned JSON prompts | `SYSTEM_PROMPT`, `build_analysis_prompt()` | — | — | `llm/provider.py` | Prod | `src/llm/prompts.py` | Low |
| `llm/models.py` | Pydantic-like dataclasses | `AnalysisRequest`, `AnalysisResult` | `llm/exceptions.py` | — | `llm/*` | Prod | `src/llm/models.py` | Low |
| `llm/laya_shadow.py` | Optional Laya shadow triage | `run_laya_shadow_triage()` | `config.py` | `laya` (optional) | `monitor.py` | Experimental | Archive or move to `src/experiments/` | Low |
| `ranking/scorer.py` | Deterministic 5-factor score | `score_article()`, `rank_articles()` | `database.py`, `ranking/models.py` | — | `monitor.py`, `orchestration.py`, `web/queries.py` | Prod | `src/ranking/scorer.py` (extend to events) | Low |
| `delivery/telegram.py` | Telegram Bot API + dedup | `deliver_ranked_articles()`, `send_notification_for_article()` | `database.py`, `ranking/scorer.py` | `urllib` | `monitor.py`, `orchestration.py` | Prod | `src/delivery/telegram.py` (add digest mode) | Low |
| `monitor.py` | Continuous daemon | `ContinuousMonitor` | Almost all | `signal`, `threading` | `run_monitor.sh` | Prod | `src/pipeline/runner.py` + `src/cli/monitor.py` | High (core refactor) |
| `orchestration.py` | Batch pipeline & personalization | `run_full_pipeline()`, `apply_personalization()` | Almost all | — | `main.py` | Prod | Merge into `src/pipeline/runner.py` | High |
| `main.py` | CLI entry point | `main()`, `build_parser()` | `orchestration.py`, `config.py` | — | `run_daily.sh` | Prod | `src/cli/main.py` | Low |
| `web/app.py` & `web/queries.py` | FastAPI dashboard | `create_app()`, `get_ranked_articles_for_dashboard()` | `database.py`, `ranking/` | `fastapi`, `uvicorn`, `jinja2` | `uvicorn` | Prod | `src/web/` (threadpool DB queries) | Medium |
| `audit.py` | DB quality audit CLI | `audit_database()` | `database.py` | — | Manual | Utility | `scripts/audit_db.py` | Low |
| `demo_*.py`, `ingestion/demo_rss.py` | 8 milestone demo scripts | `main()` | Various | — | Manual | Demo | `scripts/demos/` or remove | None |
| `evaluation/*` | Phase 0.2–0.4 eval scripts | `sampling.py`, `evaluate_laya*.py` | `database.py` | `laya`, `scikit-learn` | Manual / tests | Eval | `evaluation/` (keep) | Low |

## 2. Major Module Dependencies

```mermaid
flowchart LR
    CLI["main.py / monitor.py"] --> Orch["orchestration / ContinuousMonitor"]
    Orch --> Ingest["ingestion/* + deduplication.py + arxiv_selector.py"]
    Orch --> LLM["llm/*"]
    Orch --> Rank["ranking/*"]
    Orch --> Deliv["delivery/telegram.py"]
    Web["web/app.py + web/queries.py"] --> Rank
    Ingest & LLM & Rank & Deliv & Web --> DB["database.py + storage.py + config.py"]
```

## 3. Key Structural Issues Found

- **Duplicated pipeline logic:** `monitor.py` and `orchestration.py` duplicate polling, state transitions (`>= max_retries` vs hardcoded `>= 3` in `llm/batch.py:501`), and notification loops.
- **Hardcoded paths:** `scripts/com.ai-news-digest.monitor.plist` hardcodes `/Users/apple/Desktop/ai_news_digest`.
- **Configuration split:** Feed URLs live in `sources.py` while polling tiers live in `monitor.py:72-80`.
