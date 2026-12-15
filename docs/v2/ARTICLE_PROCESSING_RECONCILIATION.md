# Article Processing Reconciliation (`data/news_digest.db`)

All counts below were verified read-only against an online `sqlite3.Connection.backup()` snapshot of `data/news_digest.db` captured during Phase 4.2 (`PRAGMA integrity_check = ok`, `PRAGMA foreign_key_check = []`, migrations `001`–`008` applied).

---

## 1. Complete 2,564-Article Reconciliation

| Category | Count | Share | Notes |
| --- | ---: | ---: | --- |
| **Total persisted `articles`** | **2,564** | **100.0%** | All rows ingested on 2026-12-15 |
| Quarantined (`stale_article`) | 1,399 | 54.6% | Pre-window `published_at` (`2016-02-25T08:00:00Z` to `2025-12-12T00:00:00Z`); `0` rows in `article_pipeline_state` |
| Active / Queued in `article_pipeline_state` | 1,165 | 45.4% | `1,399 + 1,165 = 2,564` (**exact 100% match, 0 lost, 0 orphans**) |

### Breakdown of `article_pipeline_state` (1,165 rows)

| Pipeline State | Count | Explanation |
| --- | ---: | --- |
| `NEW` | 1,056 | Ingested within retention window; awaiting enrichment/analysis worker turns |
| `RETRY_WAIT` | 60 | Failed analysis during Ollama downtime (`[Errno 61] Connection refused`), scheduled for retry |
| `DELIVERY_DISABLED` | 48 | Analysis completed; Telegram delivery disabled (`TELEGRAM_DELIVERY_MODE=disabled`) |
| `ANALYZED` | 1 | Analysis completed; awaiting final delivery state transition |
| **Total** | **1,165** | Exact match with active non-quarantined articles |

---

## 2. Quarantine & Deduplication Breakdown

- **Quarantined (`stale_article = 1,399`):**
  - `OpenAI News`: `726`
  - `Hugging Face Blog`: `673`
  - All other sources: `0`
- **Duplicate relations (`duplicate_relations`):** `2,404` `canonical_url` relations recorded across polling cycles (`suppressed = 1`).
- **Archive database (`data/news_digest_archive.db`):** `0` archived articles.

---

## 3. Enrichment & Analysis Status

- **Enrichment (`enrichment_status` across 2,564 articles):**
  - `enriched`: `61`
  - `failed`: `6` (all `6` from `Hacker News AI`)
  - `not_needed`: `42`
  - `pending`: `2,455`
- **Article Analysis (`article_analysis`):**
  - `completed`: `49` (`Hacker News AI`: `37`, `TechCrunch AI`: `6`, `Hugging Face Blog`: `3`, `OpenAI News`: `2`, `MIT Tech Review AI`: `1`)
  - `failed`: `60` (all `LLMProviderUnavailableError: Could not connect to Ollama daemon at http://localhost:11434: [Errno 61`)

---

## 4. Controlled End-to-End Trace Verification

Running `evaluation/phase_4_2/run_read_only_audit.py` on an isolated temporary SQLite database produced:
- `inserted`: `2`
- `event_ids`: `[1, 2]` (`same_event: false`)
- `relevance_shadow_processed`: `2`
- `article_analyses_completed`: `2`
- `event_analyses_completed`: `2`
- `restart_reanalysis_count`: `0`
- `digest_status`: `"disabled"`
- `elapsed_ms`: `26.39`
