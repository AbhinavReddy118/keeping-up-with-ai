# Phase 4 Implementation Plan: Event Intelligence

## 1. Architecture Overview
Phase 4 extends the existing V2 modular monolith (`FastAPI + Jinja2 + SQLite + RoutedLLMProvider/OllamaProvider + TelegramConfig`) without introducing React, microservices, or external brokers:
```
Ingested & Clustered Articles (`events` + `event_articles`)
  -> Event-Level Analysis (`events/analysis.py` -> `event_analysis` + `InferenceCache`)
  -> Personalization (`config/preferences.py` -> `user_preferences`)
  -> Consolidated Event Telegram Digest (`delivery/telegram.py` -> `event_deliveries`)
  -> Event-Centric Dashboard & Detail Pages (`web/app.py` + `web/queries.py` + Jinja2)
```

## 2. Database Changes (Migration 007)
- `event_analysis`: `(id, event_id UNIQUE FK CASCADE, representative_article_id, evidence_fingerprint, status, summary, why_it_matters, key_points_json, topics_json, technologies_json, models_json, event_type, novelty, importance_score, provider_id, model_id, prompt_version, analyzed_at, updated_at)`
- `event_deliveries`: `(id, event_id, channel, score, status, message_preview, error_message, sent_at, created_at, UNIQUE(event_id, channel))`
- `user_preferences`: `(id PRIMARY KEY CHECK(id=1), preferred_topics_json, min_importance_score, digest_max_events, digest_enabled, updated_at)`

## 3. Event-Level Analysis & Personalization
- **`events/analysis.py`**: Builds bounded multi-source evidence from the representative article + up to 4 supporting source articles in `event_articles`, checks `evidence_fingerprint` + `InferenceCache`, invokes the configured `LLMProvider` (`mock`, `ollama` with `qwen3:4b`, or `routed`), validates strictly via `AnalysisResult`, and saves to `event_analysis` — never modifying or deleting individual source articles.
- **`config/preferences.py`**: Manages topic interests (e.g., `agents, inference, open-source`), minimum importance threshold, and digest limit in `user_preferences`.

## 4. Consolidated Telegram Digest
- **`deliver_event_digest()`** in `delivery/telegram.py` & `pipeline/engine.py`: Groups top ranked events above the user's `min_importance_score` into a single consolidated digest message (title, concise summary, importance score, and supporting source links), respects `TELEGRAM_ENABLED=false` by default, and records idempotent `event_deliveries` states (`sent`, `disabled`, `skipped`, `failed`, `uncertain`).

## 5. UI Pages (Server-Rendered Jinja2)
- **`/` (Event-Centric Dashboard)** & **`/articles` (preserved article view)**: Displays AI developments grouped by event with importance stars, source count badge, linked source articles, summary, timestamps, and topics.
- **`/events/{event_id}` (Event Detail Page)**: Shows what happened, why it matters, supporting source articles (with links), related models/technologies, analysis status, and an explicit visual boundary between **Verified Source Evidence** and **AI-Generated Interpretation**.
- **`/preferences` (GET/POST)**: Configures topic interests, notification threshold, and digest max items.

## 6. Acceptance Tests
- Migration `007` idempotency, FK cascades, and `PRAGMA foreign_key_check == []`.
- Event-level analysis caching, invalidation on new evidence, and strict `AnalysisResult` validation.
- Personalization persistence & topic filtering/boosting.
- Consolidated Telegram event digest formatting, idempotent `event_deliveries`, and `TELEGRAM_ENABLED=false` safety.
- FastAPI `TestClient` tests for `/`, `/events/{event_id}`, `/articles`, and `/preferences`.
