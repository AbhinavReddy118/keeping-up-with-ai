# Phase 4 Report: Event Intelligence

## 1. Step 1 — Finalized Reviewed Dataset & Evaluation
- **Dataset (`evaluation/phase_4/datasets/approved_relevance_dataset.jsonl`):** All `219` IDs verified matching `human_review_sheet.csv` and `phase_3v_provisional_review.csv`, recorded with `label_provenance="owner_approved_ai_assisted"`.
- **Distribution:** `RELEVANT=190`, `IRRELEVANT=7`, `UNCERTAIN=22`; Importance: `HIGH=82`, `MEDIUM=70`, `LOW=45`, `UNKNOWN=22`.
- **Evaluation (`evaluation/phase_4/results/approved_relevance_eval.json`, stratified 60/20/20 on `197` decided items):**
  - `keyword_test`: Accuracy `0.5750`, Recall `0.5789`, Macro F1 `0.4133` (`FN=16`).
  - `multinomial_nb`, `logistic_regression`, `linear_svc_platt`: Accuracy `0.9500`, Recall `1.0000`, F1 `0.9744`, Macro F1 `0.4872` (`TN=0, FP=2, FN=0, TP=38`); `linear_svc_platt` achieved `PR-AUC=0.9875, Brier=0.0471, ECE=0.0016`.
  - **Limitation:** Severe class imbalance (`190` vs `7`) causes all classifiers to predict `RELEVANT` on the test split. `RELEVANCE_SHADOW_MODE=true` remains enabled.

## 2. Step 2 — Phase 4 Event Intelligence Implemented
- **Database Migration 007 (`database/migrations.py`):** Added `event_analysis`, `event_deliveries`, and `user_preferences` with FK cascades.
- **Personalization (`config/preferences.py`):** SQLite-backed `UserPreferences` (`preferred_topics`, `min_importance_score`, `digest_max_events`, `digest_enabled`) and bounded `compute_topic_boost()`.
- **Event-Level Analysis (`events/analysis.py`):** `analyze_event()` & `analyze_pending_events()` aggregate representative + supporting source evidence, cache by `evidence_fingerprint`, validate via `AnalysisResult`, and compute independent deterministic `importance_score`.
- **Consolidated Telegram Digest (`delivery/telegram.py`):** `format_event_digest()` & `deliver_event_digest()` send a single importance-ranked event digest with source links and idempotent `event_deliveries` tracking (`TELEGRAM_ENABLED=false` safe default).
- **Event-Centric UI (`web/app.py`, `web/queries.py`, `web/templates/`):** Added `/events`, `/events/{event_id}` (explicitly separating AI-Generated Interpretation from Verified Source Evidence), and `/preferences` (GET/POST) while preserving `/` and `/article/{id}`.
