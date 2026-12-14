# Phase 3A Evaluation Dataset Schema & Labeling Guidelines

## 1. Files
- `datasets/articles.jsonl`: One JSON object per article (`eval_id`, `title`, `summary`, `published_at`, `source`, `organization`, `product_or_model`, `event_id`, `split`, `provenance`).
- `datasets/pairs.jsonl`: One JSON object per labeled pair (`pair_id`, `split`, `article_a`, `article_b`, `relationship`, `is_same_event`).

## 2. Partitioning Policy
- **Event-level chronological split:** Events `evt_001`–`evt_022` (`2026-10-01` to `2026-11-14`) form `dev`. Events `evt_023`–`evt_034` (`2026-11-18` to `2026-12-10`) form `held_out`.
- Zero articles from any `held_out` event appear in `dev`, preventing data leakage.

## 3. Relationship Labels
- `exact_duplicate`: Identical title and summary (`is_same_event = true`).
- `near_duplicate`: Minor punctuation/headline edit of identical summary (`is_same_event = true`).
- `same_event`: Independent reporting (or benchmark) about the exact same release/incident (`is_same_event = true`).
- `related_distinct`: Same organization or similar topic, but a distinct event (e.g., `GPT-5` vs `Sora 2`, `Claude 4.5 Opus` vs `Claude 4 Haiku`) (`is_same_event = false`).
- `unrelated`: Different organizations and different events (`is_same_event = false`).

## 4. Limitations
- Constructed from synthetic realistic AI news metadata (`provenance = synthetic_realistic` / `synthetic_duplicate`) rather than copyrighted full-text articles; real-world distribution shift must be validated on live production logs in Phase 5.
