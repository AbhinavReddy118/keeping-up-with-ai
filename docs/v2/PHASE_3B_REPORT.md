# Phase 3B Report: Intelligent Relevance Classification & Selective LLM Inference

## Summary
Phase 3B implemented a modular `relevance` package, a 360-article event-disjoint dataset (`evaluation/phase_3b/`), deterministic baselines, lightweight `scikit-learn` classifiers, probability calibration metrics, deterministic importance scoring, a shadow-mode selective inference policy, Migration 005, and shared pipeline integration.

## Key Outcomes
- **Phase 3A Reliability & Neural Status**: Fixed `events.article_count` decrement during retention pruning in `database/retention.py`. Live neural embedding benchmarking (`all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `e5-small-v2`) remains **BLOCKED** pending explicit user approval to download Hugging Face weights (~90–130 MB each).
- **Selected Model**: `multinomial_nb` (`114.23 KB`, `0.76 ms/article`, Macro F1 `1.0000` on `curated_synthetic_v1` held-out test vs. `0.7102` for `combined_rule` baseline).
- **Projected Selective Inference Reduction**: `26.39%` (`53/72` eligible) at `skip_threshold=0.15` with `1.0000` relevant and high-importance recall on held-out synthetic test; `RELEVANCE_SHADOW_MODE=true` remains enabled by default.
- **Database Migration 005**: Added `article_relevance`, `event_relevance`, `inference_decisions`, and `user_feedback` with FK cascades and retention cleanup.

## Recommended Code-Reading Order
1. `src/keeping_up_with_ai/relevance/taxonomy.py`
2. `src/keeping_up_with_ai/relevance/preprocessing.py`
3. `src/keeping_up_with_ai/relevance/features.py`
4. `src/keeping_up_with_ai/relevance/classifier.py`
5. `src/keeping_up_with_ai/relevance/calibration.py`
6. `src/keeping_up_with_ai/relevance/importance.py`
7. `src/keeping_up_with_ai/relevance/policy.py`
8. `src/keeping_up_with_ai/relevance/service.py`
9. `src/keeping_up_with_ai/database/migrations.py` (Migration 005)
10. `src/keeping_up_with_ai/pipeline/engine.py` (`classify_pending_articles`)
