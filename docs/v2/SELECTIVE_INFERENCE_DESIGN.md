# Selective Inference Design (Phase 3B)

## 1. Decision Outcomes & Confidence Regions
Implemented in `src/keeping_up_with_ai/relevance/policy.py` (`POLICY_VERSION = "1.0"`):
- `ANALYZE_HIGH_PRIORITY` (`priority=10`): `importance_score >= 0.65` (with `prob >= 0.25`) or `CONFIDENTLY_RELEVANT` + `HIGH` importance.
- `ANALYZE_STANDARD` (`priority=5`): `CONFIDENTLY_RELEVANT` (`prob >= 0.60`), or classifier-unavailable fallback.
- `REVIEW_UNCERTAIN` (`priority=3`): `UNCERTAIN` band (`0.25 <= prob < 0.60`) — always preserved for analysis.
- `DEFER_LOW_PRIORITY` (`priority=1`): `prob < 0.25` when `prob >= 0.15` or `importance_score >= 0.35`.
- `SKIP_ANALYSIS_LOW_RELEVANCE` (`priority=0`): `prob < 0.15` AND `importance_score < 0.35`.

## 2. Shadow Mode & Safety Guarantees
- `RELEVANCE_CLASSIFICATION_ENABLED=false` and `RELEVANCE_SHADOW_MODE=true` by default.
- In shadow mode, `proposed_decision` is logged to `inference_decisions`, while `applied_decision` stays `ANALYZE_STANDARD` / `ANALYZE_HIGH_PRIORITY` (`should_analyze=True`).
- Skipping LLM analysis never deletes articles from `articles`.
- On held-out test (`n=72`), active policy (`skip_threshold=0.15`) yields `53/72` eligible (`26.39%` projected LLM request reduction) with `1.0000` relevant recall and `1.0000` high-importance recall.
