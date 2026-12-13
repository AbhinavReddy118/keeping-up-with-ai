"""
Selective LLM inference decision policy with shadow mode and conservative recall protection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from keeping_up_with_ai.relevance.calibration import classify_confidence_region
from keeping_up_with_ai.relevance.classifier import RelevancePrediction
from keeping_up_with_ai.relevance.importance import ImportanceAssessment

POLICY_VERSION = "1.0"

DECISION_ANALYZE_HIGH_PRIORITY = "ANALYZE_HIGH_PRIORITY"
DECISION_ANALYZE_STANDARD = "ANALYZE_STANDARD"
DECISION_REVIEW_UNCERTAIN = "REVIEW_UNCERTAIN"
DECISION_DEFER_LOW_PRIORITY = "DEFER_LOW_PRIORITY"
DECISION_SKIP_LOW_RELEVANCE = "SKIP_ANALYSIS_LOW_RELEVANCE"

SKIPPABLE_DECISIONS = {DECISION_SKIP_LOW_RELEVANCE}


@dataclass(frozen=True)
class InferenceDecision:
    proposed_decision: str
    applied_decision: str
    confidence_region: str
    decision_reason: str
    policy_version: str
    shadow_mode: bool
    queue_priority: int
    should_analyze: bool


def decide_selective_inference(
    prediction: Optional[RelevancePrediction],
    importance: ImportanceAssessment,
    *,
    low_threshold: float = 0.25,
    high_threshold: float = 0.60,
    skip_threshold: float = 0.15,
    shadow_mode: bool = True,
) -> InferenceDecision:
    """
    Determine whether an article should receive priority LLM analysis, standard analysis,
    uncertain review, deferral, or suppression.

    In `shadow_mode=True` (default), `proposed_decision` is recorded for evaluation while
    `applied_decision` preserves full LLM analysis eligibility (`should_analyze=True`).
    """
    if prediction is None:
        return InferenceDecision(
            proposed_decision=DECISION_ANALYZE_STANDARD,
            applied_decision=DECISION_ANALYZE_STANDARD,
            confidence_region="FALLBACK",
            decision_reason="classifier_unavailable_fallback",
            policy_version=POLICY_VERSION,
            shadow_mode=shadow_mode,
            queue_priority=5,
            should_analyze=True,
        )

    prob = prediction.relevance_score
    region = classify_confidence_region(
        prob,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )

    # Conservative protection: high-importance items are never suppressed
    if importance.importance_score >= 0.65 and prob >= low_threshold:
        proposed = DECISION_ANALYZE_HIGH_PRIORITY
        reason = "high_importance_protected"
        priority = 10
    elif region == "CONFIDENTLY_RELEVANT":
        if importance.importance_label == "HIGH":
            proposed = DECISION_ANALYZE_HIGH_PRIORITY
            reason = "confidently_relevant_high_importance"
            priority = 10
        else:
            proposed = DECISION_ANALYZE_STANDARD
            reason = "confidently_relevant_standard"
            priority = 5
    elif region == "UNCERTAIN":
        proposed = DECISION_REVIEW_UNCERTAIN
        reason = "uncertain_relevance_band_preserved"
        priority = 3
    else:
        if prob < skip_threshold and importance.importance_score < 0.35:
            proposed = DECISION_SKIP_LOW_RELEVANCE
            reason = "confidently_low_relevance_and_low_importance"
            priority = 0
        else:
            proposed = DECISION_DEFER_LOW_PRIORITY
            reason = "low_relevance_deferred"
            priority = 1

    if shadow_mode:
        applied = DECISION_ANALYZE_HIGH_PRIORITY if proposed == DECISION_ANALYZE_HIGH_PRIORITY else DECISION_ANALYZE_STANDARD
        should_analyze = True
    else:
        applied = proposed
        should_analyze = applied not in SKIPPABLE_DECISIONS

    return InferenceDecision(
        proposed_decision=proposed,
        applied_decision=applied,
        confidence_region=region,
        decision_reason=reason,
        policy_version=POLICY_VERSION,
        shadow_mode=shadow_mode,
        queue_priority=priority,
        should_analyze=should_analyze,
    )
