"""
Phase 3B intelligent relevance classification, importance scoring, and selective LLM inference.
"""

from keeping_up_with_ai.relevance.classifier import (
    MockRelevanceClassifier,
    RelevancePrediction,
    SklearnRelevanceClassifier,
)
from keeping_up_with_ai.relevance.importance import ImportanceAssessment, score_article_importance
from keeping_up_with_ai.relevance.policy import InferenceDecision, decide_selective_inference
from keeping_up_with_ai.relevance.service import (
    RelevanceService,
    evaluate_event_relevance,
    get_relevance_classifier,
    record_user_feedback,
)

__all__ = [
    "ImportanceAssessment",
    "InferenceDecision",
    "MockRelevanceClassifier",
    "RelevancePrediction",
    "RelevanceService",
    "SklearnRelevanceClassifier",
    "decide_selective_inference",
    "evaluate_event_relevance",
    "get_relevance_classifier",
    "record_user_feedback",
    "score_article_importance",
]
