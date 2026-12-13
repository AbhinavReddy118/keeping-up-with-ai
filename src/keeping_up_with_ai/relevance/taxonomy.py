"""
Taxonomy definitions separating relevance, importance, personalization, and topic categories.
"""

from __future__ import annotations

GRANULAR_RELEVANCE_LABELS = (
    "HIGHLY_RELEVANT",
    "RELEVANT",
    "BORDERLINE",
    "IRRELEVANT",
)

IMPORTANCE_LABELS = (
    "HIGH",
    "MEDIUM",
    "LOW",
)

ARTICLE_CATEGORIES = (
    "foundation_model_releases",
    "open_source_models",
    "ai_research",
    "ai_engineering",
    "agents_and_agentic_systems",
    "retrieval_augmented_generation",
    "ai_infrastructure",
    "inference_and_optimization",
    "developer_tools",
    "ml_frameworks",
    "ai_benchmarks_and_evaluations",
    "ai_safety_and_security",
    "ai_policy_and_regulation",
    "business_and_industry",
    "tutorials_and_educational",
    "low_info_promotional",
    "unrelated_content",
)


def to_binary_relevance(granular_label: str) -> int:
    """Map granular relevance label to binary target (`1` = relevant, `0` = non-relevant)."""
    return 1 if str(granular_label).strip().upper() in {"HIGHLY_RELEVANT", "RELEVANT"} else 0
