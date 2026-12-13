"""
Lightweight, interpretable deterministic importance scoring with explicit reason codes.

Separates importance (consequentiality / technical significance / recency / diversity)
from topical relevance (`RelevancePrediction`) and user personalization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from keeping_up_with_ai.ranking.scorer import calculate_recency_score
from keeping_up_with_ai.relevance.preprocessing import build_relevance_input

_RELEASE_RE = re.compile(
    r"\b(?:open weights|apache[- ]2\.0|mit license|system card|introduces|unveils|"
    r"release notes|checkpoints|gguf|awq|fp8)\b",
    re.IGNORECASE,
)
_TECH_DEPTH_RE = re.compile(
    r"\b(?:flashattention|kv[- ]cache|quantization|speculative decoding|verifier|"
    r"jailbreak|prompt injection|mechanistic interpretability|benchmark|ablation)\b",
    re.IGNORECASE,
)
_PROMO_PENALTY_RE = re.compile(
    r"\b(?:webinar|register now|limited seats|free pdf|cold emails|prompts every|smart toaster)\b",
    re.IGNORECASE,
)
_PRIMARY_LAB_SOURCES = {
    "OpenAI News",
    "Anthropic News",
    "Google DeepMind",
    "Microsoft Research",
    "Hugging Face Blog",
}


@dataclass(frozen=True)
class ImportanceAssessment:
    importance_score: float  # [0.0, 1.0]
    importance_label: str  # "HIGH" | "MEDIUM" | "LOW"
    reason_codes: tuple[str, ...]


def score_article_importance(
    article: dict[str, Any],
    *,
    event_source_count: int = 1,
    reference_time: Optional[datetime] = None,
) -> ImportanceAssessment:
    """Compute interpretable importance score and reason codes without LLM inference."""
    text, _ = build_relevance_input(article, mode="title_plus_summary")
    source = str(article.get("source") or "").strip()

    score = 0.20
    reasons: list[str] = []

    if _RELEASE_RE.search(text):
        score += 0.28
        reasons.append("release_or_artifact_signal")

    if _TECH_DEPTH_RE.search(text):
        score += 0.22
        reasons.append("technical_depth_signal")

    if source in _PRIMARY_LAB_SOURCES:
        score += 0.12
        reasons.append("primary_source_origin")

    if event_source_count >= 2:
        diversity_bonus = min(0.15, 0.05 * (event_source_count - 1))
        score += diversity_bonus
        reasons.append(f"independent_source_diversity_{event_source_count}")

    recency = calculate_recency_score(article.get("published_at"), reference_time=reference_time)
    if recency >= 0.70:
        score += 0.10
        reasons.append("high_recency")

    if _PROMO_PENALTY_RE.search(text):
        score -= 0.30
        reasons.append("promotional_or_fluff_penalty")

    bounded = round(max(0.0, min(1.0, score)), 4)
    if bounded >= 0.65:
        label = "HIGH"
    elif bounded >= 0.40:
        label = "MEDIUM"
    else:
        label = "LOW"

    if not reasons:
        reasons.append("baseline_heuristic")

    return ImportanceAssessment(
        importance_score=bounded,
        importance_label=label,
        reason_codes=tuple(reasons),
    )
