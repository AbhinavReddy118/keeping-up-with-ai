"""
Lightweight deterministic contextual matching for event clustering.

Prevents false merges between distinct releases from the same organization
(e.g., 'GPT-5' vs 'Sora 2' or 'Claude 4.5 Opus' vs 'Claude 4 Haiku') while
boosting compatibility when explicit model/paper identifiers match.
"""

from __future__ import annotations

import re
from typing import Any

from keeping_up_with_ai.processing.arxiv_selector import extract_arxiv_id_and_version

_MODEL_VERSION_RE = re.compile(
    r"\b("
    r"gpt-\d+(?:\.\d+)?(?:\s*(?:mini|pro|turbo|nano|o\d))?"
    r"|o[134](?:-mini|-pro)?"
    r"|claude\s+\d+(?:\.\d+)?(?:\s*(?:opus|sonnet|haiku))?"
    r"|gemini\s+\d+(?:\.\d+)?(?:\s*(?:pro|ultra|flash|nano))?"
    r"|llama\s+\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|qwen\s+\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|gemma\s+\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|mistral\s+(?:small|medium|large)(?:\s+\d+(?:\.\d+)?)?"
    r"|sora\s+\d+(?:\.\d+)?"
    r"|alphafold\s+\d+(?:\.\d+)?"
    r"|bitnet\s+(?:b?\d+(?:\.\d+)?(?:-bit)?)"
    r"|transformers\s+v?\d+\.\d+(?:\.\d+)?"
    r"|ollama\s+v?\d+\.\d+(?:\.\d+)?"
    r"|cuda\s+\d+\.\d+"
    r"|timesfm\s+\d+\.\d+"
    r"|weathernext\s+\d+(?:\.\d+)?"
    r"|smolagents\s+\d+\.\d+"
    r"|codex\s+cli\s+\d+\.\d+"
    r"|agenteval"
    r")\b",
    re.IGNORECASE,
)

_ORG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai", re.compile(r"\bopenai\b", re.IGNORECASE)),
    ("anthropic", re.compile(r"\banthropic\b", re.IGNORECASE)),
    ("google", re.compile(r"\b(?:google|deepmind)\b", re.IGNORECASE)),
    ("microsoft", re.compile(r"\bmicrosoft\b", re.IGNORECASE)),
    ("meta", re.compile(r"\bmeta\b", re.IGNORECASE)),
    ("huggingface", re.compile(r"\bhugging\s*face\b", re.IGNORECASE)),
    ("mistral", re.compile(r"\bmistral\b", re.IGNORECASE)),
    ("nvidia", re.compile(r"\bnvidia\b", re.IGNORECASE)),
    ("alibaba", re.compile(r"\b(?:alibaba|qwen)\b", re.IGNORECASE)),
    ("ollama", re.compile(r"\bollama\b", re.IGNORECASE)),
]


def _normalize_model_id(raw: str) -> str:
    cleaned = " ".join(raw.lower().split())
    # Normalize "v5.0.0" -> "v5.0" for major.minor matching
    cleaned = re.sub(r"\bv?(\d+\.\d+)\.0\b", r"v\1", cleaned)
    return cleaned


def extract_event_signals(article: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic model identifiers, organization mentions, and arXiv ID."""
    title = str(article.get("title") or "")
    summary = str(article.get("summary") or "")
    source = str(article.get("source") or "")
    link = str(article.get("link") or "")

    text = f"{title} {summary}"
    models = {_normalize_model_id(m.group(1)) for m in _MODEL_VERSION_RE.finditer(text)}
    orgs = {org for org, pat in _ORG_PATTERNS if pat.search(f"{text} {source}")}
    arxiv_id, _ = extract_arxiv_id_and_version(link=link)

    return {
        "models": sorted(models),
        "orgs": sorted(orgs),
        "arxiv_id": arxiv_id,
    }


def evaluate_contextual_compatibility(
    art_signals: dict[str, Any],
    evt_signals: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate contextual compatibility between an incoming article and an existing event.

    Returns:
        {"compatible": bool, "score_bonus": float, "reason": str}
    """
    art_models = set(art_signals.get("models") or [])
    evt_models = set(evt_signals.get("models") or [])
    art_orgs = set(art_signals.get("orgs") or [])
    evt_orgs = set(evt_signals.get("orgs") or [])
    art_arx = art_signals.get("arxiv_id")
    evt_arx = evt_signals.get("arxiv_id")

    # 1. Explicit arXiv ID conflict check
    if art_arx and evt_arx and art_arx != evt_arx:
        return {"compatible": False, "score_bonus": -1.0, "reason": "conflicting_arxiv_id"}

    # 2. Explicit model/product identifier conflict check
    if art_models and evt_models and art_models.isdisjoint(evt_models):
        return {"compatible": False, "score_bonus": -1.0, "reason": "conflicting_model_identifier"}

    # 3. Positive synergy
    bonus = 0.0
    reason = "semantic_match"
    if art_models and evt_models and not art_models.isdisjoint(evt_models):
        bonus += 0.12
        reason = "matching_model_identifier"
    elif art_orgs and evt_orgs and not art_orgs.isdisjoint(evt_orgs):
        bonus += 0.04
        reason = "matching_organization"

    return {"compatible": True, "score_bonus": bonus, "reason": reason}
