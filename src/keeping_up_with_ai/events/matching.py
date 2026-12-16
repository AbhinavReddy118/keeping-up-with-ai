"""
Lightweight deterministic contextual matching for event clustering.

Prevents false merges between distinct releases from the same organization
(e.g., 'GPT-5' vs 'Sora 2' or 'Claude 4.5 Opus' vs 'Claude 4 Haiku'),
enforces temporal compatibility windows, and checks event-action compatibility
while boosting compatibility when explicit model/paper identifiers match.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from keeping_up_with_ai.processing.arxiv_selector import extract_arxiv_id_and_version

_MODEL_VERSION_RE = re.compile(
    r"\b("
    r"gpt-\d+(?:\.\d+)?(?:\s*(?:cyber|astra|mini|pro|turbo|nano|o\d))?"
    r"|o[134](?:-mini|-pro)?"
    r"|claude\s+\d+(?:\.\d+)?(?:\s*(?:opus|sonnet|haiku))?"
    r"|gemini\s+\d+(?:\.\d+)?(?:\s*(?:pro|ultra|flash|nano))?"
    r"|llama\s+\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|qwen\s*\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|gemma\s+\d+(?:\.\d+)?(?:\s*\d+b)?"
    r"|mistral\s+(?:small|medium|large)(?:\s+\d+(?:\.\d+)?)?"
    r"|sora\s*\d*(?:\.\d+)?"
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
    r"|skydive"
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

_ACTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("security_incident", re.compile(r"\b(?:breach|vulnerability|cve-|exploit|cyberattack|ransomware|malware|leak|zero-day|security\s+flaw)\b", re.IGNORECASE)),
    ("funding_deal", re.compile(r"\b(?:raises\s+\$|funding|series\s+[a-d]|valuation|acquires|acquisition|ipo|billion\s+deal)\b", re.IGNORECASE)),
    ("policy_regulation", re.compile(r"\b(?:regulation|antitrust|ftc|cma|eu\s+ai\s+act|lawsuit|ban|bans|senate|congress|federal)\b", re.IGNORECASE)),
    ("benchmark_eval", re.compile(r"\b(?:benchmark|leaderboard|eval|evaluation|mmlu|swe-bench|gpqa|arena)\b", re.IGNORECASE)),
    ("release_launch", re.compile(r"\b(?:introduces|introducing|announcing|launches|released|release|rolling\s+out|unveils|meet\s+)\b", re.IGNORECASE)),
]

_INCOMPATIBLE_ACTION_PAIRS = {
    frozenset(("security_incident", "release_launch")),
    frozenset(("security_incident", "funding_deal")),
    frozenset(("funding_deal", "release_launch")),
    frozenset(("policy_regulation", "release_launch")),
    frozenset(("policy_regulation", "benchmark_eval")),
}


def _normalize_model_id(raw: str) -> str:
    cleaned = " ".join(raw.lower().split())
    cleaned = re.sub(r"\bv?(\d+\.\d+)\.0\b", r"v\1", cleaned)
    return cleaned


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    raw = str(ts).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def classify_event_action(text: str) -> str:
    """Classify coarse event action category from title/summary text."""
    for label, pat in _ACTION_PATTERNS:
        if pat.search(text or ""):
            return label
    return "general"


def extract_event_signals(article: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic model identifiers, organization mentions, arXiv ID, and action."""
    title = str(article.get("title") or "")
    summary = str(article.get("summary") or "")
    source = str(article.get("source") or "")
    link = str(article.get("link") or "")
    category = str(article.get("category") or "")

    text = f"{title} {summary}"
    models = {_normalize_model_id(m.group(1)) for m in _MODEL_VERSION_RE.finditer(text)}
    orgs = {org for org, pat in _ORG_PATTERNS if pat.search(f"{text} {source}")}
    arxiv_id, _ = extract_arxiv_id_and_version(link=link)
    action = classify_event_action(text)
    is_research = bool(arxiv_id or category == "research_paper")

    return {
        "models": sorted(models),
        "orgs": sorted(orgs),
        "arxiv_id": arxiv_id,
        "action": action,
        "is_research": is_research,
    }


def evaluate_temporal_compatibility(
    article_published_at: str | None,
    event_first_seen_at: str | None,
    event_last_seen_at: str | None,
    *,
    base_window_hours: int = 72,
    research_window_hours: int = 168,
    is_research: bool = False,
    has_explicit_match: bool = False,
) -> dict[str, Any]:
    """
    Verify that an article's `published_at` falls within the allowed temporal window
    relative to the event's activity span (`first_seen_at` .. `last_seen_at`).
    """
    art_dt = _parse_iso_utc(article_published_at)
    first_dt = _parse_iso_utc(event_first_seen_at)
    last_dt = _parse_iso_utc(event_last_seen_at)
    if art_dt is None or (first_dt is None and last_dt is None):
        return {"compatible": True, "hours_gap": 0.0, "window_hours": base_window_hours, "reason": "timestamp_unavailable"}

    eff_window = research_window_hours if (is_research or has_explicit_match) else base_window_hours
    ref_start = first_dt or last_dt
    ref_end = last_dt or first_dt

    if ref_start <= art_dt <= ref_end:
        gap_hours = 0.0
    elif art_dt > ref_end:
        gap_hours = (art_dt - ref_end).total_seconds() / 3600.0
    else:
        gap_hours = (ref_start - art_dt).total_seconds() / 3600.0

    if gap_hours > float(eff_window):
        return {
            "compatible": False,
            "hours_gap": round(gap_hours, 2),
            "window_hours": eff_window,
            "reason": "outside_temporal_window",
        }
    return {
        "compatible": True,
        "hours_gap": round(gap_hours, 2),
        "window_hours": eff_window,
        "reason": "within_temporal_window",
    }


def evaluate_contextual_compatibility(
    art_signals: dict[str, Any],
    evt_signals: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate contextual compatibility between an incoming article and an existing event.

    Note: Matching organization alone does NOT grant a score bonus (preventing
    same-company unrelated posts from lowering the semantic similarity bar).
    """
    art_models = set(art_signals.get("models") or [])
    evt_models = set(evt_signals.get("models") or [])
    art_arx = art_signals.get("arxiv_id")
    evt_arx = evt_signals.get("arxiv_id")
    art_action = art_signals.get("action") or "general"
    evt_action = evt_signals.get("action") or "general"

    # 1. Explicit arXiv ID conflict check
    if art_arx and evt_arx and art_arx != evt_arx:
        return {"compatible": False, "score_bonus": -1.0, "reason": "conflicting_arxiv_id", "explicit_match": False}

    # 2. Explicit model/product identifier conflict check
    if art_models and evt_models and art_models.isdisjoint(evt_models):
        return {"compatible": False, "score_bonus": -1.0, "reason": "conflicting_model_identifier", "explicit_match": False}

    # 3. Event-action compatibility check (when not linked by same arXiv/model)
    explicit_model_match = bool(art_models and evt_models and not art_models.isdisjoint(evt_models))
    explicit_arxiv_match = bool(art_arx and evt_arx and art_arx == evt_arx)
    if not (explicit_model_match or explicit_arxiv_match):
        if frozenset((art_action, evt_action)) in _INCOMPATIBLE_ACTION_PAIRS:
            return {"compatible": False, "score_bonus": -1.0, "reason": "conflicting_event_action", "explicit_match": False}

    # 4. Positive synergy only for explicit model or arXiv match
    bonus = 0.0
    reason = "semantic_match"
    if explicit_arxiv_match or explicit_model_match:
        bonus += 0.08
        reason = "matching_model_identifier" if explicit_model_match else "matching_arxiv_id"

    return {
        "compatible": True,
        "score_bonus": bonus,
        "reason": reason,
        "explicit_match": explicit_model_match or explicit_arxiv_match,
    }
