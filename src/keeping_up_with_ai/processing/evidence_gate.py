"""
Evidence-sufficiency gate and source-aware content classification (Phase 4.3c).

Prevents metadata-only RSS boilerplate (such as Hacker News `Article URL / Comments URL / Points`
stubs) from being treated as substantive article content or receiving false `relevance = 0.0`
from LLM analysis.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_HN_BOILERPLATE_RE = re.compile(
    r"(?:Article URL:\s*https?://|Comments URL:\s*https?://news\.ycombinator\.com|Points:\s*\d+\s*#\s*Comments:\s*\d+)",
    re.IGNORECASE,
)

_URL_ONLY_RE = re.compile(r"https?://\S+", re.IGNORECASE)

_PAYWALL_OR_JS_STUB_RE = re.compile(
    r"(?:please enable javascript|javascript is required|enable cookies|subscribe to continue reading|you have been blocked)",
    re.IGNORECASE,
)


def is_metadata_boilerplate(text: Optional[str]) -> bool:
    """Return True if `text` is primarily aggregator boilerplate, URLs, or JS/cookie stubs."""
    if not text or not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False

    if _HN_BOILERPLATE_RE.search(stripped):
        # Remove HN boilerplate tokens + URLs and check if substantive prose remains
        cleaned = _HN_BOILERPLATE_RE.sub("", stripped)
        cleaned = _URL_ONLY_RE.sub("", cleaned)
        cleaned = re.sub(r"\b(?:Points|Comments|#)\b[:\s\d]*", "", cleaned, flags=re.IGNORECASE).strip()
        if len(cleaned) < 80 or len(cleaned.split()) < 12:
            return True

    if _PAYWALL_OR_JS_STUB_RE.search(stripped) and len(stripped) < 400:
        return True

    # URL-heavy stub with very little prose
    if _URL_ONLY_RE.search(stripped):
        no_urls = _URL_ONLY_RE.sub("", stripped).strip()
        if len(no_urls) < 60 or len(no_urls.split()) < 10:
            return True

    return False


def classify_hn_post(article: dict[str, Any]) -> str:
    """Classify a Hacker News item into external_link, ask_hn, show_hn, or discussion_only."""
    title = str(article.get("title") or "").strip().lower()
    link = str(article.get("link") or "").strip().lower()
    if title.startswith("ask hn:"):
        return "ask_hn"
    if title.startswith("show hn:"):
        return "show_hn"
    if "news.ycombinator.com/item" in link:
        return "discussion_only"
    return "external_link"


def evaluate_evidence_sufficiency(
    article: dict[str, Any],
    *,
    min_chars: int = 100,
    min_words: int = 15,
) -> dict[str, Any]:
    """
    Determine whether `article` has sufficient substantive evidence for LLM analysis.

    Returns:
        {"sufficient": bool, "reason": str, "hn_type": str | None, "needs_enrichment": bool}
    """
    source = str(article.get("source") or "").lower()
    hn_type = classify_hn_post(article) if "hacker news" in source else None

    content = str(article.get("content") or "").strip()
    summary = str(article.get("summary") or "").strip()
    enrichment_status = str(article.get("enrichment_status") or "").strip().lower()
    candidate = content if content else summary

    if not candidate:
        if hn_type is not None or enrichment_status == "failed":
            return {
                "sufficient": False,
                "reason": "missing_content_and_summary",
                "hn_type": hn_type,
                "needs_enrichment": True,
            }
        return {
            "sufficient": True,
            "reason": "sufficient_evidence",
            "hn_type": hn_type,
            "needs_enrichment": False,
        }

    if is_metadata_boilerplate(candidate):
        return {
            "sufficient": False,
            "reason": "metadata_boilerplate_only",
            "hn_type": hn_type,
            "needs_enrichment": True,
        }

    no_urls = _URL_ONLY_RE.sub("", candidate).strip()
    if hn_type is not None and (len(no_urls) < min_chars or len(no_urls.split()) < min_words):
        return {
            "sufficient": False,
            "reason": "insufficient_substantive_length",
            "hn_type": hn_type,
            "needs_enrichment": True,
        }

    return {
        "sufficient": True,
        "reason": "sufficient_evidence",
        "hn_type": hn_type,
        "needs_enrichment": False,
    }
