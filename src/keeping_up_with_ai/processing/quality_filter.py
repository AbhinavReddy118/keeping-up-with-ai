"""
Preliminary deterministic article quality validation and quarantine rules.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from keeping_up_with_ai.processing.canonicalization import is_valid_http_url
from keeping_up_with_ai.processing.fingerprinting import is_substantive_text

DEFAULT_MAX_AGE_DAYS = 365
MAX_FUTURE_SKEW_HOURS = 48


def evaluate_article_quality(
    article: dict[str, Any],
    *,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    now: datetime | None = None,
) -> dict[str, str | None]:
    """
    Evaluate preliminary metadata & content quality for a normalized article.

    Returns:
        {"quality_status": "accepted" | "needs_enrichment" | "quarantined",
         "quality_reason": str | None}
    Never discards articles solely because `summary` is missing; marks them
    `needs_enrichment` so the pipeline can fetch the webpage.
    """
    title = (article.get("title") or "").strip()
    link = (article.get("link") or "").strip()
    summary = article.get("summary")
    published_at = article.get("published_at")

    if len(title) < 4:
        return {"quality_status": "quarantined", "quality_reason": "title_too_short"}

    if not is_valid_http_url(link):
        return {"quality_status": "quarantined", "quality_reason": "invalid_url"}

    ref_now = now or datetime.now(timezone.utc)
    if published_at:
        try:
            dt = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt > ref_now + timedelta(hours=MAX_FUTURE_SKEW_HOURS):
                return {"quality_status": "quarantined", "quality_reason": "future_published_at"}
            if max_age_days > 0 and (ref_now - dt).days > max_age_days:
                return {"quality_status": "quarantined", "quality_reason": "stale_article"}
        except (ValueError, TypeError):
            pass

    if not is_substantive_text(summary):
        return {"quality_status": "needs_enrichment", "quality_reason": "missing_or_short_summary"}

    return {"quality_status": "accepted", "quality_reason": None}
