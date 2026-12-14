"""
Centralized RSS/Atom source registry and validation for Keeping Up With AI V2.
"""

from __future__ import annotations

import re
from typing import Optional

REQUIRED_KEYS = {"name", "url", "type", "enabled"}
VALID_TYPES = {"rss", "atom"}
VALID_TIERS = {"tier1", "tier2", "tier3"}
VALID_CATEGORIES = {
    "official_lab",
    "research_paper",
    "open_source_engineering",
    "industry_news",
    "community_aggregator",
    "other",
}
VALID_EXTRACTION_STRATEGIES = {"rss_or_scrape", "rss_only", "scrape_always"}

DEFAULT_TIER_INTERVALS = {
    "tier1": 20 * 60,     # 20 minutes
    "tier2": 40 * 60,     # 40 minutes
    "tier3": 24 * 3600,   # 24 hours
}

# Default configured AI news RSS/Atom sources (verified working endpoints)
DEFAULT_SOURCES = [
    {
        "source_id": "openai-news",
        "name": "OpenAI News",
        "url": "https://openai.com/news/rss.xml",
        "type": "rss",
        "category": "official_lab",
        "trust_tier": "tier1",
        "poll_interval_seconds": 1200,
        "priority": 100,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "google-deepmind-blog",
        "name": "Google DeepMind Blog",
        "url": "https://deepmind.google/blog/rss.xml",
        "type": "rss",
        "category": "official_lab",
        "trust_tier": "tier1",
        "poll_interval_seconds": 1200,
        "priority": 100,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "google-research-blog",
        "name": "Google Research Blog",
        "url": "https://research.google/blog/rss/",
        "type": "rss",
        "category": "official_lab",
        "trust_tier": "tier1",
        "poll_interval_seconds": 1200,
        "priority": 95,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "microsoft-research",
        "name": "Microsoft Research",
        "url": "https://www.microsoft.com/en-us/research/feed/",
        "type": "rss",
        "category": "official_lab",
        "trust_tier": "tier1",
        "poll_interval_seconds": 1200,
        "priority": 95,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "huggingface-blog",
        "name": "Hugging Face Blog",
        "url": "https://huggingface.co/blog/feed.xml",
        "type": "rss",
        "category": "open_source_engineering",
        "trust_tier": "tier1",
        "poll_interval_seconds": 1200,
        "priority": 90,
        "extraction_strategy": "scrape_always",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "ollama-releases",
        "name": "Ollama Releases",
        "url": "https://github.com/ollama/ollama/releases.atom",
        "type": "atom",
        "category": "open_source_engineering",
        "trust_tier": "tier2",
        "poll_interval_seconds": 2400,
        "priority": 80,
        "extraction_strategy": "rss_only",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "hf-transformers-releases",
        "name": "Hugging Face Transformers Releases",
        "url": "https://github.com/huggingface/transformers/releases.atom",
        "type": "atom",
        "category": "open_source_engineering",
        "trust_tier": "tier2",
        "poll_interval_seconds": 2400,
        "priority": 75,
        "extraction_strategy": "rss_only",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "mit-tech-review-ai",
        "name": "MIT Tech Review AI",
        "url": "https://www.technologyreview.com/topic/artificial-intelligence/feed/",
        "type": "rss",
        "category": "industry_news",
        "trust_tier": "tier2",
        "poll_interval_seconds": 2400,
        "priority": 80,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "techcrunch-ai",
        "name": "TechCrunch AI",
        "url": "https://techcrunch.com/category/artificial-intelligence/feed/",
        "type": "rss",
        "category": "industry_news",
        "trust_tier": "tier2",
        "poll_interval_seconds": 2400,
        "priority": 75,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "arxiv-cs-ai",
        "name": "arXiv CS.AI Papers",
        "url": "https://rss.arxiv.org/rss/cs.AI",
        "type": "rss",
        "category": "research_paper",
        "trust_tier": "tier3",
        "poll_interval_seconds": 86400,
        "priority": 50,
        "extraction_strategy": "rss_only",
        "timeout_seconds": 20.0,
        "enabled": True,
    },
    {
        "source_id": "hacker-news-ai",
        "name": "Hacker News AI",
        "url": "https://hnrss.org/newest?q=AI",
        "type": "rss",
        "category": "community_aggregator",
        "trust_tier": "tier2",
        "poll_interval_seconds": 2400,
        "priority": 40,
        "extraction_strategy": "rss_or_scrape",
        "timeout_seconds": 15.0,
        "enabled": True,
    },
    {
        "source_id": "sample-disabled-feed",
        "name": "Sample Disabled Feed",
        "url": "https://example.com/disabled-feed.xml",
        "type": "rss",
        "category": "other",
        "trust_tier": "tier3",
        "poll_interval_seconds": 86400,
        "priority": 0,
        "extraction_strategy": "rss_only",
        "timeout_seconds": 10.0,
        "enabled": False,
    },
]

# Documented limitations for major organizations without verified public RSS/Atom feeds
UNSUPPORTED_SOURCES = [
    {
        "name": "Anthropic News & Research",
        "reason": "Anthropic does not provide an official public RSS/Atom feed (verified HTTP 404 on /news/rss.xml).",
    },
    {
        "name": "Meta AI Blog",
        "reason": "Meta AI (ai.meta.com/blog/rss/) returns HTML with 0 RSS/Atom entries.",
    },
    {
        "name": "NVIDIA AI Blog",
        "reason": "blogs.nvidia.com/blog/category/artificial-intelligence/feed/ returned HTTP 404 during verification.",
    },
    {
        "name": "VentureBeat AI",
        "reason": "venturebeat.com/category/ai/feed/ returned HTTP 429 rate-limit during verification.",
    },
]


def _slugify_source_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "unknown-source"


def normalize_source_config(source: dict) -> dict:
    """Return a source config dict populated with normalized optional V2 defaults."""
    out = dict(source)
    out.setdefault("source_id", _slugify_source_id(out["name"]))
    tier = out.get("trust_tier") or "tier2"
    if tier not in VALID_TIERS:
        raise ValueError(f"Source 'trust_tier' must be one of {sorted(VALID_TIERS)}, got: '{tier}'")
    out["trust_tier"] = tier
    out.setdefault("poll_interval_seconds", DEFAULT_TIER_INTERVALS[tier])
    out.setdefault("category", "other")
    if out["category"] not in VALID_CATEGORIES:
        raise ValueError(f"Source 'category' must be one of {sorted(VALID_CATEGORIES)}, got: '{out['category']}'")
    out.setdefault("priority", 50)
    out.setdefault("extraction_strategy", "rss_or_scrape")
    if out["extraction_strategy"] not in VALID_EXTRACTION_STRATEGIES:
        raise ValueError(
            f"Source 'extraction_strategy' must be one of {sorted(VALID_EXTRACTION_STRATEGIES)}"
        )
    out.setdefault("timeout_seconds", 15.0)
    return out


def validate_source_config(source: dict) -> None:
    """
    Validate a single source configuration dictionary.

    Raises:
        ValueError: If any required key is missing, invalid type, or malformed URL.
    """
    if not isinstance(source, dict):
        raise ValueError(f"Source configuration must be a dictionary, got {type(source).__name__}")

    missing_keys = REQUIRED_KEYS - set(source.keys())
    if missing_keys:
        raise ValueError(f"Source config missing required keys: {sorted(missing_keys)}")

    if not isinstance(source["name"], str) or not source["name"].strip():
        raise ValueError("Source 'name' must be a non-empty string")

    if not isinstance(source["url"], str) or not (
        source["url"].startswith("http://") or source["url"].startswith("https://")
    ):
        raise ValueError(f"Source 'url' must be a valid HTTP/HTTPS URL, got: '{source.get('url')}'")

    if source["type"] not in VALID_TYPES:
        raise ValueError(f"Source 'type' must be one of {sorted(VALID_TYPES)}, got: '{source.get('type')}'")

    if not isinstance(source["enabled"], bool):
        raise ValueError(f"Source 'enabled' must be a boolean (True/False), got: {type(source['enabled']).__name__}")

    if "poll_interval_seconds" in source:
        if not isinstance(source["poll_interval_seconds"], int) or source["poll_interval_seconds"] <= 0:
            raise ValueError("Source 'poll_interval_seconds' must be a positive integer")

    if "timeout_seconds" in source:
        if not isinstance(source["timeout_seconds"], (int, float)) or source["timeout_seconds"] <= 0:
            raise ValueError("Source 'timeout_seconds' must be a positive number")

    normalize_source_config(source)


def get_sources(
    sources_list: Optional[list[dict]] = None,
    enabled_only: bool = True,
) -> list[dict]:
    """
    Retrieve, validate, and normalize configured RSS/Atom sources.
    Detects duplicate `source_id` and duplicate `url` values.
    """
    if sources_list is None:
        sources_list = DEFAULT_SOURCES

    if not isinstance(sources_list, list):
        raise ValueError(f"Sources list must be a list of dictionaries, got {type(sources_list).__name__}")

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    validated_sources: list[dict] = []

    for idx, source in enumerate(sources_list):
        try:
            validate_source_config(source)
            normalized = normalize_source_config(source)
        except ValueError as e:
            raise ValueError(f"Malformed source at index {idx}: {e}") from e

        sid = normalized["source_id"]
        url_key = normalized["url"].strip().lower()
        if sid in seen_ids:
            raise ValueError(f"Duplicate source_id detected: '{sid}'")
        if url_key in seen_urls:
            raise ValueError(f"Duplicate source URL detected: '{normalized['url']}'")
        seen_ids.add(sid)
        seen_urls.add(url_key)

        if not enabled_only or normalized["enabled"]:
            validated_sources.append(normalized)

    return validated_sources
