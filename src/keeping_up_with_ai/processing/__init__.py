"""Article deduplication and arXiv candidate selection."""

from keeping_up_with_ai.processing.arxiv_selector import (
    is_arxiv_article,
    promote_top_arxiv_candidates,
    reclassify_unprocessed_arxiv_articles,
    score_arxiv_article,
)
from keeping_up_with_ai.processing.deduplication import (
    analyze_duplicates,
    calculate_title_similarity,
    content_fingerprint,
    deduplicate_articles,
    normalize_title_for_dedup,
    normalize_url,
)

__all__ = [
    "analyze_duplicates",
    "calculate_title_similarity",
    "content_fingerprint",
    "deduplicate_articles",
    "is_arxiv_article",
    "normalize_title_for_dedup",
    "normalize_url",
    "promote_top_arxiv_candidates",
    "reclassify_unprocessed_arxiv_articles",
    "score_arxiv_article",
]
