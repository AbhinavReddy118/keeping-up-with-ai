"""
Deterministic text preprocessing for lightweight NLP relevance classification.

Preserves technical identifiers (e.g., `v0.8.2`, `qwen3-32b`, `fp8`, `gguf`, `arxiv:2609.01234`)
while normalizing Unicode, stripping HTML markup, and handling missing fields safely.
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Any

PREPROC_VERSION = "1.0"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(raw: Any) -> str:
    """Normalize Unicode, unescape HTML, strip tags/URLs, and collapse whitespace."""
    if not raw or not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFKC", raw)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def build_relevance_input(
    article: dict[str, Any],
    *,
    mode: str = "title_plus_summary",
    max_excerpt_chars: int = 800,
) -> tuple[str, str]:
    """
    Build `(normalized_text, sha256_fingerprint)` for an article dictionary.

    Modes:
    - `title_only`: Title only
    - `title_plus_summary`: Title + RSS summary (default, fast and consistent)
    - `enriched`: Title + summary + truncated enriched content/excerpt
    """
    title = clean_text(article.get("title", ""))
    summary = clean_text(article.get("summary", ""))
    enriched = clean_text(article.get("enriched_excerpt") or article.get("content") or "")
    if len(enriched) > max_excerpt_chars:
        enriched = enriched[:max_excerpt_chars].rsplit(" ", 1)[0]

    parts: list[str] = []
    if title:
        parts.append(title)
    if mode in {"title_plus_summary", "enriched"} and summary and summary != title:
        parts.append(summary)
    if mode == "enriched" and enriched and enriched not in summary:
        parts.append(enriched)

    combined = " | ".join(parts) if parts else ""
    fp_payload = f"{PREPROC_VERSION}|{mode}|{combined}"
    fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()
    return combined, fp
