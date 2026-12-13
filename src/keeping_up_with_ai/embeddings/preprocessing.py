"""
Deterministic embedding input preparation and input fingerprinting.
"""

from __future__ import annotations

import hashlib
import unicodedata
from typing import Any

from keeping_up_with_ai.ingestion.normalizer import clean_html

INPUT_PREP_VERSION = "1.0"
DEFAULT_MAX_INPUT_CHARS = 1500


def prepare_embedding_input(
    article: dict[str, Any],
    *,
    max_chars: int = DEFAULT_MAX_INPUT_CHARS,
    prefix: str = "",
) -> tuple[str, str]:
    """
    Prepare deterministic text for embedding generation and compute its input fingerprint.

    Never truncates `title`. Appends cleaned `summary` (or lead of `content`) up to `max_chars`.
    Returns:
        `(prepared_text, input_fingerprint)`
    """
    raw_title = str(article.get("title") or "").strip()
    title = " ".join(unicodedata.normalize("NFKC", raw_title).split())

    raw_summary = article.get("summary")
    raw_content = article.get("content")
    body_source = raw_summary if (isinstance(raw_summary, str) and raw_summary.strip()) else raw_content
    cleaned_body = clean_html(body_source) if isinstance(body_source, str) else None
    if cleaned_body:
        cleaned_body = " ".join(unicodedata.normalize("NFKC", cleaned_body).split())

    if title and cleaned_body:
        combined = f"{title}. {cleaned_body}"
    elif title:
        combined = title
    elif cleaned_body:
        combined = cleaned_body
    else:
        combined = ""

    if len(combined) > max_chars:
        if title and len(title) >= max_chars:
            combined = title
        else:
            combined = combined[:max_chars].rsplit(" ", 1)[0].strip()

    if prefix and combined:
        prepared = f"{prefix}{combined}"
    else:
        prepared = combined

    fp_payload = f"{INPUT_PREP_VERSION}|||{prepared}".encode("utf-8")
    input_fp = hashlib.sha256(fp_payload).hexdigest()
    return prepared, input_fp
