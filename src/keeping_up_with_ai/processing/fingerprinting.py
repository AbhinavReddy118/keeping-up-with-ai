"""
Deterministic SHA-256 content and title fingerprinting with empty-content protection.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

MIN_SUBSTANTIVE_CHARS = 40
MIN_SUBSTANTIVE_WORDS = 6


def normalize_text_for_fingerprint(text: str | None) -> str:
    """Unicode-NFKC normalize, lowercase, strip punctuation, and collapse whitespace."""
    if not text or not isinstance(text, str):
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[^\w\s]", " ", nfkc.lower())
    return " ".join(cleaned.split())


def is_substantive_text(
    text: str | None,
    min_chars: int = MIN_SUBSTANTIVE_CHARS,
    min_words: int = MIN_SUBSTANTIVE_WORDS,
) -> bool:
    """
    Return True only when `text` has enough substance to fingerprint safely.
    Prevents empty or trivial RSS boilerplate ("Read more") from causing false collisions.
    """
    norm = normalize_text_for_fingerprint(text)
    if len(norm) < min_chars:
        return False
    if len(norm.split()) < min_words:
        return False
    return True


def compute_title_fingerprint(title: str | None) -> str:
    """Return SHA-256 hex digest of normalized title, or '' if empty."""
    nt = normalize_text_for_fingerprint(title)
    if not nt:
        return ""
    return hashlib.sha256(nt.encode("utf-8")).hexdigest()


def compute_content_fingerprint(title: str | None, text: str | None) -> str:
    """
    Return SHA-256 hex digest of normalized (title, substantive_text).
    Returns '' if `text` is missing or below the substantive threshold so empty
    descriptions are never fingerprinted as identical articles.
    """
    if not is_substantive_text(text):
        return ""
    nt = normalize_text_for_fingerprint(title)
    nb = normalize_text_for_fingerprint(text)
    payload = f"{nt}|||{nb}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
